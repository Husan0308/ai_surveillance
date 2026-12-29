"""Configuration for the stock NVIDIA DeepStream application."""

from __future__ import annotations

import configparser
import hashlib
import io
import tarfile
from pathlib import Path

from .camera import IDS, Source

# Existing workstation assets. Keep the approved detector tuning and weights together.
PRIOR_INFER = ".runtime/cam-all-live-fontfix-20261026-r1/infer_config.txt"
PRIOR_MODELS = ".runtime/six-source-recorded-validation-20261024-r1"
PRIOR_ENGINE = "3b75d51182b9f4679c328ac339e5d063dde681874f83e388792a933f34e9e3d2"


def read_ini(path: Path) -> configparser.ConfigParser:
    cfg = configparser.ConfigParser(interpolation=None, empty_lines_in_values=False)
    try:
        cfg.read_string(path.read_text())
    except configparser.Error:
        raise ValueError(f"invalid {path.name}") from None
    return cfg


def render(cfg: configparser.ConfigParser) -> str:
    buf = io.StringIO()
    cfg.write(buf, space_around_delimiters=False)
    return buf.getvalue()


def detector(root: Path, env: dict) -> tuple[str, dict[str, Path]]:
    """Resolve only the three detector inputs. Never mount a whole runtime directory."""
    folder = (root / "models").resolve()
    # Preserve the v3 workstation profile, including its original engine pin.
    profile = folder / "infer_config.txt"
    if not profile.is_file():
        if (root / PRIOR_INFER).is_file() and not (folder / "peoplenet.onnx").exists():
            folder = (root / PRIOR_MODELS).resolve()
            profile = root / PRIOR_INFER
        else:
            profile = root / "config/peoplenet.txt"
    prior = profile != root / "config/peoplenet.txt"
    if not folder.is_relative_to(root.resolve()) or not profile.resolve().is_relative_to(
        root.resolve()
    ):
        raise ValueError("detector assets must belong to the checkout")
    cfg = read_ini(profile)
    props = cfg["property"]
    expected = {
        "batch-size": "6",
        "network-mode": "2",
        "network-type": "0",
        "num-detected-classes": "3",
    }
    if any(props.get(k) != v for k, v in expected.items()):
        raise ValueError("expected PeopleNet FP16 detector, batch 6, three classes")
    if {s.strip() for s in props.get("filter-out-class-ids", "").rstrip(";").split(";")} != {"1", "2"}:
        raise ValueError("PeopleNet must publish only Person (class 0)")

    assets = {}
    for key, filename in (
        ("onnx-file", "peoplenet.onnx"),
        ("labelfile-path", "labels.txt"),
        ("model-engine-file", "peoplenet.engine"),
    ):
        path = Path(props.get(key, ""))
        if not path.is_relative_to("/models") or ".." in path.parts:
            raise ValueError(f"invalid /models path for {key}")
        local = (folder / path.relative_to("/models")).resolve()
        if not local.is_relative_to(folder):
            raise ValueError(f"{key} escaped model directory")
        if key == "labelfile-path" and not prior and path == Path("/models/labels.txt"):
            # Keep the built-in labels separate from any ignored v3 models/labels.txt.
            local = root / "config/labels.txt"
        if key == "model-engine-file" and not prior and not local.exists():
            if env.get("PEOPLENET_ENGINE_SHA256"):
                raise ValueError("pinned engine missing")
            # Let nvinfer build from ONNX inside this disposable container.
            props.pop(key)
            continue
        if not local.is_file() or not local.stat().st_size:
            raise ValueError(f"missing or empty {key} ({filename})")
        if key != "labelfile-path":
            with local.open("rb") as stream:
                if stream.read(64).startswith(b"version https://git-lfs.github.com/spec"):
                    raise ValueError(f"{filename} is only a Git LFS pointer")
        if key == "model-engine-file":
            pin = PRIOR_ENGINE if prior else (env.get("PEOPLENET_ENGINE_SHA256") or "")
            with local.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != pin.lower():
                    raise ValueError(
                        "unverified engine: check PEOPLENET_ENGINE_SHA256 or existing asset"
                    )
        if key == "labelfile-path":
            labels = local.read_text().strip().lower().splitlines()
            if len(labels) != 3 or labels[0].strip() != "person":
                raise ValueError("expected three labels with Person first")
        props[key] = "/models/" + filename
        assets[props[key]] = local
    return render(cfg), assets


def application(root: Path, cameras: list[Source] | None) -> str:
    """The GPU test replays one clip six times through the same PGIE and tracker."""
    cfg = read_ini(root / "config/deepstream.ini")
    if (
        cfg["streammux"]["batch-size"] != "6"
        or cfg["primary-gie"]["batch-size"] != "6"
        or cfg["primary-gie"]["enable"] != "1"
        or cfg["tracker"]["enable"] != "1"
        or not cfg["tracker"]["ll-config-file"].endswith("/config_tracker_NvDCF_perf.yml")
    ):
        raise ValueError("expected six-source PeopleNet + NvDCF")
    if cameras is None:
        cfg["application"]["kitti-track-output-dir"] = "/tracks"
        cfg["streammux"]["live-source"] = "0"
        cfg["osd"]["enable"] = "0"
        cfg["sink0"]["type"] = "1"
        for i in range(len(IDS)):
            cfg[f"source{i}"] = {
                "enable": "1",
                "type": "2",
                "uri": "file:///input.mp4",
                "camera-id": str(i),
                "gpu-id": "0",
            }
    else:
        if tuple(cam.name for cam in cameras) != IDS:
            raise ValueError("invalid source order")
        for i, cam in enumerate(cameras):
            cfg[f"source{i}"] = {
                "enable": "1",
                "type": "4",
                "gpu-id": "0",
                "camera-id": str(i + 1),
                "uri": cam.uri,
                "select-rtp-protocol": "4",
                "latency": str(cam.latency),
                "drop-on-latency": "1",
                "low-latency-decode": str(int(cam.low_latency)),
                "num-extra-surfaces": str(cam.surfaces),
                "rtsp-reconnect-interval-sec": "10",
                "rtsp-reconnect-attempts": "3",
            }
    return render(cfg)


def payload(app: str, infer: str) -> bytes:
    """Send configs over stdin to container tmpfs, never via argv or host files."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as archive:
        for name, data in (("app.txt", app.encode()), ("infer.txt", infer.encode())):
            item = tarfile.TarInfo(name)
            item.size = len(data)
            item.mode = 0o600
            archive.addfile(item, io.BytesIO(data))
    return buf.getvalue()
