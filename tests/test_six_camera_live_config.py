"""CPU-only tests. No RTSP, Docker runtime or GPU inference."""
from pathlib import Path
from types import SimpleNamespace
import base64
import configparser
import hashlib
import io
import json
import tarfile

import pytest
import yaml

from src.detection.live_config import (
    Camera, CAMERAS, CHANNELS, build_app_config, camera_uri,
    validate_infer_config, validate_model_files,
)
from src.runtime import live_launcher as launch


def cameras():
    return [
        Camera(cid, f"rtsp://nvr.example.invalid:554/Streaming/Channels/{channel}",
               "shared-reader", "synthetic-pass!")
        for cid, channel in zip(CAMERAS, CHANNELS)
    ]


def test_protected_camera_config_keeps_six_channel_mapping_without_legacy_blocks():
    from urllib.parse import urlsplit

    config = yaml.safe_load((Path(__file__).resolve().parents[1] / "config/cameras.yaml")
                            .read_text(encoding="utf-8"))
    rows = config["cameras"]
    assert [row["id"] for row in rows] == list(CAMERAS)
    channels = [urlsplit(row["uri"]).path.rsplit("/", 1)[-1] for row in rows]
    assert channels == [str(channel) for channel in CHANNELS]
    assert set(config) == {"cameras", "deepstream"}


def infer_config():
    return """
[property]
batch-size=6
network-mode=2
network-type=0
num-detected-classes=3
filter-out-class-ids=1;2
model-engine-file=/models/peopleNet/engines/known-b6.engine
onnx-file=/models/peopleNet/model/resnet34_peoplenet.onnx
labelfile-path=/models/peopleNet/config/labels.txt
"""


def test_six_source_order_and_three_by_two_wall():
    private, public = build_app_config(cameras())
    ini = configparser.ConfigParser(interpolation=None)
    ini.read_string(private)
    assert ini["tiled-display"]["rows"] == "2"
    assert ini["tiled-display"]["columns"] == "3"
    assert ini["streammux"]["live-source"] == "1"
    assert ini["streammux"]["batch-size"] == "6"
    assert ini["sink0"]["type"] == "2"
    assert ini["sink0"]["sync"] == "0"
    assert ini["sink0"]["qos"] == "0"
    assert ini["primary-gie"]["config-file"] == "/run/live/infer.txt"
    assert ini["tracker"]["tracker-width"] == "960"
    assert ini["tracker"]["tracker-height"] == "544"
    assert ini["tracker"]["display-tracking-id"] == "1"
    assert ini["osd"]["font"] == "Serif"
    assert ini["osd"]["display-text"] == "1"
    assert ini["osd"]["display-bbox"] == "1"
    assert ini["osd"]["text-color"] == "1;1;1;1"
    assert ini["osd"]["text-bg-color"] == "0;0;0;1"
    for index, channel in enumerate(CHANNELS):
        src = ini[f"source{index}"]
        assert src["type"] == "4"
        assert src["camera-id"] == str(index + 1)
        assert src["select-rtp-protocol"] == "4"
        assert src["uri"].endswith(f"/Streaming/Channels/{channel}")
        assert src["uri"].startswith("rtsp://shared-reader:synthetic-pass%21@")
    assert len(public["source_indices"]) == 6
    assert public["channels"] == list(CHANNELS)
    assert "synthetic-pass" not in json.dumps(public)


def test_rtsp_reconnect_interval_and_attempts_are_explicit_for_each_source():
    private, _ = build_app_config(cameras())
    ini = configparser.ConfigParser(interpolation=None)
    ini.read_string(private)
    for source_id in range(6):
        source = ini[f"source{source_id}"]
        assert source["rtsp-reconnect-interval-sec"] == "10"
        assert source["rtsp-reconnect-attempts"] == "3"


def test_existing_per_camera_low_latency_profile_reaches_deepstream_sources(tmp_path, monkeypatch):
    from dataclasses import replace
    from src.camera.camera_config import load_settings

    rows = []
    for index, (camera_id, channel) in enumerate(zip(CAMERAS, CHANNELS, strict=True)):
        row = {
            "id": camera_id,
            "uri": f"rtsp://nvr.example.invalid/Streaming/Channels/{channel}",
            "username": "fixture-user",
            "password": "fixture-pass",
            "latency_ms": 20 if index < 3 else 80,
            "decoder_low_latency_mode": True,
        }
        if index == 3:
            row["decoder_extra_surfaces"] = 8
        rows.append(row)
        monkeypatch.delenv(camera_id.replace("-", "_") + "_URI", raising=False)
        prefix = camera_id.replace("-", "_") + "_RTSP_"
        monkeypatch.delenv(prefix + "USERNAME", raising=False)
        monkeypatch.delenv(prefix + "PASSWORD", raising=False)
    monkeypatch.setenv("SURVEILLANCE_RTSP_USERNAME", "fixture-user")
    monkeypatch.setenv("SURVEILLANCE_RTSP_PASSWORD", "fixture-pass")
    config_path = tmp_path / "cameras.yaml"
    config_path.write_text(yaml.safe_dump({
        "cameras": rows,
        "deepstream": {
            "rtsp_transport": "tcp", "latency_ms": 150,
            "drop_on_latency": True, "decoder_extra_surfaces": 4,
        },
    }), encoding="utf-8")
    settings = load_settings(config_path)
    configured = launch.configured_cameras(settings)
    private, _ = build_app_config(configured, mosaic_preview=True)
    ini = configparser.ConfigParser(interpolation=None)
    ini.read_string(private)
    assert ini["osd"]["font"] == "Serif"
    for index in range(6):
        source = ini[f"source{index}"]
        assert source["latency"] == ("20" if index < 3 else "80")
        assert source["drop-on-latency"] == "1"
        assert source["low-latency-decode"] == "1"
        assert "low-latency-mode" not in source
        assert source["num-extra-surfaces"] == ("8" if index == 3 else "4")
        assert source["select-rtp-protocol"] == "4"
    with pytest.raises(ValueError, match="RTSP-over-TCP"):
        launch.configured_cameras(replace(settings, rtsp_transport="udp"))
    with pytest.raises(ValueError, match="drop-on-latency"):
        launch.configured_cameras(replace(settings, source_drop_on_latency=False))


def test_native_monitor_credentials_use_mapped_private_tmpfs_tar():
    camera_list = cameras()
    auth = launch.native_auth_config(camera_list)
    cfg = configparser.ConfigParser(interpolation=None)
    cfg.read_string(auth)
    for index, camera in enumerate(camera_list):
        source = cfg[f"source{index}"]
        assert source["username64"] == base64.b64encode(camera.username.encode()).decode()
        assert source["password64"] == base64.b64encode(camera.password.encode()).decode()
        normalized_uri, _, _ = camera_uri(camera, CHANNELS[index])
        assert source["uri_sha256"] == hashlib.sha256(normalized_uri.encode()).hexdigest()
    assert "synthetic-pass!" not in auth

    packed = launch.secret_tar("app config", "infer config", auth)
    with tarfile.open(fileobj=io.BytesIO(packed), mode="r:") as archive:
        assert archive.getnames() == ["app.txt", "infer.txt", "auth.ini"]
        assert archive.getmember("auth.ini").mode == 0o600


def test_invalid_source_order_fails():
    wrong = cameras()
    wrong[0], wrong[1] = wrong[1], wrong[0]
    with pytest.raises(ValueError, match="in order"):
        build_app_config(wrong)


@pytest.mark.parametrize("bad_uri", [
    "file:///tmp/a.mp4",
    "rtsp://nvr.example.invalid:554/Streaming/Channels/777",
    "rtsp://embedded:secret@nvr.example.invalid:554/Streaming/Channels/101",
    "rtsp://nvr.example.invalid:554/Streaming/Channels/101\nmalicious=1",
    "rtsp://nvr.example.invalid:abc/Streaming/Channels/101",
])
def test_unsafe_routes_rejected(bad_uri):
    with pytest.raises(ValueError):
        camera_uri(Camera("CAM-01", bad_uri, "test", "test"), 101)


def test_mixed_nvr_endpoints_rejected():
    items = cameras()
    items[2] = Camera("CAM-03", "rtsp://different.example.invalid/Streaming/Channels/301",
                      "reader", "secret")
    with pytest.raises(ValueError, match="one explicitly reviewed"):
        build_app_config(items)


def test_credentials_encoded_without_logging():
    uri, hostname, port = camera_uri(
        Camera("CAM-05", "rtsp://nvr.example.invalid/Streaming/Channels/501",
               "reader@team", "pass:word"), 501
    )
    assert "reader%40team:pass%3Aword@" in uri
    assert hostname == "nvr.example.invalid"
    assert port == 554


@pytest.mark.parametrize("replacement", [
    "batch-size=2",
    "network-mode=1",
    "network-type=1",
    "filter-out-class-ids=2",
    "model-engine-file=/tmp/engine",
])
def test_unvalidated_infer_rejected(replacement):
    text = infer_config()
    key = replacement.split("=")[0]
    original = next(line for line in text.splitlines() if line.startswith(key + "="))
    with pytest.raises(ValueError):
        validate_infer_config(text.replace(original, replacement))


def test_local_model_assets_are_validated(tmp_path):
    for path in (
        "peopleNet/engines/known-b6.engine",
        "peopleNet/model/resnet34_peoplenet.onnx",
        "peopleNet/config/labels.txt",
    ):
        file = tmp_path / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("synthetic file")
    got = validate_model_files(infer_config(), tmp_path)
    assert set(got) == {"model-engine-file", "onnx-file", "labelfile-path"}
    (tmp_path / "peopleNet/engines/known-b6.engine").unlink()
    with pytest.raises(FileNotFoundError):
        validate_model_files(infer_config(), tmp_path)


def test_secret_tar_not_exposed_in_docker_arguments(tmp_path):
    private, _ = build_app_config(cameras())
    packed = launch.secret_tar(private, infer_config())
    assert b"synthetic-pass" in packed
    argv = launch._docker_args("pinned-image", tmp_path, "bridge",
                               ":0", tmp_path / "xauth", "owned-preview-test")
    cmd = " ".join(argv)
    assert "synthetic-pass" not in cmd
    assert "--network bridge" in cmd
    assert "--log-driver=none" in cmd
    assert "--read-only" in argv
    assert "tar -xf - -C /run/live" in cmd
    assert "--tiledtext" in cmd


def test_mosaic_mode_enables_existing_native_monitor_only_in_container(tmp_path):
    argv = launch._docker_args(
        "pinned-image", tmp_path, "bridge", None, None, "owned-preview-test",
        mosaic_viewer_binary=tmp_path / "viewer",
        mosaic_slot_path=tmp_path / "ipc" / "preview.bin",
    )
    assert "SIX_LIVE_AUTH_FILE=/run/live/auth.ini" in argv
    assert "V11_UI_MOSAIC_PREVIEW_ENABLED=1" in argv
    assert "V11_UI_MOSAIC_PREVIEW_ENABLE=1" in argv
    assert "--rm" not in argv
    assert "--log-driver=none" in argv


def test_pixel_provenance_is_opt_in_and_requires_mosaic_branch(tmp_path):
    default_argv = launch._docker_args(
        "pinned-image", tmp_path, "bridge", None, None, "owned-preview-test",
        mosaic_viewer_binary=tmp_path / "viewer",
        mosaic_slot_path=tmp_path / "ipc" / "preview.bin",
    )
    assert "SIX_LIVE_PIXEL_PROVENANCE=1" not in default_argv

    diagnostic_argv = launch._docker_args(
        "pinned-image", tmp_path, "bridge", None, None, "owned-preview-test",
        mosaic_viewer_binary=tmp_path / "viewer",
        mosaic_slot_path=tmp_path / "ipc" / "preview.bin",
        mosaic_pixel_provenance=True,
    )
    assert diagnostic_argv.count("SIX_LIVE_PIXEL_PROVENANCE=1") == 1

    with pytest.raises(ValueError, match="requires the isolated mosaic viewer"):
        launch._docker_args(
            "pinned-image", tmp_path, "bridge", ":0", tmp_path / "xauth",
            "owned-preview-test", mosaic_pixel_provenance=True,
        )


def test_normal_bridge_is_accepted_but_host_and_none_are_rejected(monkeypatch):
    from src.runtime import live_launcher as module

    class Result:
        returncode = 0
        stdout = json.dumps([{"Name": "bridge", "Driver": "bridge",
                              "EnableIPv6": False, "Internal": False}])

    monkeypatch.setattr(module.subprocess, "run", lambda *args, **kwargs: Result())
    module.checked_network("bridge", "nvr.example.invalid", 554)
    for network in ("", "host", "default", "none", "restricted-camera-net"):
        with pytest.raises(ValueError):
            module.checked_network(network, "nvr.example.invalid", 554)


def test_check_mode_never_starts_docker(monkeypatch, tmp_path, capsys):
    from src.runtime import live_launcher as module

    model_root = tmp_path / "models"
    for rel in (
        "peopleNet/engines/known-b6.engine",
        "peopleNet/model/resnet34_peoplenet.onnx",
        "peopleNet/config/labels.txt",
    ):
        p = model_root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("synthetic")
    infer = tmp_path / "infer.txt"
    infer.write_text(infer_config())
    platform = tmp_path / "platform.json"
    platform.write_text(json.dumps({"image_tag": "deepstream-9.1-test",
                                    "image": "sha256:synthetic"}))
    monkeypatch.setattr(module, "PLATFORM", platform)
    monkeypatch.setattr(module, "load_settings",
                        lambda: SimpleNamespace(cameras=[
                            SimpleNamespace(camera_id=x.camera_id, uri=x.uri,
                                            username=x.username, password=x.password)
                            for x in cameras()
                        ], rtsp_transport="tcp", source_drop_on_latency=True,
                            source_latency_ms=150, source_extra_surfaces=4))
    def forbid_any_external(*args, **kwargs):
        raise AssertionError("check-mode must not run any external program")
    monkeypatch.setattr(module.subprocess, "run", forbid_any_external)
    monkeypatch.setattr(module.subprocess, "Popen", forbid_any_external)
    result = module.main(["--check", "--infer-config", str(infer),
                          "--models-root", str(model_root)])
    assert result == 0
    captured = capsys.readouterr().out
    assert "CONFIG PREPARATION: PASS" in captured
    assert "synthetic-pass" not in captured
    assert "nvr.example.invalid" not in captured


def test_run_requires_explicit_rtsp_authorization_not_custom_network_attestations(
        monkeypatch, tmp_path):
    from src.runtime import live_launcher as module
    model_root = tmp_path / "models"
    for rel in (
        "peopleNet/engines/known-b6.engine",
        "peopleNet/model/resnet34_peoplenet.onnx",
        "peopleNet/config/labels.txt",
    ):
        p = model_root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.touch()
    infer = tmp_path / "infer.txt"
    infer.write_text(infer_config())
    platform = tmp_path / "platform.json"
    platform.write_text(json.dumps({"image_tag": "deepstream-9.1-test",
                                    "image": "sha256:synthetic"}))
    monkeypatch.setattr(module, "PLATFORM", platform)
    monkeypatch.setattr(module, "load_settings",
                        lambda: SimpleNamespace(cameras=[
                            SimpleNamespace(camera_id=x.camera_id, uri=x.uri,
                                            username=x.username, password=x.password)
                            for x in cameras()
                        ], rtsp_transport="tcp", source_drop_on_latency=True,
                            source_latency_ms=150, source_extra_surfaces=4))
    monkeypatch.setattr(module, "display_preflight",
                        lambda: (_ for _ in ()).throw(AssertionError("explicit authorization reached")))
    assert module.main(["--run", "--infer-config", str(infer),
                        "--models-root", str(model_root)]) == 2
    # The old custom firewall/NVR approval switches are no longer part of the
    # run interface. Explicit per-run physical authorization remains required.
    with pytest.raises(AssertionError, match="explicit authorization reached"):
        module.main(["--run", "--infer-config", str(infer),
                     "--models-root", str(model_root),
                     "--expected-engine-sha256", hashlib.sha256(b"").hexdigest(),
                     "--authorize-physical-rtsp"])
