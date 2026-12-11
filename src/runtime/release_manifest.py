"""Single source of truth for the daily viewer and model release.

Only reads local files; never opens a camera, launches Docker or promotes a build.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]


def validate_sha256(value: object, label: str) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError(f"{label}: expected a 64-digit lowercase SHA256")
    return value


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_sha256(path: Path, expected: str, label: str) -> str:
    expected = validate_sha256(expected, label)
    actual = file_sha256(path)
    if actual != expected:
        raise ValueError(f"{label} hash differs from validated evidence")
    return actual


def _relative_path(root: Path, value: object, allowed: Path) -> Path:
    if not isinstance(value, str) or not value or any(ord(ch) < 32 for ch in value):
        raise ValueError("invalid release asset path")
    rel = Path(value)
    if rel.is_absolute() or ".." in rel.parts or not rel.is_relative_to(allowed):
        raise ValueError("release asset path is outside its allowed directory")
    target = (root / rel).resolve()
    if not target.is_relative_to((root / allowed).resolve()) or not target.is_relative_to(root):
        raise ValueError("release asset path escapes the checkout")
    return target


@dataclass(frozen=True)
class ReleaseAssets:
    viewer: Path
    viewer_sha256: str
    infer_config: Path
    models_root: Path
    engine_sha256: str
    monitor_sha256: str


def load_release(root: Path = ROOT) -> ReleaseAssets:
    root = root.resolve()
    manifest = root / "models/manifest.json"
    if manifest.is_symlink() or not manifest.resolve().is_relative_to(root):
        raise ValueError("release manifest must belong to the checkout")
    data = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema_version") != 1:
        raise ValueError("unsupported release manifest")
    if (data.get("model"), data.get("precision"), data.get("batch_size"),
            data.get("class_id"), data.get("tracker")) != ("PeopleNet 2.6.3", "FP16", 6, 0, "NvDCF"):
        raise ValueError("release must be the six-camera Person-only FP16 pipeline")
    viewer = _relative_path(root, data.get("viewer_path"), Path(".runtime"))
    models = _relative_path(root, "models", Path("models"))
    infer_name = data.get("infer_config")
    if not isinstance(infer_name, str) or not infer_name or Path(infer_name).name != infer_name:
        raise ValueError("infer_config must be a filename")
    infer = _relative_path(root, "models/" + infer_name, Path("models"))
    if not infer.exists():
        models = _relative_path(root, data.get("legacy_models_root"), Path(".runtime"))
        infer = _relative_path(root, data.get("legacy_infer_config"), Path(".runtime"))
    return ReleaseAssets(
        viewer, validate_sha256(data.get("viewer_sha256"), "viewer"),
        infer, models, validate_sha256(data.get("engine_sha256"), "engine"),
        validate_sha256(data.get("monitor_sha256"), "monitor"),
    )


def check_assets(release: ReleaseAssets) -> None:
    import os
    from src.detection.live_config import validate_model_files

    if not release.viewer.is_file() or not os.access(release.viewer, os.X_OK):
        raise ValueError("restore the pinned executable native viewer")
    verify_sha256(release.viewer, release.viewer_sha256, "native viewer")
    files = validate_model_files(release.infer_config.read_text(encoding="utf-8"), release.models_root)
    verify_sha256(files["model-engine-file"], release.engine_sha256, "batch-6 engine")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--shell-values", action="store_true")
    mode.add_argument("--check-assets", action="store_true")
    args = parser.parse_args()
    try:
        release = load_release()
        if args.shell_values:
            for value in (release.viewer, release.viewer_sha256, release.infer_config,
                          release.models_root, release.engine_sha256):
                print(value)
        else:
            check_assets(release)
            print("ASSETS PASS: native viewer and engine hashes match; no cameras opened.")
        return 0
    except (OSError, ValueError, TypeError, KeyError) as exc:
        # Never print file contents, URI values or local credential configuration.
        print(f"RELEASE BLOCKED: {type(exc).__name__}; restore required assets and verify models/manifest.json",
              file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
