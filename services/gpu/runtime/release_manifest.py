"""One version-pinned runtime contract for daily monitoring and production soak."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[3]


def load_manifest(root: Path = ROOT) -> dict:
    data = json.loads((root / "config/runtime-manifest.json").read_text(encoding="utf-8"))
    if data.get("schema_version") != 1:
        raise ValueError("Unsupported runtime manifest schema")
    if data.get("validation_status") not in {"staged_unvalidated", "live_validated"}:
        raise ValueError("Invalid release validation status")
    for key in ("viewer_sha256", "engine_sha256", "monitor_sha256"):
        value = data.get(key)
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
            raise ValueError(f"Invalid SHA256: {key}")
    for key in ("viewer", "infer_config", "models_root"):
        value = data.get(key)
        if not isinstance(value, str) or any(c in value for c in ("\n", "\r", "\x00")):
            raise ValueError(f"Invalid runtime path: {key}")
        path = Path(value)
        if path.is_absolute() or not path.parts or path.parts[0] != ".runtime" or ".." in path.parts or len(path.parts) < 2:
            raise ValueError(f"Runtime path must remain inside .runtime: {key}")
        if not (root / path).resolve().is_relative_to((root / ".runtime").resolve()):
            raise ValueError(f"Runtime path escapes .runtime: {key}")
    return data


def shell_values(root: Path = ROOT) -> tuple[str, ...]:
    data = load_manifest(root)
    return (str(root / data["viewer"]), data["viewer_sha256"],
            str(root / data["infer_config"]), data["engine_sha256"],
            str(root / data["models_root"]))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shell-values", action="store_true", required=True)
    parser.parse_args()
    print("\n".join(shell_values()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
