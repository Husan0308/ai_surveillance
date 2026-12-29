"""Move retired files out of a stopped checkout before a fresh setup."""

import argparse
import fcntl
import os
import re
import subprocess
import tempfile
from contextlib import ExitStack
from pathlib import Path

# These belong to the retired pipeline. Keep .env, models, camera locks,
# calibrated inference assets, recordings outside the old folders, and user files.
RETIRED = (
    "native",
    "src/camera",
    "src/detection",
    "src/ipc",
    "src/runtime",
    "src/tracking",
    "src/ui",
    ".runtime/native-viewer",
    "services",
    "shared",
    "deploy",
    "requirements",
    "experiments",
    "calibration_recordings",
    "docs",
    "pytest.ini",
    "scripts/six_camera_live",
    "scripts/deepstream91",
    "scripts/deepstream91_stage2a",
    "scripts/deepstream91_stage3a",
    ".runtime/full-stack-venv",
    ".runtime/six-camera-person-filter-v1",
    ".runtime/deepstream-rtsp-pause-suppression-reporting-20261030-r1",
    ".venv",
    ".pytest_cache",
    ".ruff_cache",
    "__pycache__",
    "config/__pycache__",
    "src/__pycache__",
    "scripts/__pycache__",
    "tests/__pycache__",
    "tests/native",
)


# Legacy logs and diagnostics are separate from the installed runtime and models.
V3_REPORTS = re.compile(
    r"six-live-failure-[0-9]+(?:-[0-9]+)?\.json|six-live-rtsp-pause-reports|live\.log|"
    r"cam01-cam04-edge-investigation-[0-9]+(?:-r[0-9]+)?|cam03-filter-candidate-[0-9]+|"
    r"recovery-soak-[0-9TsZ-]+(?:\.summary\.json|\.jsonl)|recovery-preflight-[0-9]+\.json|"
    r"six-camera-recovery-fixture-[0-9TZ]+(?:-final|-verified)?|final-validation-[0-9]+|"
    r"local-deepstream-(?:reconnect\.log|reconnect-result\.json|fixture\.log)|"
    r"cutover-media\.json|live-cutover-smoke\.log|(?:setup|test)-final-path\.log|"
    r"(?:setup|tests)-cutover\.log|free-(?:before|after)-retired-removal\.txt|"
    r"run_deepstream_reconnect_fixture\.py|local_ds_rtsp_fixture\.py|__pycache__"
)
V3_CONFIG = "9e1a6da6adbb61af9301f556ac8b04d3ec30fdc3:config/cameras.yaml"


def v3_endpoint(root: Path, env: dict) -> str:
    """Read only a single verified IPv4 endpoint from the former six sources."""
    import yaml

    from src.camera import CHANNELS, IDS, endpoint

    uris = [(env.get(f"CAM_{i:02}_URI") or "").strip() for i in range(1, 7)]
    if not all(uris):
        selected = root / (env.get("CAMERA_CONFIG") or "config/cameras.yaml")
        try:
            if selected.resolve() == (root / "config/cameras.yaml").resolve():
                raw = subprocess.check_output(
                    ["git", "show", V3_CONFIG], cwd=root, stderr=subprocess.DEVNULL
                )
            else:
                if not selected.is_file():
                    raise ValueError
                raw = selected.read_bytes()
            rows = yaml.safe_load(raw)["cameras"]
            if tuple(row["id"] for row in rows) != IDS:
                raise ValueError
            uris = [uri or row["uri"] for uri, row in zip(uris, rows, strict=True)]
        except (
            OSError,
            subprocess.CalledProcessError,
            yaml.YAMLError,
            KeyError,
            TypeError,
            ValueError,
        ):
            raise RuntimeError(
                "Cannot read v3 camera settings. Set NVR_ENDPOINT in .env manually."
            ) from None

    endpoints = set()
    for uri, channel in zip(uris, CHANNELS, strict=True):
        match = re.fullmatch(rf"rtsp://([0-9.:]+)/Streaming/Channels/{channel}", str(uri))
        if not match:
            raise RuntimeError("Unexpected v3 camera route. Set NVR_ENDPOINT in .env manually.")
        endpoints.add(endpoint(match[1]))
    if len(endpoints) != 1:
        raise RuntimeError("Multiple v3 recorders found. Set NVR_ENDPOINT manually.")
    return endpoints.pop()


def migrate_endpoint(root: Path) -> None:
    from dotenv import dotenv_values, set_key

    from src.camera import endpoint

    path = root / ".env"
    if path.is_symlink() or not path.is_file():
        raise RuntimeError("Expected an existing local .env file")
    env = dotenv_values(path, interpolate=False)
    if env.get("NVR_ENDPOINT"):
        endpoint(env["NVR_ENDPOINT"])
        print("Existing NVR_ENDPOINT preserved.")
        return
    value = v3_endpoint(root, env)
    set_key(path, "NVR_ENDPOINT", value, quote_mode="never")
    print("Saved NVR_ENDPOINT in the private .env file.")


def fresh(root: Path, *, migrate_v3: bool = False) -> Path | None:
    root = root.resolve()
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=root).split(b"\0")
    if b"scripts/fresh.py" not in tracked or b"config/deepstream.ini" not in tracked:
        raise RuntimeError("Switch to the clean branch first")
    paths = [Path(os.fsdecode(name)) for name in tracked if name]
    runtime = root / ".runtime"
    if runtime.is_symlink() or (runtime / "camera-owner-locks").is_symlink():
        raise RuntimeError("Cannot verify the local runtime locks")

    with ExitStack() as stack:
        locks = [
            runtime / "runtime-setup.lock",
            runtime / "person-live.lock",
            runtime / "six-live-preview.lock",
            runtime / "six-live-supervisor.lock",
        ]
        locks.extend((runtime / "camera-owner-locks").glob("CAM-*.lock"))
        for lock in locks:
            if lock.is_file():
                handle = stack.enter_context(lock.open("rb"))
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    raise RuntimeError("Stop the running viewer or setup before migration") from None

        plan = []
        if migrate_v3:
            if Path(".env") in paths:
                raise RuntimeError("Refusing to update a tracked .env")
            names = [f".runtime/{p.name}" for p in runtime.glob("*") if V3_REPORTS.fullmatch(p.name)]
        else:
            names = RETIRED
        for name in names:
            src = root / name
            if src.parent.is_symlink() or not os.path.lexists(src):
                continue
            if any(p.is_relative_to(name) for p in paths):
                raise RuntimeError(f"Refusing to move tracked files under {name}")
            if (src / ".git").exists():
                raise RuntimeError(f"Nested Git checkout at {name}")
            plan.append(src)
        if migrate_v3:
            migrate_endpoint(root)
        if not plan:
            return None

        backup = Path(tempfile.mkdtemp(prefix=f".{root.name}-backup-", dir=root.parent))
        print(f"Private backup: {backup}", flush=True)
        moved = []
        try:
            for src in plan:
                dest = backup / src.relative_to(root)
                dest.parent.mkdir(parents=True, exist_ok=True)
                src.rename(dest)
                moved.append((src, dest))
        except BaseException:
            for src, dest in reversed(moved):
                if not os.path.lexists(src):
                    dest.rename(src)
            raise
        return backup


if __name__ == "__main__":
    try:
        parser = argparse.ArgumentParser()
        mode = parser.add_mutually_exclusive_group(required=True)
        mode.add_argument("--setup", action="store_true", help="archive old installation before setup")
        mode.add_argument(
            "--migrate-v3",
            action="store_true",
            help="import the NVR endpoint and archive only old v3 diagnostics",
        )
        args = parser.parse_args()
        fresh(Path(__file__).resolve().parents[1], migrate_v3=args.migrate_v3)
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"Fresh setup stopped: {exc}") from None
