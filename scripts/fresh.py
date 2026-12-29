"""Move retired files out of a stopped checkout before a fresh setup."""

import fcntl
import os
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


def fresh(root: Path) -> Path | None:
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
                    raise RuntimeError("Stop the running viewer before using --fresh") from None

        plan = []
        for name in RETIRED:
            src = root / name
            if src.parent.is_symlink() or not os.path.lexists(src):
                continue
            if any(p.is_relative_to(name) for p in paths):
                raise RuntimeError(f"Refusing to move tracked files under {name}")
            if (src / ".git").exists():
                raise RuntimeError(f"Nested Git checkout at {name}")
            plan.append(src)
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
        fresh(Path(__file__).resolve().parents[1])
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"Fresh setup stopped: {exc}") from None
