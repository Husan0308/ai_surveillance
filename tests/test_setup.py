"""Exercise fresh setup using isolated local checkouts and synthetic data."""

import fcntl
import subprocess
from pathlib import Path

import pytest

from scripts.fresh import fresh


@pytest.fixture
def checkout(tmp_path):
    root = tmp_path / "checkout"
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    for name in (
        "scripts/fresh.py",
        "config/deepstream.ini",
        "services/old.cache",
        ".runtime/full-stack-venv/old",
        "tests/__pycache__/old.pyc",
        ".venv/old",
    ):
        path = root / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(name)
    subprocess.run(["git", "add", "scripts", "config"], cwd=root, check=True)
    return root


def test_fresh_preserves_inputs_and_moves_only_retired_paths(checkout):
    protected = [
        ".env",
        "models/peoplenet.engine",
        "notes.txt",
        ".runtime/camera-owner-locks/CAM-01.lock",
        ".runtime/cam-all-live-fontfix-20261026-r1/infer_config.txt",
        ".runtime/six-source-recorded-validation-20261024-r1/weights.onnx",
    ]
    for name in protected:
        path = checkout / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name)
    backup = fresh(checkout)
    assert backup.parent == checkout.parent and backup.stat().st_mode & 0o077 == 0
    for name in protected:
        assert (checkout / name).read_text() == name
    for name in (
        "services/old.cache",
        ".runtime/full-stack-venv/old",
        "tests/__pycache__/old.pyc",
        ".venv/old",
    ):
        assert not (checkout / name).exists()
        assert (backup / name).read_text() == name
    assert fresh(checkout) is None


@pytest.mark.parametrize(
    "name",
    [
        "six-live-supervisor.lock",
        "six-live-preview.lock",
        "person-live.lock",
        "camera-owner-locks/CAM-04.lock",
    ],
)
def test_active_viewer_prevents_cleanup(checkout, name):
    lock = checkout / ".runtime" / name
    lock.parent.mkdir(exist_ok=True, parents=True)
    with lock.open("w") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        with pytest.raises(RuntimeError, match="Stop"):
            fresh(checkout)
    assert (checkout / "services/old.cache").exists()


def test_tracked_files_block_cleanup(checkout):
    subprocess.run(["git", "add", "-f", "services/old.cache"], cwd=checkout, check=True)
    with pytest.raises(RuntimeError, match="tracked"):
        fresh(checkout)
    assert (checkout / ".venv/old").exists()


def test_move_failure_restores_earlier_moves(checkout, monkeypatch):
    rename = Path.rename

    def fail_on_venv(src, dest):
        if src == checkout / ".venv":
            raise OSError("injected move error")
        return rename(src, dest)

    monkeypatch.setattr(Path, "rename", fail_on_venv)
    with pytest.raises(OSError, match="injected"):
        fresh(checkout)
    assert (checkout / "services/old.cache").is_file()
    assert (checkout / ".runtime/full-stack-venv/old").is_file()


def test_v3_source_and_native_leftovers_are_archived(checkout):
    for name in (
        "native",
        "src/camera",
        "src/detection",
        "src/ipc",
        "src/runtime",
        "src/tracking",
        "src/ui",
        ".runtime/native-viewer",
    ):
        directory = checkout / name
        directory.mkdir(parents=True)
        (directory / "old").touch()
    (checkout / "src/camera.py").touch()
    (checkout / "src/runtime.py").touch()
    backup = fresh(checkout)
    for name in (
        "native",
        "src/camera",
        "src/detection",
        "src/ipc",
        "src/runtime",
        "src/tracking",
        "src/ui",
        ".runtime/native-viewer",
    ):
        assert (backup / name / "old").exists()
        assert not (checkout / name).exists()
    assert (checkout / "src/camera.py").exists()
    assert (checkout / "src/runtime.py").exists()
