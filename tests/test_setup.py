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


def test_migrate_from_git_history_once_without_logging_credentials(checkout, monkeypatch, capsys):
    from src.camera import CHANNELS

    old_yaml = "cameras:\n" + "".join(
        f"- id: CAM-{i:02}\n  uri: rtsp://192.0.2.8:8554/Streaming/Channels/{channel}\n"
        for i, channel in enumerate(CHANNELS, 1)
    )
    (checkout / "config/cameras.yaml").write_text(old_yaml)
    subprocess.run(["git", "add", "config"], check=True, cwd=checkout)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "-qm",
            "test fixture",
        ],
        check=True,
        cwd=checkout,
    )
    monkeypatch.setattr("scripts.fresh.V3_CONFIG", "HEAD:config/cameras.yaml")
    (checkout / "config/cameras.yaml").write_text("cameras: []")
    path = checkout / ".env"
    original = "# private\nSURVEILLANCE_RTSP_PASSWORD='fixture-secret'\n"
    path.write_text(original + "NVR_ENDPOINT=\n")
    path.chmod(0o600)
    runtime = checkout / ".runtime"
    reports = [
        "six-live-failure-123.json",
        "six-live-failure-1797749762803319189-1914077.json",
        "live.log",
        "recovery-soak-810s-20261211T124606Z.summary.json",
        "cam01-cam04-edge-investigation-20261223-r8",
        "six-live-rtsp-pause-reports",
    ]
    for name in reports:
        (runtime / name).write_text("old")
    keep = ["random.log", "six-live-supervisor.lock", "local.engine", "runtime-setup.lock"]
    for name in keep:
        (runtime / name).touch()

    backup = fresh(checkout, migrate_v3=True)
    assert path.read_text() == original + "NVR_ENDPOINT=192.0.2.8:8554\n"
    assert path.stat().st_mode & 0o777 == 0o600
    assert all((backup / ".runtime" / name).exists() for name in reports)
    assert all((runtime / name).exists() for name in keep)
    assert (checkout / ".venv/old").exists()
    assert (runtime / "full-stack-venv/old").exists()
    assert fresh(checkout, migrate_v3=True) is None
    assert path.read_text().count("NVR_ENDPOINT=") == 1
    captured = capsys.readouterr()
    for secret in ("192.0.2.8", "fixture-secret"):
        assert secret not in captured.out + captured.err


def test_migrate_preserves_manual_setting(checkout):
    path = checkout / ".env"
    original = "NVR_ENDPOINT=192.0.2.8\n"
    path.write_text(original)
    fresh(checkout, migrate_v3=True)
    assert path.read_text() == original


@pytest.mark.parametrize("invalid", ["wrong host", "userinfo", "channel", "bad yaml"])
def test_v3_invalid_input_does_not_modify_files(checkout, invalid):
    from src.camera import CHANNELS

    path = checkout / ".env"
    original = "CAMERA_CONFIG=config/cameras.local.yaml\n"
    path.write_text(original)
    rows = "cameras:\n" + "".join(
        f"- id: CAM-{i:02}\n  uri: rtsp://192.0.2.5/Streaming/Channels/{channel}\n"
        for i, channel in enumerate(CHANNELS, 1)
    )
    if invalid == "bad yaml":
        rows = "cameras: ["
    elif invalid == "wrong host":
        rows = rows.replace("192.0.2.5", "192.0.2.6", 1)
    elif invalid == "userinfo":
        rows = rows.replace("rtsp://", "rtsp://name:secret@")
    else:
        rows = rows.replace("/101", "/201")
    (checkout / "config/cameras.local.yaml").write_text(rows)
    (checkout / ".runtime/live.log").touch()
    with pytest.raises(RuntimeError) as err:
        fresh(checkout, migrate_v3=True)
    assert "secret" not in str(err.value)
    assert path.read_text() == original
    assert (checkout / ".runtime/live.log").exists()


def test_v3_env_camera_overrides(checkout):
    from src.camera import CHANNELS

    path = checkout / ".env"
    path.write_text(
        "".join(
            f"CAM_{i:02}_URI=rtsp://192.0.2.9/Streaming/Channels/{channel}\n"
            for i, channel in enumerate(CHANNELS, 1)
        )
    )
    fresh(checkout, migrate_v3=True)
    assert path.read_text().endswith("NVR_ENDPOINT=192.0.2.9:554\n")
