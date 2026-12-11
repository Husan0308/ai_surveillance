"""Offline regression tests for the release and portable camera configuration."""
import hashlib
import json
from pathlib import Path

import pytest
import yaml

from src.camera import camera_config
from src.runtime.release_manifest import check_assets, file_sha256, load_release, verify_sha256

ROOT = Path(__file__).resolve().parents[1]


def _digest(value):
    return hashlib.sha256(value).hexdigest()


@pytest.fixture
def release(tmp_path):
    data = json.loads((ROOT / "models/manifest.json").read_text())
    data.update(viewer_path=".runtime/viewer", viewer_sha256=_digest(b"viewer"),
                engine_sha256=_digest(b"engine"),
                legacy_models_root=".runtime/legacy-models",
                legacy_infer_config=".runtime/legacy-infer.txt")
    path = tmp_path / "models/manifest.json"
    path.parent.mkdir()
    path.write_text(json.dumps(data))
    return tmp_path, path, data


def test_checked_in_monitor_pin_matches():
    release = load_release(ROOT)
    assert file_sha256(ROOT / "scripts/six_camera_live/monitor.sh") == release.monitor_sha256


def test_release_legacy_and_portable_paths(release):
    root, _, _ = release
    first = load_release(root)
    assert first.models_root == root / ".runtime/legacy-models"
    assert first.infer_config == root / ".runtime/legacy-infer.txt"
    (root / "models/infer_config.txt").touch()
    second = load_release(root)
    assert second.models_root == root / "models"
    assert second.infer_config == root / "models/infer_config.txt"


@pytest.mark.parametrize("field,value", [
    ("viewer_sha256", "bad"),
    ("engine_sha256", "bad"),
    ("viewer_path", "../outside"),
    ("viewer_path", "/tmp/viewer"),
    ("viewer_path", "models/viewer"),
    ("legacy_models_root", "../outside"),
    ("infer_config", "../infer.txt"),
    ("batch_size", 2),
    ("class_id", 1),
])
def test_invalid_release_fails_closed(release, field, value):
    root, path, data = release
    data[field] = value
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        load_release(root)


def test_symlink_escape_rejected(release, tmp_path_factory):
    root, _, _ = release
    outside = tmp_path_factory.mktemp("outside")
    (root / ".runtime").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError):
        load_release(root)


def test_streaming_hash_rejects_tampering(tmp_path):
    p = tmp_path / "engine"
    p.write_bytes(b"engine")
    assert verify_sha256(p, _digest(b"engine"), "engine") == _digest(b"engine")
    p.write_bytes(b"modified")
    with pytest.raises(ValueError, match="hash differs"):
        verify_sha256(p, _digest(b"engine"), "engine")


def test_missing_viewer_blocks_without_loading_gpu(release):
    root, _, _ = release
    with pytest.raises(ValueError, match="native viewer"):
        check_assets(load_release(root))


def test_complete_fixture_assets_and_tampered_engine(release):
    root, _, _ = release
    viewer = root / ".runtime/viewer"
    viewer.parent.mkdir()
    viewer.write_bytes(b"viewer")
    viewer.chmod(0o700)
    models = root / "models"
    (models / "engine").write_bytes(b"engine")
    (models / "model.onnx").write_bytes(b"fixture")
    (models / "labels.txt").write_text("Person\nBag\nFace\n")
    (models / "infer_config.txt").write_text(
        "[property]\nbatch-size=6\nnetwork-mode=2\nnetwork-type=0\n"
        "num-detected-classes=3\nfilter-out-class-ids=1;2\n"
        "model-engine-file=/models/engine\nonnx-file=/models/model.onnx\n"
        "labelfile-path=/models/labels.txt\n"
    )
    check_assets(load_release(root))
    (models / "engine").write_bytes(b"changed")
    with pytest.raises(ValueError, match="engine hash differs"):
        check_assets(load_release(root))


def test_camera_override_and_relative_config(tmp_path, monkeypatch):
    monkeypatch.setattr(camera_config, "ROOT", tmp_path)
    monkeypatch.setenv("CAMERA_CONFIG", "config/local.yaml")
    monkeypatch.setenv("CAM_01_URI", "rtsp://override.invalid/Streaming/Channels/101")
    monkeypatch.setenv("CAM_01_RTSP_USERNAME", "fixture-user")
    monkeypatch.setenv("CAM_01_RTSP_PASSWORD", "fixture-password")
    monkeypatch.setenv("CAMERA_SERVICE_RTSP_TRANSPORT", "tcp")
    config = tmp_path / "config/local.yaml"
    config.parent.mkdir()
    config.write_text(yaml.safe_dump({"cameras": [
        {"id": "CAM-01", "uri": "rtsp://default.invalid/Streaming/Channels/101",
         "enabled": True},
        {"id": "CAM-02", "uri": "rtsp://default.invalid/Streaming/Channels/201",
         "enabled": "false"},
    ]}))
    monkeypatch.chdir(tmp_path.parent)
    settings = camera_config.load_settings()
    assert len(settings.cameras) == 1
    assert settings.cameras[0].uri == "rtsp://override.invalid/Streaming/Channels/101"
    assert settings.cameras[0].username == "fixture-user"
    monkeypatch.setenv("CAM_01_URI", "")
    assert camera_config.load_settings().cameras[0].uri.startswith("rtsp://default.invalid/")
    monkeypatch.setenv("CAM_01_URI", "not-rtsp")
    with pytest.raises(ValueError, match="source must be rtsp"):
        camera_config.load_settings()
