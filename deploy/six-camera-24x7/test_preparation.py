import configparser
import importlib.util
from pathlib import Path

import pytest

from services.shared.source_ownership import SourceOwnership

ROOT = Path(__file__).parent
spec = importlib.util.spec_from_file_location("surveillance_health", ROOT / "health.py")
health = importlib.util.module_from_spec(spec)
spec.loader.exec_module(health)
guard_spec = importlib.util.spec_from_file_location("monitor_guard", ROOT / "monitor_guard.py")
guard = importlib.util.module_from_spec(guard_spec)
guard_spec.loader.exec_module(guard)


def unit(name):
    parser = configparser.ConfigParser(interpolation=None, strict=False)
    parser.read(ROOT / name)
    return parser


def test_backend_order_and_bounded_failure_restarts():
    api = unit("ai-surveillance-api.service")
    ml = unit("ai-surveillance-ml.service")
    assert "ai-surveillance-ml.service" in api["Unit"]["After"]
    assert "ai-surveillance-api.service" not in ml["Unit"]["After"]
    for service in (api, ml):
        assert service["Service"]["Restart"] == "on-failure"
        assert service["Unit"]["StartLimitBurst"] == "3"
        assert service["Unit"]["StartLimitIntervalSec"] == "300"
    assert "API_HOST=127.0.0.1" in api["Service"]["ExecStart"]
    assert "API_PORT=8100" in api["Service"]["ExecStart"]
    assert "ML_SERVICE_URL=http://127.0.0.1:8101" in api["Service"]["ExecStart"]
    assert "ML_HOST=127.0.0.1" not in api["Service"]["ExecStart"]
    assert "ML_HOST=127.0.0.1" in ml["Service"]["ExecStart"]
    assert "ML_PORT=8101" in ml["Service"]["ExecStart"]
    assert "8001" not in api["Service"]["ExecStart"] + ml["Service"]["ExecStart"]


def test_monitor_intentional_stop_and_missing_x11_are_guarded():
    monitor = unit("ai-surveillance-monitor.service")
    assert monitor["Service"]["Restart"] == "on-failure"
    assert monitor["Service"]["ExecStop"].endswith("monitor.sh stop")
    assert monitor["Service"]["TimeoutStopSec"] == "35s"
    raw = (ROOT / "ai-surveillance-monitor.service").read_text()
    assert "xdpyinfo" in raw and "monitor_guard.py" in raw
    assert not monitor.has_section("Install")
    assert "LogFilterPatterns=~^SIX_PROGRESS" in raw
    assert "LogFilterPatterns=~^MOSAIC_PREVIEW_STATS" in raw


def test_camera_locks_prevent_duplicate_and_allow_stale_files(tmp_path):
    lock_dir = tmp_path / "locks"
    with SourceOwnership(["CAM-01"], lock_dir):
        with pytest.raises(RuntimeError, match="another camera owner"):
            with SourceOwnership(["CAM-01"], lock_dir):
                pass
    assert (lock_dir / "CAM-01.lock").exists()
    with SourceOwnership(["CAM-01"], lock_dir):
        pass


def test_restart_guard_blocks_owned_or_malformed_container_state(monkeypatch):
    assert guard.names_are_clear("auto-magic-calib-ms-1\n")
    assert not guard.names_are_clear("ai-surveillance-six-live-123-abcdef\n")
    assert not guard.names_are_clear("malformed name\n")
    def unavailable(*args, **kwargs):
        raise OSError("docker unavailable")
    monkeypatch.setattr(guard.subprocess, "run", unavailable)
    assert guard.main() == 1


def test_health_distinguishes_idle_starting_stale_and_failure():
    api = {"status": "ok", "ml_accessible": True}
    offline = {"status": "ok", "monitoring_status": "offline", "six_camera_readiness": "not_ready"}
    assert health.assess(api, offline, "inactive", None, 5000)["status"] == "ok"
    assert health.assess(api, offline, "active", 30, 5000)["status"] == "ok"
    failed = health.assess(api, offline, "failed", None, 5000)
    assert "monitor_failed_or_restart_limit_reached" in failed["issues"]
    stale = dict(offline, monitoring_status="stale", cameras=[{
        "camera_id": "CAM-05", "online": True, "current_state": "ONLINE",
        "age_since_last_decoded_frame_ms": 3001, "age_since_last_pgie_frame_ms": 20,
        "age_since_last_tracker_output_ms": 20, "age_since_last_preview_ms": 20}])
    issues = health.assess(api, stale, "active", 121, 5000)["issues"]
    assert "telemetry_offline_or_stale" in issues
    assert "camera_offline_or_stale:CAM-05" in issues


def test_health_fails_closed_on_missing_api_ml_monitor_and_gpu():
    issues = health.assess(None, None, None, None, None)["issues"]
    assert set(issues) == {"api_unavailable", "ml_unavailable", "monitor_state_unknown", "gpu_status_unknown"}
    assert "gpu_free_below_startup_minimum" in health.assess(
        {"status": "ok", "ml_accessible": True}, {"status": "ok"}, "inactive", None, 3499)["issues"]
    assert "api_ml_connection_unavailable" in health.assess(
        {"status": "ok", "ml_accessible": False}, {"status": "ok"}, "inactive", None, 5000)["issues"]
