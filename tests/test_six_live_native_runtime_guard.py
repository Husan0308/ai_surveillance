from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_daily_start_rebuilds_or_verifies_candidate_before_reading_manifest():
    monitor = (ROOT / "scripts/six_camera_live/monitor.sh").read_text()
    helper = (ROOT / "scripts/six_camera_live/rebuild_staged_viewer.sh").read_text()
    rebuild = monitor.index("rebuild_staged_viewer.sh")
    resolve_manifest = monitor.index("release_manifest --shell-values")
    assert rebuild < resolve_manifest
    assert "STAGED VIEWER ALREADY VALID" in helper
    assert "different hash; preserving it" in helper


def test_rebuild_helper_cleans_and_rejects_stale_native_timeout_source():
    helper = (ROOT / "scripts/six_camera_live/rebuild_staged_viewer.sh").read_text()
    assert "make clean" in helper
    assert 'make -j2 CUDA_VER=13.2' in helper
    assert r"alarm\s*\(\s*800\s*\)" in helper
    assert 'nm six_live_monitor.o' in helper
    assert "staged output exists with a different hash" in helper


def test_daily_monitor_has_no_automatic_runtime_duration():
    monitor = (ROOT / "scripts/six_camera_live/monitor.sh").read_text()
    launcher = (ROOT / "services/gpu/runtime/live_launcher.py").read_text()
    start = monitor.split('exec "$monitor_python"', 1)[1].split("\n    ;;", 1)[0]
    assert "--duration" not in start
    assert "bounded_monitor = args.monitor and args.duration is not None" in launcher
    assert "runtime_limit = (None if not bounded_run else" in launcher


def test_explicit_bounded_monitor_uses_container_manager_timeout():
    source = (ROOT / "services/gpu/runtime/container_manager.py").read_text()
    launcher = (ROOT / "services/gpu/runtime/live_launcher.py").read_text()
    assert "timeout --foreground --verbose --signal=KILL" in source
    assert "container_kill_deadline = stop_deadline + DAILY_STOP_GRACE_SECONDS" in launcher
    assert "BOUNDED_SHUTDOWN_RESERVE_SECONDS = 30.0" in launcher
