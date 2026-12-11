import json
import os
import threading
import time

import pytest

from src.ipc.monitoring_telemetry_ipc_v1 import MonitoringTelemetryReader
from src.tracking.tracked_object_ipc_v1 import read_camera_snapshot
from src.runtime.telemetry_staging import StagedTelemetry


def observe_frame(adapter, source, frame=1, pts=100, stamp=9_900_000_000, objects=None):
    return adapter.observe_tracker_frame(
        source, frame_num=frame, pts_ns=pts, timestamp_ns=stamp,
        source_size=(2560 + source, 1440), pipeline_size=(1920, 1080),
        objects=[] if objects is None else objects,
    )


def test_six_sources_reader_compatibility_and_unknown_preview(tmp_path, monkeypatch):
    monkeypatch.setenv("V11_TRACKED_OBJECT_FEED_DIR", str(tmp_path))
    adapter = StagedTelemetry(tmp_path)
    assert adapter.observe_pipeline("playing", timestamp_ns=9_900_000_000)
    assert adapter.observe_detector(True, timestamp_ns=9_900_000_000)
    for source in range(6):
        for stage in ("decode", "pgie", "tracker"):
            assert adapter.observe_stage(source, stage, count=1, timestamp_ns=9_900_000_000)
        objects = ([{"class_id": 0, "native_track_id": 0, "bbox": [1, 2, 40, 80]},
                    {"class_id": 0, "native_track_id": 9876543210, "bbox": [50, 20, 90, 100]}]
                   if source == 0 else [])
        assert observe_frame(adapter, source, objects=objects)
    assert adapter.publish_once(now_ns=10_000_000_000, epoch_ms=12345)
    snapshot = MonitoringTelemetryReader(adapter.paths[0]).read(now_monotonic_ns=10_000_000_000)
    assert [r["camera_id"] for r in snapshot["cameras"]] == [f"CAM-{i:02}" for i in range(1, 7)]
    assert snapshot["runtime"]["shared_pipeline_status"] == "unknown"
    assert all(r["age_since_last_preview_ms"] is None for r in snapshot["cameras"])
    for source in range(6):
        frame = read_camera_snapshot(f"CAM-{source+1:02}", now_monotonic_ns=10_000_000_000)
        assert frame is not None and frame["source_frame_width"] == 2560 + source
        assert [o["native_track_id"] for o in frame["objects"]] == ([0, 9876543210] if source == 0 else [])
    assert adapter.close()
    assert all(not p.exists() for p in adapter.paths)


def test_partial_out_of_order_reset_and_stale_are_fail_closed(tmp_path, monkeypatch):
    monkeypatch.setenv("V11_TRACKED_OBJECT_FEED_DIR", str(tmp_path))
    adapter = StagedTelemetry(tmp_path)
    assert adapter.observe_stage(5, "decode", count=2, timestamp_ns=9_800_000_000)
    assert not adapter.observe_stage(5, "decode", count=1, timestamp_ns=9_900_000_000)
    assert observe_frame(adapter, 5, frame=4, pts=200)
    assert not observe_frame(adapter, 5, frame=3, pts=201, stamp=9_950_000_000)
    assert not observe_frame(adapter, 5, frame=5, pts=199, stamp=9_950_000_000)
    assert adapter.publish_once(now_ns=10_000_000_000, epoch_ms=1)
    initial = read_camera_snapshot("CAM-06", now_monotonic_ns=10_000_000_000)
    assert initial is not None
    assert adapter.publish_once(now_ns=12_100_000_000, epoch_ms=2)
    assert read_camera_snapshot("CAM-06", now_monotonic_ns=12_100_000_000) is None
    assert not adapter.paths[6].exists()
    assert adapter.reset_source(5)
    assert adapter.publish_once(now_ns=12_200_000_000, epoch_ms=3)
    assert read_camera_snapshot("CAM-06", now_monotonic_ns=12_200_000_000) is None
    snapshot = MonitoringTelemetryReader(adapter.paths[0]).read(now_monotonic_ns=12_200_000_000)
    assert not any(row["online"] for row in snapshot["cameras"])
    assert snapshot["runtime"]["shared_pipeline_status"] == "unknown"
    assert observe_frame(adapter, 5, frame=0, pts=0, stamp=12_250_000_000)
    assert adapter.publish_once(now_ns=12_300_000_000, epoch_ms=4)
    restarted = read_camera_snapshot("CAM-06", now_monotonic_ns=12_300_000_000)
    assert restarted is not None and restarted["generation"] != initial["generation"]
    assert adapter.close()


def test_reconnecting_source_is_explicit_and_stale_snapshot_fails_offline(tmp_path):
    adapter = StagedTelemetry(tmp_path)
    now = time.monotonic_ns()
    assert adapter.observe_pipeline("playing", timestamp_ns=now)
    assert adapter.observe_detector(True, timestamp_ns=now)
    assert adapter.observe_tracker(True, timestamp_ns=now)
    for source in range(6):
        for stage in ("decode", "mux", "pgie", "tracker", "preview"):
            assert adapter.observe_stage(source, stage, count=1, timestamp_ns=now)
    assert adapter.observe_source_lifecycle(1, "online", timestamp_ns=now + 1,
                                            source_epoch=0)
    assert observe_frame(adapter, 1, stamp=now + 2)
    assert adapter.observe_source_lifecycle(1, "reconnecting", timestamp_ns=now + 3,
                                            source_epoch=0)
    assert adapter.publish_once(now_ns=now + 4, epoch_ms=1)
    snapshot = MonitoringTelemetryReader(adapter.paths[0]).read(now_monotonic_ns=now + 4)
    camera = snapshot["cameras"][1]
    assert camera["online"] is False
    assert camera["current_state"] == "RECONNECTING"
    assert read_camera_snapshot("CAM-02", now_monotonic_ns=now + 4) is None

    expired = MonitoringTelemetryReader(adapter.paths[0]).read(
        now_monotonic_ns=now + 10_000_000_000)
    assert expired["telemetry_status"] == "offline"
    assert all(row["online"] is False and row["current_state"] == "OFFLINE"
               for row in expired["cameras"])
    assert adapter.close()


def test_health_derived_reconnecting_state_does_not_inflate_native_reconnect_count(tmp_path):
    adapter = StagedTelemetry(tmp_path)
    now = time.monotonic_ns()
    assert adapter.observe_source_lifecycle(0, "online", timestamp_ns=now,
                                            source_epoch=0)
    assert adapter.observe_source_lifecycle(0, "reconnecting", timestamp_ns=now + 1,
                                            source_epoch=0, count_reconnect=False)
    assert adapter.reconnects[0] == 0
    assert adapter.observe_source_lifecycle(0, "online", timestamp_ns=now + 2,
                                            source_epoch=1, count_reconnect=True)
    assert adapter.reconnects[0] == 1
    assert adapter.close()


def test_source_generation_preserves_reconnect_count_if_state_event_is_coalesced(tmp_path):
    adapter = StagedTelemetry(tmp_path)
    assert adapter.observe_source_lifecycle(5, "online", timestamp_ns=10, source_epoch=0)
    # The native pump is latest-only; even if reconnecting was coalesced away,
    # generation increments originate only from observed source reset events.
    assert adapter.observe_source_lifecycle(5, "online", timestamp_ns=20, source_epoch=2)
    assert adapter.reconnects[5] == 2
    assert adapter.close()


def test_actual_ml_readiness_rejects_missing_preview(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    monkeypatch.setenv("API_HOST", "127.0.0.1")
    monkeypatch.setenv("ML_HOST", "127.0.0.1")
    monkeypatch.setenv("API_PORT", "8100")
    monkeypatch.setenv("ML_PORT", "8101")
    import src.runtime.ml.main as ml

    adapter = StagedTelemetry(tmp_path)
    now = 10_000_000_000
    assert adapter.observe_pipeline("playing", timestamp_ns=now)
    assert adapter.observe_detector(True, timestamp_ns=now)
    assert adapter.observe_tracker(True, timestamp_ns=now)
    for source in range(6):
        for stage in ("decode", "mux", "pgie", "tracker"):
            assert adapter.observe_stage(source, stage, count=1, timestamp_ns=now)
    assert adapter.publish_once(now_ns=now, epoch_ms=1)
    reader = MonitoringTelemetryReader(adapter.paths[0])
    raw = json.loads(adapter.paths[0].read_text())
    assert raw["runtime"]["six_camera_ready"] is False
    assert raw["runtime"]["six_camera_readiness"] == "not_ready"
    assert raw["runtime"]["analytics_status"] == "degraded"
    monkeypatch.setattr(ml, "telemetry", type("Reader", (), {"read": lambda self: reader.read(now_monotonic_ns=now)})())
    assert ml.health()["six_camera_readiness"] == "not_ready"
    for source in range(6):
        assert adapter.observe_stage(source, "preview", count=1, timestamp_ns=now)
    assert adapter.publish_once(now_ns=now + 1, epoch_ms=2)
    raw = json.loads(adapter.paths[0].read_text())
    assert raw["runtime"]["six_camera_ready"] is True
    assert raw["runtime"]["six_camera_readiness"] == "ready"
    assert raw["runtime"]["analytics_status"] == "ready"
    monkeypatch.setattr(ml, "telemetry", type("Reader", (), {"read": lambda self: reader.read(now_monotonic_ns=now + 1)})())
    assert ml.health()["six_camera_readiness"] == "ready"
    assert adapter.observe_pipeline("stopped", timestamp_ns=now + 2)
    assert adapter.publish_once(now_ns=now + 3, epoch_ms=3)
    raw = json.loads(adapter.paths[0].read_text())
    assert raw["runtime"]["six_camera_ready"] is False
    assert raw["runtime"]["six_camera_readiness"] == "not_ready"
    assert raw["runtime"]["analytics_status"] == "unavailable"
    monkeypatch.setattr(ml, "telemetry", type("Reader", (), {"read": lambda self: reader.read(now_monotonic_ns=now + 3)})())
    assert ml.health()["six_camera_readiness"] == "not_ready"
    assert adapter.close()


def test_stage_progress_alone_does_not_invent_pipeline_or_detector_status(tmp_path):
    adapter = StagedTelemetry(tmp_path)
    for source in range(6):
        for stage in ("decode", "mux", "pgie", "tracker", "preview"):
            assert adapter.observe_stage(source, stage, count=1, timestamp_ns=1_000_000_000)
    assert adapter.publish_once(now_ns=1_100_000_000, epoch_ms=1)
    result = MonitoringTelemetryReader(adapter.paths[0]).read(now_monotonic_ns=1_100_000_000)
    assert result["telemetry_status"] == "offline"
    assert result["runtime"]["detector_enabled"] is None
    assert result["runtime"]["shared_pipeline_status"] == "unknown"
    assert adapter.close()


def test_native_counter_rates_survive_faster_ipc_publication_without_qt_fps(tmp_path):
    adapter = StagedTelemetry(tmp_path)
    start = 10_000_000_000
    assert adapter.observe_pipeline("playing", timestamp_ns=start)
    for stage in ("decode", "mux", "pgie", "tracker"):
        assert adapter.observe_stage(0, stage, count=1, timestamp_ns=start)
    assert adapter.publish_once(now_ns=start + 100_000_000, epoch_ms=1)
    for stage in ("decode", "mux", "pgie", "tracker"):
        assert adapter.observe_stage(0, stage, count=21, timestamp_ns=start + 1_000_000_000)
    assert adapter.publish_once(now_ns=start + 1_100_000_000, epoch_ms=2)
    assert adapter.publish_once(now_ns=start + 1_350_000_000, epoch_ms=3)
    row = MonitoringTelemetryReader(adapter.paths[0]).read(
        now_monotonic_ns=start + 1_350_000_000)["cameras"][0]
    assert row["source_fps"] == 20.0
    assert row["mux_fps"] == 20.0
    assert row["infer_hz"] == 20.0
    assert row["tracker_fps"] == 20.0
    assert row["render_fps"] is None  # No Qt presentation observation.
    assert row["preview_fps"] is None
    assert adapter.publish_once(now_ns=start + 3_100_000_000, epoch_ms=4)
    stale = MonitoringTelemetryReader(adapter.paths[0]).read(
        now_monotonic_ns=start + 3_100_000_000)["cameras"][0]
    assert stale["source_fps"] is None
    assert adapter.reset_source(0)
    assert adapter.publish_once(now_ns=start + 3_200_000_000, epoch_ms=5)
    reset = MonitoringTelemetryReader(adapter.paths[0]).read(
        now_monotonic_ns=start + 3_200_000_000)["cameras"][0]
    assert reset["source_fps"] is None
    assert adapter.close()


def test_observed_pipeline_state_is_distinct_from_preview_gated_health(tmp_path):
    adapter = StagedTelemetry(tmp_path)
    now = 10_000_000_000
    assert adapter.observe_pipeline("playing", timestamp_ns=now)
    assert adapter.publish_once(now_ns=now + 1, epoch_ms=1)
    runtime = MonitoringTelemetryReader(adapter.paths[0]).read(
        now_monotonic_ns=now + 1)["runtime"]
    assert runtime["pipeline_observed_state"] == "playing"
    assert runtime["shared_pipeline_status"] == "unknown"
    assert runtime["six_camera_ready"] is False
    assert adapter.observe_pipeline("error", timestamp_ns=now + 2)
    assert adapter.publish_once(now_ns=now + 3, epoch_ms=2)
    runtime = MonitoringTelemetryReader(adapter.paths[0]).read(
        now_monotonic_ns=now + 3)["runtime"]
    assert runtime["pipeline_observed_state"] == "error"
    assert runtime["shared_pipeline_status"] == "unhealthy"
    assert adapter.observe_pipeline("stopped", timestamp_ns=now + 4)
    assert adapter.publish_once(now_ns=now + 5, epoch_ms=3)
    runtime = MonitoringTelemetryReader(adapter.paths[0]).read(
        now_monotonic_ns=now + 5)["runtime"]
    assert runtime["pipeline_observed_state"] == "stopped"
    assert runtime["six_camera_ready"] is False
    assert adapter.publish_once(now_ns=now + 3_000_000_000, epoch_ms=4)
    runtime = MonitoringTelemetryReader(adapter.paths[0]).read(
        now_monotonic_ns=now + 3_000_000_000)["runtime"]
    assert runtime["pipeline_observed_state"] == "unknown"
    assert adapter.close()


def test_owner_safety_and_invalid_object_ids(tmp_path):
    foreign = tmp_path / "v11_monitoring_telemetry_v1.json"
    foreign.write_text("foreign")
    with pytest.raises(FileExistsError):
        StagedTelemetry(tmp_path)
    assert foreign.read_text() == "foreign"
    foreign.unlink()
    adapter = StagedTelemetry(tmp_path)
    for native in (-1, (1 << 64) - 1):
        with pytest.raises(ValueError):
            observe_frame(adapter, 0, objects=[{"class_id": 0, "native_track_id": native, "bbox": [1, 2, 4, 6]}])
    assert adapter.publish_once(now_ns=10_000_000_000, epoch_ms=1)
    replacement = tmp_path / "replacement"
    replacement.write_text("foreign replacement")
    os.replace(replacement, adapter.paths[0])
    with pytest.raises(RuntimeError, match="ownership"):
        adapter.publish_once(now_ns=10_100_000_000, epoch_ms=2)
    assert adapter.close()
    assert adapter.paths[0].read_text() == "foreign replacement"


def test_overlapping_publication_and_probe_updates_drop_instead_of_wait(tmp_path):
    adapter = StagedTelemetry(tmp_path)
    adapter.lock.acquire()
    try:
        assert not adapter.observe_stage(0, "decode", count=1, timestamp_ns=1)
    finally:
        adapter.lock.release()
    adapter.publish_lock.acquire()
    try:
        assert not adapter.publish_once(now_ns=10, epoch_ms=1)
    finally:
        adapter.publish_lock.release()


def test_atomic_monitor_updates_remain_reader_compatible(tmp_path):
    adapter = StagedTelemetry(tmp_path)
    assert adapter.observe_pipeline("playing", timestamp_ns=time.monotonic_ns())
    assert adapter.publish_once()
    errors = []
    def publish():
        for _ in range(100):
            adapter.publish_once()
    worker = threading.Thread(target=publish)
    worker.start()
    reader = MonitoringTelemetryReader(adapter.paths[0])
    while worker.is_alive():
        result = reader.read()
        # A synthetic lifecycle observation may legitimately become stale
        # while the writer runs; atomicity requires valid, complete snapshots.
        if str(result.get("reason", "")).startswith("telemetry_invalid") or len(result["cameras"]) != 6:
            errors.append(result.get("reason"))
    worker.join()
    assert not errors
    assert json.loads(adapter.paths[0].read_text())["sequence"] == 101
    assert adapter.close()
