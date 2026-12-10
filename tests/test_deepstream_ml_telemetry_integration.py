from __future__ import annotations

import json
import os
import time
import pytest

from src.ipc.monitoring_telemetry_ipc_v1 import MonitoringTelemetryReader
from src.tracking.tracked_object_ipc_v1 import read_camera_snapshot
from src.runtime.telemetry_receiver import (
    NativeTelemetryReceiver, TelemetryPublisherLoop,
)
from src.runtime.telemetry_staging import StagedTelemetry


def test_isolated_mosaic_identity_is_captured_before_tiler_not_from_composite():
    root = __import__("pathlib").Path(__file__).resolve().parents[1]
    source_path = root / ".runtime/deepstream-ml-telemetry-offline-20261028-r1/sources/apps/sample_apps/deepstream-app/mosaic_preview_branch.c"
    if not source_path.is_file():
        pytest.skip("Historical native telemetry snapshot is unavailable")
    source = source_path.read_text()
    pre_tiler = source.split("fullscreen_analytics_probe (", 1)[1].split(
        "clone_fullscreen_batch_buffer (", 1)[0]
    post_tiler = source.split("camera_labels_probe (", 1)[1].split(
        "static gboolean\nstats_tick", 1)[0]
    assert "remember_mosaic_frame_identity (preview, source," in pre_tiler
    assert "remember_mosaic_frame_identity (preview, buffer," not in post_tiler
    assert "identity->valid = FALSE;" in source.split(
        "note_published_mosaic_sources (", 1)[1].split("static gchar *make_fullscreen_snapshot", 1)[0]
    assert "if (ok)\n    note_published_mosaic_sources (preview, buffer);" in source


def _line(kind: str, payload: dict) -> str:
    return kind + " " + json.dumps(payload, separators=(",", ":"))


def _progress(source: int, stamp: int, *, epoch: int = 1, offset: int = 0,
              include_preview: bool = True) -> str:
    values = [
        (100 + offset, 100, 0),
        (100 + offset, 100, 0),
        (100 + offset, 100, 2),
        (100 + offset, 100, 2),
        (100 + offset, 100, 0),
    ]
    if not include_preview:
        values[4] = (0, 0, 0)
    return _line("SIX_PROGRESS", {
        "source_id": source, "camera_id": f"CAM-{source + 1:02d}",
        "monotonic_ns": stamp, "fatal_metadata": False,
        "source_generation": epoch,
        "stages": [dict(count=count, last_ns=(stamp if count else 0), objects=objects)
                   for count, _, objects in values],
    })


def _tracker_frame(source: int, stamp: int, frame: int, pts: int,
                   *, epoch: int = 1, two_people: bool = True) -> str:
    objects = ([{
        "class_id": 0, "native_track_id": 0, "bbox": [10, 20, 110, 220],
        "detector_bbox": [11, 21, 109, 219], "tracker_bbox": [10, 20, 110, 220],
        "rect_params": [10, 20, 110, 220], "detector_confidence": 0.91,
        "tracker_confidence": 0.8,
    }] if two_people else [])
    if two_people:
        objects.append({
            "class_id": 0, "native_track_id": (1 << 63) + 55,
            "bbox": [200, 30, 280, 210], "detector_bbox": [202, 31, 278, 209],
            "tracker_bbox": [200, 30, 280, 210], "rect_params": [200, 30, 280, 210],
            "detector_confidence": 0.78, "tracker_confidence": 0.65,
        })
    return _line("SIX_TRACKER_FRAME", {
        "source_id": source, "camera_id": f"CAM-{source + 1:02d}",
        "frame_num": frame, "pts_ns": pts, "pts_valid": True,
        "monotonic_ns": stamp, "source_generation": epoch,
        "source_frame_width": 2560 + source, "source_frame_height": 1440,
        "pipeline_width": 1920, "pipeline_height": 1080,
        "complete": True,
        "objects": objects,
        "detector_proposals": [
            {"proposal_index": 0, "confidence": 0.91, "bbox": [11, 21, 109, 219]},
            {"proposal_index": 1, "confidence": 0.78, "bbox": [202, 31, 278, 209]},
        ] if two_people else [],
    })


def _ready_input(receiver: NativeTelemetryReceiver, *, stamp: int,
                 include_preview: bool = True) -> None:
    assert receiver.ingest(_line("SIX_PIPELINE", {"status": "playing", "monotonic_ns": stamp}), received_ns=stamp)
    assert receiver.ingest(_line("SIX_COMPONENT", {
        "component": "detector", "enabled": True, "monotonic_ns": stamp}), received_ns=stamp)
    assert receiver.ingest(_line("SIX_COMPONENT", {
        "component": "tracker", "enabled": True, "monotonic_ns": stamp}), received_ns=stamp)
    for source in range(6):
        assert receiver.ingest(_progress(source, stamp, include_preview=include_preview), received_ns=stamp)
        assert receiver.ingest(_tracker_frame(source, stamp, 12, 900 + source), received_ns=stamp)


def _ml_health(snapshot, monkeypatch):
    from src.runtime.ml import main as ml_main

    monkeypatch.setattr(ml_main.telemetry, "read", lambda: snapshot)
    return ml_main.health()


def test_native_records_to_exact_reader_schemas_and_real_readiness(tmp_path, monkeypatch):
    monkeypatch.setenv("V11_TRACKED_OBJECT_FEED_DIR", str(tmp_path))
    publisher = StagedTelemetry(tmp_path)
    receiver = NativeTelemetryReceiver(publisher)
    now = time.monotonic_ns()
    _ready_input(receiver, stamp=now)
    assert publisher.publish_once(now_ns=now + 1, epoch_ms=1234)

    monitoring = MonitoringTelemetryReader(publisher.paths[0]).read(now_monotonic_ns=now + 1)
    assert [row["camera_id"] for row in monitoring["cameras"]] == [f"CAM-{i:02d}" for i in range(1, 7)]
    assert monitoring["runtime"]["shared_pipeline_status"] == "healthy"
    assert monitoring["runtime"]["detector_enabled"] is True
    assert monitoring["runtime"]["tracker_active"] is True
    assert all(row["online"] and row["current_box_count"] == 2 for row in monitoring["cameras"])
    assert all(row["age_since_last_preview_ms"] is not None for row in monitoring["cameras"])
    health = _ml_health(monitoring, monkeypatch)
    assert health["analytics_status"] == "ready"
    assert health["six_camera_readiness"] == "ready"

    for source in range(6):
        feed = read_camera_snapshot(f"CAM-{source + 1:02d}", now_monotonic_ns=now + 1)
        assert feed is not None
        assert feed["source_id"] == source
        assert feed["objects"][0]["native_track_id"] == 0
        assert feed["objects"][1]["native_track_id"] == (1 << 63) + 55
        assert feed["objects"][0]["tracker_bbox"] == [10, 20, 110, 220]
        assert len(feed["detector_proposals"]) == 2
    assert publisher.close()
    assert all(not path.exists() for path in publisher.paths)


def test_zero_people_is_a_real_frame_and_partial_batch_fails_readiness(tmp_path, monkeypatch):
    monkeypatch.setenv("V11_TRACKED_OBJECT_FEED_DIR", str(tmp_path))
    publisher = StagedTelemetry(tmp_path)
    receiver = NativeTelemetryReceiver(publisher)
    now = time.monotonic_ns()
    assert receiver.ingest(_line("SIX_PIPELINE", {"status": "playing", "monotonic_ns": now}), received_ns=now)
    assert receiver.ingest(_line("SIX_COMPONENT", {"component": "detector", "enabled": True,
                                                       "monotonic_ns": now}), received_ns=now)
    assert receiver.ingest(_line("SIX_COMPONENT", {"component": "tracker", "enabled": True,
                                                       "monotonic_ns": now}), received_ns=now)
    for source in range(4):
        assert receiver.ingest(_progress(source, now), received_ns=now)
        assert receiver.ingest(_tracker_frame(source, now, 20, source, two_people=False), received_ns=now)
    assert publisher.publish_once(now_ns=now + 1, epoch_ms=1)
    result = MonitoringTelemetryReader(publisher.paths[0]).read(now_monotonic_ns=now + 1)
    assert result["runtime"]["shared_pipeline_status"] == "unknown"
    assert result["runtime"]["online_camera_count"] == 4
    health = _ml_health(result, monkeypatch)
    assert health["analytics_status"] == "degraded"
    assert health["six_camera_readiness"] == "not_ready"
    empty = read_camera_snapshot("CAM-01", now_monotonic_ns=now + 1)
    assert empty is not None and empty["objects"] == [] and empty["detector_proposals"] == []
    assert publisher.close()


def test_missing_preview_or_lifecycle_never_reports_analytics_ready(tmp_path):
    publisher = StagedTelemetry(tmp_path)
    receiver = NativeTelemetryReceiver(publisher)
    now = time.monotonic_ns()
    _ready_input(receiver, stamp=now, include_preview=False)
    assert publisher.publish_once(now_ns=now + 1, epoch_ms=1)
    snap = MonitoringTelemetryReader(publisher.paths[0]).read(now_monotonic_ns=now + 1)
    assert snap["runtime"]["shared_pipeline_status"] == "unknown"
    assert snap["cameras"][0]["age_since_last_preview_ms"] is None

    assert publisher.close()
    other = StagedTelemetry(tmp_path)
    other_receiver = NativeTelemetryReceiver(other)
    for source in range(6):
        assert other_receiver.ingest(_progress(source, now), received_ns=now)
        assert other_receiver.ingest(_tracker_frame(source, now, 1, source), received_ns=now)
    assert other.publish_once(now_ns=now + 1, epoch_ms=1)
    snap = MonitoringTelemetryReader(other.paths[0]).read(now_monotonic_ns=now + 1)
    assert snap["telemetry_status"] == "offline"
    assert snap["runtime"]["detector_enabled"] is None
    assert snap["runtime"]["shared_pipeline_status"] == "unknown"
    assert other.close()


def test_reconnect_resets_generation_and_clears_old_frame(tmp_path, monkeypatch):
    monkeypatch.setenv("V11_TRACKED_OBJECT_FEED_DIR", str(tmp_path))
    publisher = StagedTelemetry(tmp_path)
    receiver = NativeTelemetryReceiver(publisher)
    now = time.monotonic_ns()
    assert receiver.ingest(_progress(5, now, epoch=1), received_ns=now)
    assert receiver.ingest(_tracker_frame(5, now, 50, 100, epoch=1), received_ns=now)
    assert publisher.publish_once(now_ns=now + 1, epoch_ms=1)
    before = read_camera_snapshot("CAM-06", now_monotonic_ns=now + 1)
    assert before is not None
    before_telemetry = MonitoringTelemetryReader(publisher.paths[0]).read(
        now_monotonic_ns=now + 1)
    assert before_telemetry["cameras"][5]["age_since_last_preview_ms"] is not None
    assert receiver.ingest(_line("SIX_SOURCE_STATE", {
        "source_id": 5, "camera_id": "CAM-06", "state": "reconnecting",
        "source_generation": 2, "monotonic_ns": now + 2}), received_ns=now + 2)
    assert receiver.ingest(_line("SIX_SOURCE_STATE", {
        "source_id": 5, "camera_id": "CAM-06", "state": "reconnecting",
        "source_generation": 2, "monotonic_ns": now + 3}), received_ns=now + 3)
    assert publisher.publish_once(now_ns=now + 3, epoch_ms=2)
    assert read_camera_snapshot("CAM-06", now_monotonic_ns=now + 3) is None
    reconnecting = MonitoringTelemetryReader(publisher.paths[0]).read(
        now_monotonic_ns=now + 3)
    assert reconnecting["cameras"][5]["age_since_last_preview_ms"] is None
    assert receiver.ingest(_tracker_frame(5, now + 4, 0, 0, epoch=2), received_ns=now + 4)
    assert receiver.ingest(_progress(5, now + 5, epoch=2), received_ns=now + 5)
    assert publisher.publish_once(now_ns=now + 6, epoch_ms=3)
    after = read_camera_snapshot("CAM-06", now_monotonic_ns=now + 6)
    assert after is not None and after["generation"] != before["generation"]
    recovered = MonitoringTelemetryReader(publisher.paths[0]).read(now_monotonic_ns=now + 6)
    assert recovered["cameras"][5]["age_since_last_preview_ms"] is not None
    telemetry = MonitoringTelemetryReader(publisher.paths[0]).read(now_monotonic_ns=now + 6)
    assert telemetry["cameras"][5]["reconnects"] == 1
    assert publisher.close()


def test_out_of_order_invalid_mapping_and_invalid_pts_fail_closed(tmp_path, monkeypatch):
    monkeypatch.setenv("V11_TRACKED_OBJECT_FEED_DIR", str(tmp_path))
    publisher = StagedTelemetry(tmp_path)
    receiver = NativeTelemetryReceiver(publisher)
    now = time.monotonic_ns()
    wrong = json.loads(_progress(0, now).split(" ", 1)[1])
    wrong["camera_id"] = "CAM-02"
    assert not receiver.ingest(_line("SIX_PROGRESS", wrong), received_ns=now)
    assert receiver.ingest(_progress(0, now), received_ns=now)
    assert not receiver.ingest(_progress(0, now - 1, offset=1), received_ns=now)
    assert receiver.ingest(_tracker_frame(0, now, 10, 50), received_ns=now)
    invalid_pts = json.loads(_tracker_frame(0, now + 1, 11, 51).split(" ", 1)[1])
    invalid_pts["pts_valid"] = False
    invalid_pts["pts_ns"] = None
    assert receiver.ingest(_line("SIX_TRACKER_FRAME", invalid_pts), received_ns=now + 1)
    assert publisher.publish_once(now_ns=now + 2, epoch_ms=1)
    assert read_camera_snapshot("CAM-01", now_monotonic_ns=now + 2) is None
    assert receiver.invalid_records >= 1
    assert publisher.close()


def test_incomplete_native_frame_clears_owned_latest_snapshot(tmp_path, monkeypatch):
    monkeypatch.setenv("V11_TRACKED_OBJECT_FEED_DIR", str(tmp_path))
    publisher = StagedTelemetry(tmp_path)
    receiver = NativeTelemetryReceiver(publisher)
    now = time.monotonic_ns()
    assert receiver.ingest(_tracker_frame(2, now, 10, 55), received_ns=now)
    assert publisher.publish_once(now_ns=now + 1, epoch_ms=1)
    assert read_camera_snapshot("CAM-03", now_monotonic_ns=now + 1) is not None

    incomplete = json.loads(_tracker_frame(2, now + 2, 11, 56).split(" ", 1)[1])
    incomplete["complete"] = False
    assert receiver.ingest(_line("SIX_TRACKER_FRAME", incomplete), received_ns=now + 2)
    assert publisher.publish_once(now_ns=now + 3, epoch_ms=2)
    assert read_camera_snapshot("CAM-03", now_monotonic_ns=now + 3) is None
    assert publisher.source_epochs[2] == 1
    assert publisher.close()


def test_publisher_loop_stops_and_removes_only_owned_contracts(tmp_path):
    publisher = StagedTelemetry(tmp_path)
    loop = TelemetryPublisherLoop(publisher, period_sec=0.05)
    loop.start()
    time.sleep(0.12)
    assert publisher.paths[0].exists()
    assert loop.stop()
    assert loop.failure_code is None
    assert all(not path.exists() for path in publisher.paths)
    assert not (tmp_path / StagedTelemetry.LOCK_NAME).exists()


def test_preexisting_contract_files_are_never_overwritten(tmp_path):
    path = tmp_path / "v11_tracked_objects_cam03_v1.json"
    path.write_text("unrelated owner")
    try:
        StagedTelemetry(tmp_path)
    except FileExistsError:
        pass
    else:
        raise AssertionError("publisher accepted an unrelated existing contract")
    assert path.read_text() == "unrelated owner"
