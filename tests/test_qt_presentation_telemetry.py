"""CPU-only bounded Qt presentation telemetry tests; no cameras or Qt app."""
import json

from services.frontend.app import camera_wall as camera_wall_module
from services.frontend.app.camera_wall import PaintTelemetryAccumulator
from scripts.six_camera_live import soak_13h


def test_six_cards_map_to_expected_sources():
    cards = [PaintTelemetryAccumulator(f"CAM-{i:02d}", i - 1) for i in range(1, 7)]
    assert [card.snapshot(0)["expected_source_id"] for card in cards] == list(range(6))


def test_advancing_and_duplicate_sequences_are_distinguished():
    card = PaintTelemetryAccumulator("CAM-01", 0)
    card.observe_paint(1, 100)
    card.observe_paint(1, 200)
    card.observe_paint(2, 300)
    card.observe_paint(1, 400)
    row = card.snapshot(500)
    assert row["new_painted_frames"] == 2
    assert row["duplicate_paints"] == 2
    assert row["out_of_order_sequences"] == 1
    assert row["max_paint_gap_ns"] == 100


def test_stale_interval_is_fail_visible_and_identity_is_not_fabricated():
    card = PaintTelemetryAccumulator("CAM-06", 5)
    card.observe_state("stale", 100)
    card.observe_state("fresh", 250)
    row = card.snapshot(300)
    assert row["stale_intervals"] == 1
    assert row["max_stale_duration_ns"] == 150
    assert row["source_frame_identity"] == "NOT_OBSERVED_MOSAIC_V4"
    assert row["ipc_identity_scope"] == "composite_mosaic_v4"


def test_bounded_summary_has_no_payload_or_image_content():
    row = PaintTelemetryAccumulator("CAM-03", 2).snapshot(1)
    assert set(row) <= {
        "type", "camera_id", "expected_source_id", "ipc_identity_scope",
        "sequence_scope", "paint_scope", "per_camera_source_freshness",
        "source_frame_identity", "latest_painted_sequence",
        "source_frame_identity_reason",
        "latest_paint_monotonic_ns", "latest_progress_monotonic_ns",
        "new_painted_frames", "duplicate_paints",
        "out_of_order_sequences", "max_paint_gap_ns", "stale_intervals",
        "current_stale_age_ns", "max_stale_duration_ns", "clock_domain",
    }


def test_repeated_paint_of_same_sequence_does_not_refresh_progress():
    card = PaintTelemetryAccumulator("CAM-01", 0)
    card.observe_paint(1, 100)
    card.observe_paint(1, 200)
    row = card.snapshot(300)
    assert row["latest_paint_monotonic_ns"] == 200
    assert row["latest_progress_monotonic_ns"] == 100


def test_shared_composite_sequence_cannot_pass_per_camera_identity():
    cards = [PaintTelemetryAccumulator(f"CAM-{i:02d}", i - 1)
             for i in range(1, 7)]
    for sequence, now in ((1, 100), (2, 200), (3, 300)):
        for card in cards:
            card.observe_paint(sequence, now)
    rows = [card.snapshot(400) for card in cards]
    assert all(row["ipc_identity_scope"] == "composite_mosaic_v4" for row in rows)
    assert all(row["source_frame_identity"] ==
               "NOT_OBSERVED_MOSAIC_V4" for row in rows)
    assert not all(row["source_frame_identity"] == "VERIFIED_PER_TILE" for row in rows)
    assert soak_13h.qt_source_identity_verified({
        row["expected_source_id"]: row for row in rows
    }) is False
    assert soak_13h.qt_source_identity_verified({
        source_id: {"source_frame_identity": "VERIFIED_PER_TILE"}
        for source_id in range(6)
    }) is False


def test_frozen_cam02_cannot_be_inferred_from_advancing_composite():
    # The simulated native sources show CAM-02 frozen while the others advance.
    # Mosaic v4 delivers only one advancing sequence, which Qt fans out to all
    # six widgets; therefore no source-specific Qt verdict is available.
    source_counts = {source: (1 if source == 1 else 3) for source in range(6)}
    assert source_counts[1] == 1
    assert all(source_counts[source] == 3 for source in (0, 2, 3, 4, 5))
    cards = [PaintTelemetryAccumulator(f"CAM-{i:02d}", i - 1)
             for i in range(1, 7)]
    for sequence, now in ((1, 100), (2, 200), (3, 300)):
        for card in cards:
            card.observe_paint(sequence, now)
    rows = [card.snapshot(400) for card in cards]
    assert all(row["new_painted_frames"] == 3 for row in rows)
    assert all(row["per_camera_source_freshness"] ==
               "NOT_OBSERVED_MOSAIC_V4" for row in rows)
    assert soak_13h.qt_source_identity_verified({
        row["expected_source_id"]: row for row in rows
    }) is False


def test_native_progress_generation_does_not_become_tile_identity():
    native_progress = {
        "source_id": 1, "source_generation": 3,
        "stages": [{"count": 500, "last_ns": 900}],
    }
    painted = PaintTelemetryAccumulator("CAM-02", 1)
    painted.observe_paint(700, 1_000)
    row = painted.snapshot(1_100)
    assert native_progress["source_generation"] == 3
    assert row["source_frame_identity"] == "NOT_OBSERVED_MOSAIC_V4"
    assert row["per_camera_source_freshness"] == "NOT_OBSERVED_MOSAIC_V4"


def test_tiler_cached_old_cam02_pixels_never_receive_current_batch_identity():
    cached_tile_identity = {"source_id": 1, "source_generation": 0,
                            "frame_sequence": 40, "valid": True}
    current_batch_identities = [{"source_id": i, "source_generation": 1,
                                 "frame_sequence": 500 + i}
                                for i in (0, 2, 3, 4, 5)]
    assert cached_tile_identity["frame_sequence"] == 40
    assert all(row["frame_sequence"] > 40 for row in current_batch_identities)
    cam02 = PaintTelemetryAccumulator("CAM-02", 1)
    cam02.observe_paint(900, 10_000)  # New composite sequence; CAM-02 crop may be cached.
    summary = cam02.snapshot(11_000)
    assert summary["source_frame_identity"] == "NOT_OBSERVED_MOSAIC_V4"
    assert soak_13h.qt_source_identity_verified({1: summary}) is False


def test_static_pixels_with_advancing_composite_sequence_are_not_source_freshness():
    static_pixels = b"synthetic-static-crop"
    card = PaintTelemetryAccumulator("CAM-04", 3)
    for sequence, now in ((10, 100), (11, 200), (12, 300)):
        assert static_pixels == b"synthetic-static-crop"
        card.observe_paint(sequence, now)
    row = card.snapshot(400)
    assert row["new_painted_frames"] == 3
    assert row["sequence_scope"] == "shared_composite_ipc_sequence"
    assert row["source_frame_identity"] == "NOT_OBSERVED_MOSAIC_V4"


def test_thirteen_hour_summary_budget_stays_below_report_limit():
    """The 60-second summaries plus bounded detail samples fit in 32 MiB."""
    hours = soak_13h.PLAYING_OBSERVATION_SECONDS // 3600
    summary_intervals = soak_13h.PLAYING_OBSERVATION_SECONDS // 60
    rows = []
    for interval in range(summary_intervals + 1):
        for source_id in range(6):
            rows.append(PaintTelemetryAccumulator(
                f"CAM-{source_id + 1:02d}", source_id
            ).snapshot(interval * 60_000_000_000))
            rows.append({
                "type": "qt_composite_paint_rate_summary",
                "camera_id": f"CAM-{source_id + 1:02d}",
                "source_id": source_id,
                "first_mosaic_sequence": interval * 600,
                "last_mosaic_sequence": interval * 600 + 599,
                "distinct_composites_painted": 600,
                "interval_monotonic_ns": 60_000_000_000,
                "qt_paint_fps": 10.0,
                "clock_domain": "CLOCK_MONOTONIC",
            })
        rows.append({
            "type": "qt_ui_heartbeat",
            "heartbeat_monotonic_ns": interval * 60_000_000_000,
            "event_loop_tick_count": 120,
            "max_frame_tick_gap_ns": 250_000_000,
            "per_camera": {f"CAM-{i:02d}": {"sequence": interval}
                            for i in range(1, 7)},
            "clock_domain": "CLOCK_MONOTONIC",
        })
    # The detailed path is capped at 240 samples per card.
    rows.extend({"type": "qt_detail", "camera_id": f"CAM-{i:02d}",
                 "sequence": n, "bounded_timing_fields": "x" * 4096,
                 "clock_domain": "CLOCK_MONOTONIC"}
                for i in range(1, 7) for n in range(240))
    encoded = sum(len(json.dumps(row, separators=(",", ":"))) + 1
                  for row in rows)
    assert hours == 13
    assert encoded < soak_13h.REPORT_MAX_BYTES


def test_qt_budget_has_interval_evidence_for_each_card():
    summary_intervals = soak_13h.PLAYING_OBSERVATION_SECONDS // 60
    assert summary_intervals == 780
    assert summary_intervals * 60 == soak_13h.PLAYING_OBSERVATION_SECONDS


def test_qt_record_consumer_rejects_malformed_and_oversized_rows(tmp_path):
    path = tmp_path / "qt.jsonl"
    path.write_bytes(
        b'{"type":"qt_ui_heartbeat","heartbeat_monotonic_ns":1}\n'
        b'{"type":"not-telemetry"}\n'
        b'{"type":"qt_card_presentation_summary","expected_source_id":0}\n'
        b'not-json\n'
        + b"x" * 20_000 + b"\n"
    )
    offset, rows, readable = soak_13h.consume_qt_records(path, 0)
    assert readable is True
    assert offset == path.stat().st_size
    assert [row["type"] for row in rows] == [
        "qt_ui_heartbeat", "qt_card_presentation_summary"
    ]


def test_qt_record_consumer_replays_partial_tail_after_writer_flush(tmp_path):
    path = tmp_path / "qt-partial.jsonl"
    path.write_bytes(b'{"type":"qt_ui_heartbeat","heartbeat_monotonic_ns":1')
    offset, rows, readable = soak_13h.consume_qt_records(path, 0)
    assert readable is True and rows == [] and offset == 0
    with path.open("ab") as stream:
        stream.write(b'}\n')
    offset, rows, readable = soak_13h.consume_qt_records(path, offset)
    assert readable is True and offset == path.stat().st_size
    assert rows[0]["type"] == "qt_ui_heartbeat"


def test_periodic_summary_is_flushed_for_supervisor_visibility(tmp_path):
    output = tmp_path / "qt-live.jsonl"
    camera_wall_module._flush_timing_handles()
    camera_wall_module._write_timing_row(output, {
        "type": "qt_card_presentation_summary", "expected_source_id": 1,
        "source_frame_identity": "NOT_OBSERVED_MOSAIC_V4",
    })
    assert json.loads(output.read_text().splitlines()[0])["expected_source_id"] == 1
    camera_wall_module._flush_timing_handles()
