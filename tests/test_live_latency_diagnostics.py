import json
import os
from pathlib import Path
import time

from services.gpu.runtime.latency_diagnostics import LatencyRunCollector
from services.gpu.runtime import live_launcher as live


def _native_sample(source_id=0, *, latency=3.0, frame=9, pts=90, sample_ns=1000,
                   exact=True, generation=4):
    return "SIX_LATENCY_SAMPLE " + json.dumps({
        "source_id": source_id,
        "camera_id": f"CAM-{source_id + 1:02d}",
        "frame_num": frame,
        "source_pts_ns": pts if exact else None,
        "frame_meta_exact_match": exact,
        "source_generation": generation if exact else None,
        "latency_ms": latency,
        "sample_monotonic_ns": sample_ns,
    })


def _qt_paint(camera="CAM-01", source_id=0, sequence=1, *, publish=100, read=200,
              image=300, paint=1100, inode=42):
    return {
        "measurement_scope": "mosaic_publication_to_qt_tile_paint",
        "camera_id": camera,
        "source_id": source_id,
        "mosaic_sequence": sequence,
        "t6_mosaic_publish_monotonic_ns": publish,
        "t7_ipc_read_completed_monotonic_ns": read,
        "t7b_owned_image_ready_monotonic_ns": image,
        "t8_qt_paint_complete_monotonic_ns": paint,
        "clock_order_valid": True,
        "time_namespace_inode": inode,
        "source_frame_identity": "NOT_OBSERVED_MOSAIC_V4",
    }


def test_native_latency_samples_validate_all_source_ids_and_report_nearest_rank():
    collector = LatencyRunCollector()
    collector.ingest_child_line('SIX_LATENCY_CLOCK {"clock":"CLOCK_MONOTONIC","time_namespace_inode":42}')
    for source_id in range(6):
        collector.ingest_child_line(_native_sample(
            source_id, latency=source_id + 1.0, frame=100 + source_id,
            pts=1000 + source_id, sample_ns=2000 + source_id))
    collector.ingest_child_line(_native_sample(latency=9.0, frame=10, pts=101,
                                                sample_ns=3_000_000_000))
    collector.ingest_child_line(_native_sample(latency=11.0, frame=11, pts=102,
                                                sample_ns=4_000_000_000))
    qt_file = Path("unused")
    snapshot = collector.snapshot(qt_file, host_time_namespace_inode=42)

    cams = snapshot["deepstream_decoder_input_to_sink_latency"]["per_camera"]
    assert cams["CAM-01"]["valid_sample_count"] == 3
    assert cams["CAM-01"]["p50"] == 9.0
    assert cams["CAM-01"]["p95"] == 11.0
    assert cams["CAM-01"]["max"] == 11.0
    assert cams["CAM-06"]["valid_sample_count"] == 1
    assert cams["CAM-06"]["source_frame_identity_match_count"] == 1
    assert snapshot["clock_domains"]["native_matches_host"] is True


def test_native_sample_parser_rejects_mapping_pts_and_nonfinite_errors():
    collector = LatencyRunCollector()
    collector.ingest_child_line(_native_sample(source_id=0, exact=False, pts=None))
    bad_mapping = json.loads(_native_sample(source_id=0).split(" ", 1)[1])
    bad_mapping["camera_id"] = "CAM-02"
    collector.ingest_child_line("SIX_LATENCY_SAMPLE " + json.dumps(bad_mapping))
    bad_pts = json.loads(_native_sample().split(" ", 1)[1])
    bad_pts["source_pts_ns"] = 999
    bad_pts["frame_meta_exact_match"] = False
    collector.ingest_child_line("SIX_LATENCY_SAMPLE " + json.dumps(bad_pts))
    bad_latency = json.loads(_native_sample().split(" ", 1)[1])
    bad_latency["latency_ms"] = float("nan")
    collector.ingest_child_line("SIX_LATENCY_SAMPLE " + json.dumps(bad_latency))
    summary = collector.snapshot(Path("missing"), host_time_namespace_inode=42)
    section = summary["deepstream_decoder_input_to_sink_latency"]
    assert section["observed"] == 4
    assert section["invalid"] == 3
    assert section["per_camera"]["CAM-01"]["valid_sample_count"] == 1
    assert section["samples"][0]["source_pts_ns"] is None


def test_native_sample_retention_is_bounded_and_counts_overflow():
    collector = LatencyRunCollector()
    for idx in range(721):
        collector.ingest_child_line(_native_sample(sample_ns=idx + 1))
    section = collector.snapshot(Path("missing"), host_time_namespace_inode=42)[
        "deepstream_decoder_input_to_sink_latency"]
    assert section["observed"] == 721
    assert len(section["samples"]) == 720
    assert section["collector_dropped"] == 1


def test_qt_publication_read_paint_metrics_require_same_monotonic_namespace(tmp_path):
    log = tmp_path / "qt.jsonl"
    rows = [_qt_paint(sequence=1, paint=1_000_100),
            _qt_paint(sequence=2, publish=1_000_000, read=1_000_100,
                      image=1_000_200, paint=2_000_000),
            {"measurement_scope": "qt_painted_composite_rate", "camera_id": "CAM-01",
             "source_id": 0, "first_mosaic_sequence": 1, "last_mosaic_sequence": 22,
             "distinct_composites_painted": 22, "interval_monotonic_ns": 1_000_000_000,
             "qt_paint_fps": 21.0, "time_namespace_inode": 42}]
    log.write_text("".join(json.dumps(row) + "\n" for row in rows))
    os.chmod(log, 0o600)
    collector = LatencyRunCollector()
    collector.ingest_child_line('SIX_LATENCY_CLOCK {"clock":"CLOCK_MONOTONIC","time_namespace_inode":42}')
    result = collector.snapshot(log, host_time_namespace_inode=42)
    section = result["composite_ipc_to_qt_paint"]
    assert section["clock_compatible"] is True
    assert section["per_camera_card"]["CAM-01"]["valid_sample_count"] == 2
    assert section["per_camera_card"]["CAM-01"]["max"] == 1.0
    assert section["host_ipc_read_to_qt_paint_per_camera_card"]["CAM-01"][
        "p50"] == 0.9999
    assert section["qt_presentation_fps_by_camera_card"]["CAM-01"]["p50"] == 21.0
    assert section["rows_without_per_source_identity"] == 2
    assert result["total_decoder_input_to_qt_latency"].startswith("NOT_MEASURED")


def test_qt_cross_clock_rows_are_not_joined_when_container_namespace_differs(tmp_path):
    log = tmp_path / "qt.jsonl"
    log.write_text(json.dumps(_qt_paint()) + "\n")
    os.chmod(log, 0o600)
    collector = LatencyRunCollector()
    collector.ingest_child_line('SIX_LATENCY_CLOCK {"clock":"CLOCK_MONOTONIC","time_namespace_inode":43}')
    result = collector.snapshot(log, host_time_namespace_inode=42)
    section = result["composite_ipc_to_qt_paint"]
    assert section["clock_compatible"] is False
    assert section["per_camera_card"]["CAM-01"]["valid_sample_count"] == 0
    assert section["invalid_clock_or_order_rows"] == 1


def test_private_latency_report_persists_success_and_failure_status(tmp_path):
    from services.shared.credential_redaction import CredentialRedactor

    for status in ("completed", "failed"):
        directory = tmp_path / status
        directory.mkdir(mode=0o700)
        qt_path = directory / "qt.jsonl"
        qt_path.write_text("")
        os.chmod(qt_path, 0o600)
        collector = LatencyRunCollector()
        collector.ingest_child_line('SIX_LATENCY_CLOCK {"clock":"CLOCK_MONOTONIC","time_namespace_inode":42}')
        diagnostics = live.ChildOutputDiagnostics()
        path = live._write_latency_run_report(
            report_dir=directory,
            collector=collector,
            qt_log_path=qt_path,
            host_time_namespace_inode=42,
            run_status=status,
            invocation_started=time.monotonic(),
            viewer_binary=None,
            viewer_sha256=None,
            failure_stage=None if status == "completed" else "container_shutdown",
            failure=None if status == "completed" else RuntimeError("exit 137"),
            docker_run_exit_code=0 if status == "completed" else 137,
            container_exit_code=0 if status == "completed" else 137,
            cleanup_checks={"cleanup_ok": True},
            child_output_drained=True,
            diagnostics=diagnostics,
            redactor=CredentialRedactor(),
        )
        report = json.loads(path.read_text())
        assert report["run_status"] == status
        assert report["exit_status"]["container_exit_code"] == (0 if status == "completed" else 137)
        assert path.stat().st_mode & 0o777 == 0o600


def test_latency_docker_environment_is_default_off_and_explicit(tmp_path):
    args = live._docker_args(
        "pinned", tmp_path, "bridge", None, None, "test",
        tmp_path / "viewer", tmp_path / "preview",
    )
    for flag in ("SIX_LIVE_LATENCY_SAMPLER=1", "NVDS_ENABLE_LATENCY_MEASUREMENT=1",
                 "NVDS_LATENCY_MEASUREMENT_SILENT=1"):
        assert flag not in args

    args = live._docker_args(
        "pinned", tmp_path, "bridge", None, None, "test",
        tmp_path / "viewer", tmp_path / "preview", telemetry_enabled=True,
        latency_measurement=True,
    )
    for flag in ("SIX_LIVE_LATENCY_SAMPLER=1", "NVDS_ENABLE_LATENCY_MEASUREMENT=1",
                 "NVDS_LATENCY_MEASUREMENT_SILENT=1"):
        assert args.count(flag) == 1
