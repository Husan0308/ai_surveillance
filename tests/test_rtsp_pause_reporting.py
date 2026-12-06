import json
import os
import stat
import time
from pathlib import Path

from services.gpu.runtime.live_launcher import (
    ChildOutputDiagnostics,
    _write_rtsp_pause_run_report,
)
from services.shared.credential_redaction import CredentialRedactor


def _snapshot_line(source_id: int, **counts) -> str:
    camera_id = f"CAM-{source_id + 1:02d}"
    fields = " ".join(f"{key}={value}" for key, value in counts.items())
    return ("SIX_RTSP_SHUTDOWN event=counter_snapshot phase=null_wait "
            f"source_id={source_id} camera_id={camera_id} {fields}\n")


def test_rtsp_shutdown_events_are_retained_separately_and_bounded():
    diagnostics = ChildOutputDiagnostics(max_events=1, max_rtsp_events=2)
    diagnostics.ingest("SIX_PROGRESS {\"source_id\":0,\"source_fps\":19}\n")
    diagnostics.ingest(_snapshot_line(0, pause_requests_observed=0,
                                      ordinary_pause_forwarded=0,
                                      shutdown_pause_suppressed=0,
                                      teardown_forwarded=0))
    diagnostics.ingest(_snapshot_line(4, pause_requests_observed=2,
                                      ordinary_pause_forwarded=1,
                                      shutdown_pause_suppressed=1,
                                      teardown_forwarded=1))
    diagnostics.ingest(_snapshot_line(5, pause_requests_observed=0,
                                      ordinary_pause_forwarded=0,
                                      shutdown_pause_suppressed=0,
                                      teardown_forwarded=0))

    result = diagnostics.snapshot()
    assert result["rtsp_shutdown_events_observed"] == 3
    assert result["rtsp_shutdown_events_dropped"] == 1
    assert len(result["rtsp_shutdown_events"]) == 2
    assert "source_id=5 camera_id=CAM-06" in result["rtsp_shutdown_events"][-1]
    assert "shutdown_pause_suppressed=0" in result["rtsp_shutdown_events"][-1]
    assert len(result["source_progress_messages"]) == 1
    assert diagnostics.null_completed.is_set() is False


def test_first_mosaic_label_metadata_survives_event_ring_churn():
    diagnostics = ChildOutputDiagnostics(max_events=1)
    layout = ('MOSAIC_LABEL_METADATA {"frame_meta_count":6,"num_frames_in_batch":6,'
              '"observed_source_mask":63,"source_id_pad_index":[0/0,1/1,2/2,3/3,4/4,5/5]}')
    diagnostics.ingest(layout)
    diagnostics.ingest("MOSAIC_PREVIEW_STATS {\"published\":1}\n")
    diagnostics.ingest("MOSAIC_PREVIEW_STATS {\"published\":2}\n")
    snapshot = diagnostics.snapshot()
    assert snapshot["mosaic_label_metadata"] == layout
    assert len(snapshot["diagnostic_events"]) == 1


def test_pixel_provenance_events_are_retained_complete_and_bounded():
    diagnostics = ChildOutputDiagnostics(
        max_events=1, max_line_chars=80,
        max_pixel_provenance_events=2, max_pixel_provenance_line_chars=20000,
    )
    sample_point = json.dumps({"rgb": [12, 34, 56]})
    records = [
        "MOSAIC_PIXEL_PROVENANCE {\"publication_sequence\":\"100\","
        f"\"sample_points\":[{','.join([sample_point] * 160)}]}}"
        for _ in range(3)
    ]
    for record in records:
        diagnostics.ingest(record)
    diagnostics.ingest("MOSAIC_PIXEL_PROVENANCE_SUMMARY {\"observations\":3}")
    diagnostics.ingest("MOSAIC_PREVIEW_STATS {\"published\":999}")

    snapshot = diagnostics.snapshot()
    assert snapshot["mosaic_pixel_provenance_events_observed"] == 3
    assert snapshot["mosaic_pixel_provenance_events_dropped"] == 1
    assert snapshot["mosaic_pixel_provenance_events"] == records[:2]
    assert all(len(record) > 1200 for record in snapshot["mosaic_pixel_provenance_events"])
    assert snapshot["mosaic_pixel_provenance_summary"].endswith('{"observations":3}')


def test_oversize_pixel_provenance_record_is_counted_not_saved_as_truncated_json():
    diagnostics = ChildOutputDiagnostics(max_pixel_provenance_line_chars=8)
    diagnostics.ingest('MOSAIC_PIXEL_PROVENANCE {"large":true}')
    snapshot = diagnostics.snapshot()
    assert snapshot["mosaic_pixel_provenance_events_observed"] == 1
    assert snapshot["mosaic_pixel_provenance_events_dropped"] == 1
    assert snapshot["mosaic_pixel_provenance_events"] == []


def test_report_preserves_zero_counters_and_incomplete_null_state(tmp_path: Path):
    report_dir = tmp_path / "private-reports"
    diagnostics = ChildOutputDiagnostics()
    diagnostics.ingest("SIX_SHUTDOWN event=pipeline_null_started\n")
    diagnostics.ingest(_snapshot_line(2, pause_requests_observed=0,
                                      ordinary_pause_forwarded=0,
                                      shutdown_pause_suppressed=0,
                                      teardown_forwarded=0))
    candidate = tmp_path / "deepstream-app"
    candidate.write_bytes(b"isolated-test-viewer")

    path = _write_rtsp_pause_run_report(
        report_dir=report_dir,
        run_status="failed",
        diagnostics=diagnostics,
        redactor=CredentialRedactor(),
        viewer_binary=candidate,
        invocation_started=time.monotonic() - 2.0,
        docker_run_exit_code=137,
        container_exit_code=137,
        container_state={"ExitCode": 137, "OOMKilled": False},
        cleanup_checks={"cleanup_ok": True},
        child_output_drained=False,
        failure_stage="container_shutdown",
        failure=RuntimeError("native shutdown did not complete"),
    )

    report = json.loads(path.read_text())
    assert report["exit_status"]["container_exit_code"] == 137
    assert report["exit_status"]["docker_run_exit_code"] == 137
    assert report["exit_status"]["container_state_before_removal"]["OOMKilled"] is False
    assert report["native_null_transition"] == {
        "started_marker_seen": True,
        "completed_marker_seen": False,
    }
    assert report["rtsp_shutdown_event_count"] == 1
    assert report["child_output_drained"] is False
    assert "shutdown_pause_suppressed=0" in report["diagnostics"]["rtsp_shutdown_events"][0]
    assert report["viewer"]["sha256"]
    assert report["visual_evidence"]["direct_qt_painted_frame_verified"] is False
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(report_dir.stat().st_mode) == 0o700
    assert not list(report_dir.glob(".pending-*"))


def test_report_reflects_correlated_qt_presentation_and_keeps_grid_scope_clear(tmp_path: Path):
    from services.camera_v11.mosaic_preview_ipc_v1 import MOSAIC_CAMERA_IDS

    evidence_dir = tmp_path / "qt-evidence"
    evidence_dir.mkdir(mode=0o700)
    evidence_dir.chmod(0o700)
    sequence_path = evidence_dir / "sequence.jsonl"
    grid_path = evidence_dir / "wall.png"
    fullscreen_path = evidence_dir / "fullscreen-CAM-04.png"
    png_stub = b"\x89PNG\r\n\x1a\n" + b"private screenshot fixture"
    grid_path.write_bytes(png_stub)
    fullscreen_path.write_bytes(png_stub)
    for path in (grid_path, fullscreen_path):
        path.chmod(0o600)

    cameras = {
        camera_id: {
            "sequence": 12, "frame_age_seconds": 0.1, "repainted_sequence": 12,
            "qt_video_pixel_evidence": {
                "status": "sampled", "sample_count": 100,
                "mean_luma_0_255": 80 if camera_id != "CAM-05" else 0,
            },
        }
        for camera_id in MOSAIC_CAMERA_IDS
    }
    fullscreen = {
        "event": "fullscreen_camera_result", "camera_id": "CAM-04", "source_id": 3,
        "status": "PASS", "capture_kind": "qt_widget", "screenshot": str(fullscreen_path),
        "resolution": [1920, 1080], "presented_frames": 2,
        "post_tiler_metadata_correlated": True,
        "source_selection_confirmed_by_pre_tiler_identity_and_pts": True,
        "identity_correlation": "gst_buffer_pts_exact",
        "motion_frames": [
            {"visual_fingerprint": "frame-a", "source_frame_sequence": 31},
            {"visual_fingerprint": "frame-b", "source_frame_sequence": 32},
        ],
    }
    sequence_path.write_text("\n".join((
        json.dumps({"event": "grid_captured", "capture_kind": "qt_widget",
                    "view": "main_3x2_grid", "screenshot": str(grid_path),
                    "cameras": cameras}),
        json.dumps({"event": "cam05_pixel_provenance_observation",
                    "status": "SAMPLED", "publication_sequence": 100,
                    "host_ipc_tile": {"unmasked_mean_luma": 32.0},
                    "qt_painted_widget": {"unmasked_mean_luma": 32.0}}),
        json.dumps(fullscreen),
    )) + "\n")
    sequence_path.chmod(0o600)

    diagnostics = ChildOutputDiagnostics()
    candidate = tmp_path / "deepstream-app"
    candidate.write_bytes(b"candidate")
    report_path = _write_rtsp_pause_run_report(
        report_dir=tmp_path / "reports", run_status="completed", diagnostics=diagnostics,
        redactor=CredentialRedactor(), viewer_binary=candidate,
        invocation_started=time.monotonic() - 1,
        docker_run_exit_code=0, container_exit_code=0, container_state={"ExitCode": 0},
        cleanup_checks={"cleanup_ok": True}, child_output_drained=True,
        failure_stage=None, failure=None, camera_wall_evidence_path=sequence_path,
    )
    visual = json.loads(report_path.read_text())["visual_evidence"]
    assert visual["qt_grid_widget_capture_verified"] is True
    assert visual["grid_cards_fresh_at_capture"] is True
    assert visual["grid_tile_pixel_measurements_complete"] is True
    assert visual["grid_tile_pixel_measurements"]["CAM-05"]["mean_luma_0_255"] == 0
    assert len(visual["cam05_pixel_provenance_observations"]) == 1
    assert visual["cam05_pixel_provenance_observations"][0]["publication_sequence"] == 100
    assert visual["cam05_pixel_provenance_observations_dropped"] == 0
    assert visual["direct_qt_painted_frame_verified"] is True
    assert visual["verified_fullscreen_camera_ids"] == ["CAM-04"]
    assert visual["all_six_grid_source_content_correlated"] is False


def test_failure_report_also_retains_shutdown_counter_events(tmp_path: Path, monkeypatch):
    from services.gpu.runtime import live_launcher as live

    monkeypatch.setattr(live, "ROOT", tmp_path)
    diagnostics = ChildOutputDiagnostics()
    diagnostics.ingest(_snapshot_line(4, pause_requests_observed=0,
                                      ordinary_pause_forwarded=0,
                                      shutdown_pause_suppressed=0,
                                      teardown_forwarded=0))

    class ExitedProcess:
        returncode = 137

    path = live._write_failure_report(
        stage="container_shutdown",
        exc=RuntimeError("native exit 137"),
        redactor=CredentialRedactor(),
        diagnostics=diagnostics,
        proc=ExitedProcess(),
        exit_code_at_detection=137,
        docker_run_exit_code=137,
        docker_run_client_killed=False,
        cleanup_stop_requested=True,
        container_state_before_cleanup={"ExitCode": 137, "OOMKilled": False},
        container_removed=True,
    )
    report = json.loads(path.read_text())
    assert report["rtsp_shutdown_events_observed"] == 1
    assert report["rtsp_shutdown_events"][0].find("CAM-05") >= 0
    assert report["exit_status"]["docker_run_exit_code_observed"] == 137


def test_report_redacts_rtsp_uri_and_does_not_capture_tracker_frames(tmp_path: Path):
    diagnostics = ChildOutputDiagnostics()
    redactor = CredentialRedactor()
    redactor.add_credentials(username="camuser", password="s3cret",
                             uri="rtsp://camuser:s3cret@nvr.invalid/live")
    diagnostics.ingest(redactor.sanitize_child_output(
        "SIX_RTSP_SHUTDOWN event=counter_snapshot "
        "uri=rtsp://camuser:s3cret@nvr.invalid/live source_id=0\n"))
    diagnostics.ingest(redactor.sanitize_child_output(
        "SIX_TRACKER_FRAME {\"object_id\":44,\"box\":[1,2,3,4]}\n"))

    path = _write_rtsp_pause_run_report(
        report_dir=tmp_path / "private",
        run_status="completed",
        diagnostics=diagnostics,
        redactor=redactor,
        viewer_binary=None,
        invocation_started=time.monotonic() - 1.0,
        docker_run_exit_code=0,
        container_exit_code=0,
        container_state={"ExitCode": 0, "OOMKilled": False},
        cleanup_checks={"cleanup_ok": True},
        child_output_drained=True,
        failure_stage=None,
        failure=None,
    )
    contents = path.read_text()
    assert "rtsp://" not in contents
    assert "s3cret" not in contents
    assert "camuser" not in contents
    assert "SIX_TRACKER_FRAME" not in contents
    assert "object_id" not in contents
    assert json.loads(contents)["diagnostics"]["rtsp_shutdown_events_observed"] == 1


def test_unsafe_report_directory_fails_closed(tmp_path: Path):
    report_dir = tmp_path / "not-private"
    report_dir.mkdir(mode=0o755)
    os.chmod(report_dir, 0o755)
    try:
        _write_rtsp_pause_run_report(
            report_dir=report_dir,
            run_status="completed",
            diagnostics=ChildOutputDiagnostics(),
            redactor=CredentialRedactor(),
            viewer_binary=None,
            invocation_started=time.monotonic(),
            docker_run_exit_code=0,
            container_exit_code=0,
            container_state=None,
            cleanup_checks={"cleanup_ok": True},
            child_output_drained=True,
            failure_stage=None,
            failure=None,
        )
    except PermissionError:
        pass
    else:
        raise AssertionError("report should refuse a group/world-accessible directory")
