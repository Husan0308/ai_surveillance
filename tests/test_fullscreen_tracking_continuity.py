"""CPU-only temporal NvDCF identity checks over exact, Qt-painted frames."""

from copy import deepcopy

import pytest
from PySide6.QtGui import QColor, QPixmap
from PySide6.QtWidgets import QApplication, QDialog

from scripts.validate_production_wall import assess_temporal_tracking
from services.frontend.app.camera_wall import _FullscreenVideoLabel


def _person(track_id: int, x: int, *, camera_id="CAM-03", source_id=2,
            sequence=1, generation=0, tracked=True):
    return {
        "camera_id": camera_id,
        "source_id": source_id,
        "frame_num": sequence * 10,
        "source_frame_num": sequence * 10,
        "pts_ns": sequence * 100_000_000,
        "source_generation_valid": True,
        "source_generation": generation,
        "object_id": track_id,
        "native_track_id": track_id,
        "tracked": tracked,
        "class_id": 0,
        "bbox": [x, 100, x + 80, 300],
        "bbox_coordinate_width": 1920,
        "bbox_coordinate_height": 1080,
        "exact_frame_identity": True,
    }


def _frame(sequence: int, tracks=None, *, camera_id="CAM-03", source_id=2,
           generation=0, selection_generation=7):
    tracks = [_person(42, 100 + sequence * 5, camera_id=camera_id,
                      source_id=source_id, sequence=sequence,
                      generation=generation)] if tracks is None else tracks
    identity = {
        "camera_id": camera_id,
        "source_id": source_id,
        "frame_num": sequence * 10,
        "source_frame_num": sequence * 10,
        "pts_ns": sequence * 100_000_000,
        "source_frame_sequence": sequence,
        "selection_generation": selection_generation,
        "source_generation_valid": True,
        "source_generation": generation,
        "source_identity_stage": "post_tracker_pre_tiler",
        "identity_correlation": "gst_buffer_pts_exact",
    }
    for row in tracks:
        row.update({key: identity[key] for key in (
            "camera_id", "source_id", "frame_num", "source_frame_num", "pts_ns",
            "source_generation")})
        row["exact_frame_identity"] = True
    return {
        **identity,
        "ipc_sequence": sequence,
        "presented_sequence": sequence,
        "presented_monotonic_ns": sequence * 1_000_000,
        "qt_painted_visual_fingerprint": f"synthetic-{sequence}",
        "painted_frame_identity": {
            "camera_id": "CAM-03", "source_id": 2, "ipc_sequence": sequence,
            "frame_num": sequence * 10, "source_frame_num": sequence * 10,
            "pts_ns": sequence * 100_000_000,
            "source_frame_sequence": sequence, "selection_generation": 7,
            "source_generation_valid": True,
            "source_generation": generation,
            "source_identity_stage": "post_tracker_pre_tiler",
            "identity_correlation": "gst_buffer_pts_exact",
        },
        "paint_ack": True,
        "source_generation_valid": True,
        "source_generation_status": "AVAILABLE",
        "native_metadata_identity": dict(identity),
        "bbox_coordinate_width": 1920,
        "bbox_coordinate_height": 1080,
        "native_metadata_status": "EXACT",
        "metadata_truncated": False,
        "pre_post_person_ids_match": True,
        "person_tracks_pre_tiler": deepcopy(tracks),
        "person_tracks_post_tiler": deepcopy(tracks),
    }


def _assess(frames):
    return assess_temporal_tracking(
        frames, camera_id="CAM-03", source_id=2, expected_selection_generation=7
    )


def test_three_painted_frames_with_plausible_movement_pass():
    result = _assess([_frame(i) for i in (1, 2, 3)])
    assert result["status"] == "PASS"
    assert result["stable_track_id"] == 42
    assert result["stable_presented_sequences"] == [1, 2, 3]
    assert result["source_generation_available"] is True
    assert result["spatial_checks"]
    assert all(row["plausible"] for row in result["spatial_checks"])


def test_entering_or_exiting_person_is_inconclusive_not_failure():
    result = _assess([
        _frame(1, [_person(11, 50, sequence=1)]),
        _frame(2, [_person(22, 800, sequence=2)]),
        _frame(3, [_person(22, 805, sequence=3)]),
    ])
    assert result["status"] == "INCONCLUSIVE"
    assert result["status"] != "FAIL"


def test_occlusion_or_temporary_disappearance_is_not_a_failure():
    result = _assess([
        _frame(1),
        _frame(2, []),
        _frame(3),
    ])
    assert result["status"] == "INCONCLUSIVE"
    assert result["status"] != "FAIL"


def test_duplicate_track_id_in_one_frame_fails():
    duplicated = [
        _person(42, 100, sequence=1),
        _person(42, 400, sequence=1),
    ]
    result = _assess([_frame(1, duplicated)])
    assert result["status"] == "FAIL"
    assert "duplicate_person_track_id_in_frame" in result["reason_codes"]


def test_same_spatial_person_with_changed_id_fails():
    result = _assess([
        _frame(1, [_person(42, 100, sequence=1)]),
        _frame(2, [_person(91, 102, sequence=2)]),
        _frame(3, [_person(91, 104, sequence=3)]),
    ])
    assert result["status"] == "FAIL"
    assert "track_id_changed_for_same_spatial_object" in result["reason_codes"]


def test_stale_person_metadata_pts_fails():
    stale = _frame(2)
    stale["person_tracks_post_tiler"][0]["pts_ns"] += 1
    stale["person_tracks_pre_tiler"][0]["pts_ns"] += 1
    result = _assess([stale])
    assert result["status"] == "FAIL"
    assert "stale_or_cross_frame_person_metadata" in result["reason_codes"]


def test_mismatch_between_painted_and_metadata_identity_fails():
    frame = _frame(1)
    frame["painted_frame_identity"]["pts_ns"] += 1
    result = _assess([frame])
    assert result["status"] == "FAIL"
    assert "painted_video_and_native_metadata_identity_mismatch" in result["reason_codes"]


def test_source_switch_inside_one_camera_sequence_fails():
    switched = _frame(2, camera_id="CAM-04", source_id=3)
    result = _assess([_frame(1), switched])
    assert result["status"] == "FAIL"
    assert "cross_source_or_camera_contamination" in result["reason_codes"]


def test_generation_changes_reset_continuity_and_do_not_join_old_frames():
    frames = [
        _frame(1, [_person(42, 100, sequence=1)], generation=0),
        _frame(2, [_person(42, 105, sequence=2)], generation=0),
        _frame(3, [_person(90, 120, sequence=3, generation=1)], generation=1),
        _frame(4, [_person(90, 125, sequence=4, generation=1)], generation=1),
        _frame(5, [_person(90, 130, sequence=5, generation=1)], generation=1),
    ]
    result = _assess(frames)
    # The 0->1 transition resets the lineage. Generation 1 has a stable
    # triplet, but generation 0 has only two observed Person frames, so the
    # complete multi-generation sample remains inconclusive.
    assert result["status"] == "INCONCLUSIVE"
    assert result["generation_transitions"] == 1
    assert result["stable_track_id"] == 90
    assert result["stable_presented_sequences"] == [3, 4, 5]
    assert "generation_segment_lacks_three_frame_track_continuity" in result["reason_codes"]


def test_zero_to_one_to_two_requires_three_painted_person_frames_per_generation():
    frames = []
    sequence = 1
    for generation, track_id in ((0, 42), (1, 90), (2, 170)):
        for offset in range(3):
            frames.append(_frame(
                sequence,
                [_person(track_id, 100 + offset * 5, sequence=sequence,
                         generation=generation)],
                generation=generation,
            ))
            sequence += 1
    result = _assess(frames)
    assert result["status"] == "PASS"
    assert result["generation_transitions"] == 2
    assert [row["source_generation"] for row in result["validated_generation_segments"]] == [0, 1, 2]
    assert result["stable_track_id"] == 170
    assert result["stable_presented_sequences"] == [7, 8, 9]


def test_generation_segment_with_insufficient_frames_prevents_overall_pass():
    frames = [
        _frame(1, generation=0), _frame(2, generation=0),
        _frame(3, generation=1), _frame(4, generation=1), _frame(5, generation=1),
    ]
    result = _assess(frames)
    assert result["status"] == "INCONCLUSIVE"
    assert "generation_segment_lacks_three_frame_track_continuity" in result["reason_codes"]


def test_two_frames_before_reconnect_and_one_after_cannot_pass():
    frames = [
        _frame(1, generation=0),
        _frame(2, generation=0),
        _frame(3, generation=1),
    ]
    result = _assess(frames)
    assert result["status"] == "INCONCLUSIVE"
    assert result["stable_presented_sequences"] == []


def test_reused_track_id_across_generation_boundary_is_not_one_continuity_segment():
    result = _assess([
        _frame(1, generation=0), _frame(2, generation=0),
        _frame(3, generation=1), _frame(4, generation=1),
    ])
    assert result["status"] == "INCONCLUSIVE"
    assert result["generation_transitions"] == 1
    assert result["stable_presented_sequences"] == []
    assert "generation_segment_lacks_three_frame_track_continuity" in result["reason_codes"]


def test_missing_per_frame_source_generation_blocks_full_pass():
    frames = [_frame(i) for i in (1, 2, 3)]
    for frame in frames:
        frame["source_generation"] = None
        frame["source_generation_valid"] = False
        frame["source_generation_status"] = "NOT_AVAILABLE"
        frame["native_metadata_identity"]["source_generation_valid"] = False
        frame["native_metadata_identity"]["source_generation"] = None
        frame["painted_frame_identity"]["source_generation_valid"] = False
        frame["painted_frame_identity"]["source_generation"] = None
        for rows in (frame["person_tracks_pre_tiler"], frame["person_tracks_post_tiler"]):
            for row in rows:
                row["source_generation_valid"] = False
                row["source_generation"] = None
    result = _assess(frames)
    assert result["status"] == "INCONCLUSIVE"
    assert "source_generation_unavailable_in_exact_frame_metadata" in result["reason_codes"]


def test_generation_value_without_explicit_validity_fails_closed():
    frame = _frame(1)
    frame.pop("source_generation_valid")
    result = _assess([frame])
    assert result["status"] == "FAIL"
    assert "invalid_source_generation" in result["reason_codes"]


def test_pts_reset_without_source_generation_is_inconclusive_not_a_tracking_failure():
    frames = [_frame(1), _frame(2), _frame(3)]
    for frame in frames:
        frame["source_generation"] = None
        frame["source_generation_valid"] = False
        frame["source_generation_status"] = "NOT_AVAILABLE"
        frame["native_metadata_identity"]["source_generation_valid"] = False
        frame["native_metadata_identity"]["source_generation"] = None
        frame["painted_frame_identity"]["source_generation_valid"] = False
        frame["painted_frame_identity"]["source_generation"] = None
        for rows in (frame["person_tracks_pre_tiler"], frame["person_tracks_post_tiler"]):
            for row in rows:
                row["source_generation_valid"] = False
                row["source_generation"] = None
    frames[2]["pts_ns"] = 50
    frames[2]["native_metadata_identity"]["pts_ns"] = 50
    frames[2]["painted_frame_identity"]["pts_ns"] = 50
    for rows in (frames[2]["person_tracks_pre_tiler"], frames[2]["person_tracks_post_tiler"]):
        rows[0]["pts_ns"] = 50
    result = _assess(frames)
    assert result["status"] == "INCONCLUSIVE"
    assert "pts_regression_without_exact_source_generation" in result["reason_codes"]


def test_reconnect_generation_regression_fails():
    result = _assess([
        _frame(1, generation=1),
        _frame(2, generation=0),
    ])
    assert result["status"] == "FAIL"
    assert "source_generation_regressed" in result["reason_codes"]


def test_stale_selection_generation_fails():
    stale = _frame(2, selection_generation=8)
    result = _assess([_frame(1), stale])
    assert result["status"] == "FAIL"
    assert "stale_or_changed_selection_generation" in result["reason_codes"]


def test_out_of_order_or_reused_source_frame_fails():
    first = _frame(2)
    second = _frame(1)
    first["presented_sequence"] = 1
    second["presented_sequence"] = 2
    second["presented_monotonic_ns"] = first["presented_monotonic_ns"] + 1
    result = _assess([first, second])
    assert result["status"] == "FAIL"
    assert "out_of_order_or_reused_source_frame" in result["reason_codes"]


def test_out_of_order_qt_paint_ack_fails():
    frames = [_frame(i) for i in (1, 2)]
    frames[1]["presented_monotonic_ns"] = frames[0]["presented_monotonic_ns"]
    result = _assess(frames)
    assert result["status"] == "FAIL"
    assert "qt_paint_ack_time_not_strictly_increasing" in result["reason_codes"]


def test_no_person_is_not_observed_and_untracked_person_is_inconclusive():
    no_person = _assess([_frame(i, []) for i in (1, 2, 3)])
    assert no_person["status"] == "NOT_OBSERVED"

    detections = [_person(0, 100, sequence=i, tracked=False) for i in (1, 2, 3)]
    untracked = _assess([_frame(i, [detections[i - 1]]) for i in (1, 2, 3)])
    assert untracked["status"] == "INCONCLUSIVE"
    assert "person_track_ids_not_observed" in untracked["reason_codes"]


def test_large_box_jump_is_inconclusive_not_silently_passed():
    result = _assess([
        _frame(1, [_person(42, 100, sequence=1)]),
        _frame(2, [_person(42, 1400, sequence=2)]),
        _frame(3, [_person(42, 1410, sequence=3)]),
    ])
    assert result["status"] == "INCONCLUSIVE"
    assert "retained_track_motion_not_spatially_plausible" in result["reason_codes"]
    assert any(not row["plausible"] for row in result["spatial_checks"])


def test_actual_qt_paint_ack_keeps_the_exact_frame_bundle(app, wait_for_qt_paint_ack):
    dialog = QDialog()
    label = _FullscreenVideoLabel(dialog)
    label.resize(320, 180)
    pixmap = QPixmap(320, 180)
    pixmap.fill(QColor("navy"))
    tracking = _frame(1)
    identity = {
        "camera_id": "CAM-03", "source_id": 2, "sequence": 1,
        "source_frame_sequence": 1, "selection_generation": 7,
        "source_generation_valid": True, "source_generation": 0,
        "frame_num": 10, "source_frame_num": 10,
        "pts_ns": 100_000_000, "source_identity_stage": "post_tracker_pre_tiler",
        "identity_correlation": "gst_buffer_pts_exact", "width": 1920,
        "height": 1080, "tracking_frame": tracking,
    }
    # Submit while hidden to prove the queued frame owns a deep snapshot.
    label.set_video_frame(pixmap, identity)
    tracking["person_tracks_post_tiler"][0]["bbox"][0] = 999
    dialog.show()
    assert wait_for_qt_paint_ack(label, lambda: bool(label.presented_history))
    record = label.presented_history[-1]
    assert record["paint_ack"] is True
    assert record["presented_sequence"] == 1
    assert record["sequence"] == 1
    assert record["tracking_frame"]["paint_ack"] is True
    assert record["tracking_frame"]["presented_sequence"] == 1
    assert record["tracking_frame"]["painted_frame_identity"]["ipc_sequence"] == 1
    assert record["tracking_frame"]["person_tracks_post_tiler"][0]["bbox"][0] == 105
    dialog.close()


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])
