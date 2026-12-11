"""Recovery-state tests using isolated synthetic RTSP progress records."""
import json

import pytest

from src.runtime.live_health import (
    CAMERA_IDS,
    SourceFpsMonitor,
    SourceRecoveryStateMachine,
    configured_recovery_grace_seconds,
)


def _feed(mon, second, counts, last_frame_seconds):
    event_ns = int(second * 1_000_000_000)
    for source_id, count in enumerate(counts):
        camera_id = CAMERA_IDS[source_id]
        frame_ns = int(last_frame_seconds[source_id] * 1_000_000_000)
        stages = [{"count": count, "last_ns": frame_ns, "objects": 0} for _ in range(5)]
        record = {"source_id": source_id, "camera_id": camera_id,
                  "source_generation": 0, "monotonic_ns": event_ns,
                  "fatal_metadata": False, "sink_rendered": 0, "stages": stages}
        assert mon.ingest("SIX_PROGRESS " + json.dumps(record), now=second)


def _online(mon, recovery):
    counts = [0] * 6
    for second in (1, 2, 3, 4):
        counts = [value + 20 for value in counts]
        _feed(mon, second, counts, [second - .01] * 6)
        state = recovery.update(mon.snapshot(now=second), now=second)
    assert all(row["state"] == "ONLINE" for row in state["states"].values())
    return counts


@pytest.mark.parametrize("interruption_seconds", [5, 10, 20, 30])
def test_temporary_rtsp_outage_recovers_without_pipeline_restart(interruption_seconds):
    mon = SourceFpsMonitor(min_fps=5, max_age_sec=15, min_consecutive=2)
    recovery = SourceRecoveryStateMachine(grace_seconds=60)
    counts = _online(mon, recovery)

    start = 5
    _feed(mon, start, counts, [3.99] * 6)
    state = recovery.update(mon.snapshot(now=start), now=start)
    assert all(row["state"] == "DEGRADED" for row in state["states"].values())
    assert not state["restart_required"]

    for second in range(start + 1, start + interruption_seconds + 1):
        _feed(mon, second, counts, [3.99] * 6)
        state = recovery.update(mon.snapshot(now=second), now=second)
        assert not state["restart_required"]

    resumed_at = start + interruption_seconds + 1
    counts = [value + 20 for value in counts]
    _feed(mon, resumed_at, counts, [resumed_at - .01] * 6)
    state = recovery.update(mon.snapshot(now=resumed_at), now=resumed_at)
    assert not state["restart_required"]
    counts = [value + 20 for value in counts]
    _feed(mon, resumed_at + 1, counts, [resumed_at + .99] * 6)
    state = recovery.update(mon.snapshot(now=resumed_at + 1), now=resumed_at + 1)
    assert {row["state"] for row in state["states"].values()} == {"RECOVERED"}
    counts = [value + 20 for value in counts]
    _feed(mon, resumed_at + 2, counts, [resumed_at + 1.99] * 6)
    state = recovery.update(mon.snapshot(now=resumed_at + 2), now=resumed_at + 2)
    assert {row["state"] for row in state["states"].values()} == {"ONLINE"}


def test_single_camera_temporary_outage_keeps_five_online_without_restart():
    mon = SourceFpsMonitor(min_fps=5, max_age_sec=15, min_consecutive=2)
    recovery = SourceRecoveryStateMachine(grace_seconds=60)
    counts = _online(mon, recovery)
    for second in range(5, 35):
        counts = [value + (0 if index == 2 else 20)
                  for index, value in enumerate(counts)]
        last = [3.99 if index == 2 else second - .01 for index in range(6)]
        _feed(mon, second, counts, last)
        state = recovery.update(mon.snapshot(now=second), now=second)
    assert not state["all_sources_unhealthy"]
    assert not state["restart_required"]
    assert state["states"]["CAM-03"]["state"] == "RECONNECTING"
    assert all(state["states"][camera]["state"] == "ONLINE"
               for camera in CAMERA_IDS if camera != "CAM-03")


def test_single_camera_native_recovery_exhaustion_escalates_after_grace():
    mon = SourceFpsMonitor(min_fps=5, max_age_sec=15, min_consecutive=2)
    recovery = SourceRecoveryStateMachine(grace_seconds=60)
    counts = _online(mon, recovery)
    for second in range(5, 65):
        counts = [value + (0 if index == 2 else 20)
                  for index, value in enumerate(counts)]
        last = [3.99 if index == 2 else second - .01 for index in range(6)]
        _feed(mon, second, counts, last)
        state = recovery.update(mon.snapshot(now=second), now=second)
        if second < 65:
            assert not state["restart_required"]
            assert all(state["states"][camera]["state"] == "ONLINE"
                       for camera in CAMERA_IDS if camera != "CAM-03")
    counts = [value + (0 if index == 2 else 20)
              for index, value in enumerate(counts)]
    _feed(mon, 65, counts, [3.99 if index == 2 else 64.99 for index in range(6)])
    state = recovery.update(mon.snapshot(now=65), now=65)
    assert not state["all_sources_unhealthy"]
    assert state["restart_required"]
    assert state["restart_reason"] == "source_recovery_grace_exceeded"
    assert state["recovery_expired_sources"] == ["CAM-03"]


def test_all_six_unhealthy_restart_only_after_configured_grace():
    mon = SourceFpsMonitor(min_fps=5, max_age_sec=15, min_consecutive=2)
    recovery = SourceRecoveryStateMachine(grace_seconds=60)
    counts = _online(mon, recovery)
    for second in range(5, 65):
        _feed(mon, second, counts, [3.99] * 6)
        state = recovery.update(mon.snapshot(now=second), now=second)
        assert not state["restart_required"] if second < 65 else True
    # At t=5 the all-source failure begins; 60 seconds elapse at t=65.
    _feed(mon, 65, counts, [3.99] * 6)
    state = recovery.update(mon.snapshot(now=65), now=65)
    assert state["all_sources_unhealthy"]
    assert state["all_source_outage_seconds"] == 60
    assert state["restart_required"]


def test_native_reconnecting_event_changes_health_state_without_faking_progress():
    mon = SourceFpsMonitor()
    recovery = SourceRecoveryStateMachine()
    counts = _online(mon, recovery)
    event = {"source_id": 0, "camera_id": "CAM-01", "state": "reconnecting",
             "source_generation": 0, "monotonic_ns": 4_500_000_000}
    assert not mon.ingest("SIX_SOURCE_STATE " + json.dumps(event), now=4.5)
    state = recovery.update(mon.snapshot(now=4.5), now=4.5)
    assert state["states"]["CAM-01"]["state"] == "RECONNECTING"
    assert state["states"]["CAM-02"]["state"] == "ONLINE"


def test_recovery_grace_is_bounded_and_environment_configurable(monkeypatch):
    assert configured_recovery_grace_seconds("45") == 45
    assert configured_recovery_grace_seconds("60") == 60
    monkeypatch.setenv("SIX_LIVE_RECOVERY_GRACE_SECONDS", "52.5")
    assert configured_recovery_grace_seconds() == 52.5
    for invalid in ("44", "61", "nan", "inf", "bad"):
        with pytest.raises(ValueError):
            configured_recovery_grace_seconds(invalid)


def test_initial_startup_is_bounded_and_does_not_restart_before_grace():
    recovery = SourceRecoveryStateMachine(grace_seconds=60)
    assert not recovery.update({}, now=10)["restart_required"]
    state = recovery.update({}, now=69.9)
    assert not state["restart_required"]
    state = recovery.update({}, now=70)
    assert state["restart_required"]
    assert state["restart_reason"] == "startup_not_ready"
    assert state["all_source_outage_seconds"] == 60


def test_recovery_health_rejects_future_timestamps_and_preserves_five_fps_floor():
    with pytest.raises(ValueError):
        SourceRecoveryStateMachine(min_fps=4.99)
    recovery = SourceRecoveryStateMachine(grace_seconds=60)
    snapshot = {"camera_progress": {camera: {
        "decode_fps": 20, "tracker_fps": 20, "received_age_seconds": -0.1,
        "stage_age_seconds": 0, "consecutive_good": 2,
    } for camera in CAMERA_IDS}}
    state = recovery.update(snapshot, now=1)
    assert not any(row["healthy"] for row in state["states"].values())
    assert all(row["state"] == "DEGRADED" for row in state["states"].values())
