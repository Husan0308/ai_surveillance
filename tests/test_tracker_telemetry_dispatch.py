from __future__ import annotations

import threading
import json

from services.gpu.runtime.live_health import SourceFpsMonitor
from services.gpu.runtime.telemetry_receiver import LatestTrackerFrameDispatcher


def _frame(source_id: int, frame_num: int) -> str:
    return (f'SIX_TRACKER_FRAME {{"source_id":{source_id},'
            f'"frame_num":{frame_num}}}')


def test_dispatcher_coalesces_to_one_latest_frame_per_camera():
    entered = threading.Event()
    release = threading.Event()

    class Receiver:
        def __init__(self):
            self.rows = []

        def ingest(self, line):
            self.rows.append(line)
            if len(self.rows) == 1:
                entered.set()
                assert release.wait(2)
            return True

    receiver = Receiver()
    dispatcher = LatestTrackerFrameDispatcher(receiver)
    dispatcher.start()
    assert dispatcher.submit(_frame(0, 1))
    assert entered.wait(1)
    for frame_num in range(2, 102):
        assert dispatcher.submit(_frame(0, frame_num))
    assert dispatcher.submit(_frame(3, 77))
    release.set()
    assert dispatcher.stop(timeout=2)

    assert len(receiver.rows) == 3
    assert any('"frame_num":101' in row for row in receiver.rows)
    assert any('"source_id":3' in row for row in receiver.rows)
    assert dispatcher.submitted == 102
    assert dispatcher.processed == 3
    assert dispatcher.coalesced == 99


def test_native_progress_is_consumed_while_tracker_frame_json_is_busy(capsys):
    from io import StringIO

    from services.gpu.runtime import live_launcher
    from services.shared.credential_redaction import CredentialRedactor

    worker_entered = threading.Event()
    release_worker = threading.Event()
    heartbeats_consumed = threading.Event()

    class Receiver:
        def ingest(self, line):
            if line.startswith("SIX_TRACKER_FRAME"):
                worker_entered.set()
                assert release_worker.wait(2)
            return True

    class ObservedMonitor(SourceFpsMonitor):
        def ingest(self, line, *, now=None):
            result = super().ingest(line, now=now)
            if line.startswith("SIX_PROGRESS ") and self.snapshot()["samples"] >= 18:
                heartbeats_consumed.set()
            return result

    rows = [_frame(0, 1)]
    for second, count in ((1, 20), (2, 40), (3, 60)):
        for source_id in range(6):
            camera_id = f"CAM-{source_id + 1:02d}"
            stages = [
                {"count": count, "last_ns": second * 1_000_000_000 - 10_000_000}
                for _ in range(4)
            ]
            rows.append("SIX_PROGRESS " + json.dumps({
                "source_id": source_id,
                "camera_id": camera_id,
                "monotonic_ns": second * 1_000_000_000,
                "fatal_metadata": False,
                "stages": stages,
            }))

    class ChildOutput:
        stdout = StringIO("\n".join(rows) + "\n")

    monitor = ObservedMonitor()
    pump = threading.Thread(
        target=live_launcher._pump_lines,
        args=(ChildOutput(), CredentialRedactor(), monitor,
              live_launcher.ChildOutputDiagnostics(), Receiver()),
    )
    pump.start()
    try:
        assert worker_entered.wait(1)
        assert heartbeats_consumed.wait(1)
        assert monitor.snapshot()["ready"]
    finally:
        release_worker.set()
        pump.join(timeout=2)
    assert not pump.is_alive()
    capsys.readouterr()


def test_interleaved_tracker_record_is_recovered_and_verbose_suppression_is_hidden(capsys):
    from io import StringIO

    from services.gpu.runtime import live_launcher
    from services.shared.credential_redaction import CredentialRedactor

    class Receiver:
        def __init__(self):
            self.rows = []

        def ingest(self, line):
            if line.startswith("SIX_TRACKER_FRAME "):
                self.rows.append(line.rstrip("\r\n"))
                return True
            return False

    rows = Receiver()
    child = type("ChildOutput", (), {
        "stdout": StringIO(
            '**PERF: SIX_TRACKER_FRAME {"source_id":2,"frame_num":91}\n'
            "ROOM_FALSE_PERSON_SUPPRESSED camera=CAM-03 frame=91 reason=empty-sofa\n"
        )
    })()
    diagnostics = live_launcher.ChildOutputDiagnostics()
    live_launcher._pump_lines(
        child, CredentialRedactor(), SourceFpsMonitor(), diagnostics, rows)

    assert rows.rows == ['SIX_TRACKER_FRAME {"source_id":2,"frame_num":91}']
    output = capsys.readouterr().out
    assert "SIX_TRACKER_FRAME" not in output
    assert "ROOM_FALSE_PERSON_SUPPRESSED" not in output
    assert any("ROOM_FALSE_PERSON_SUPPRESSED" in line
               for line in diagnostics.snapshot()["recent_child_output"])
