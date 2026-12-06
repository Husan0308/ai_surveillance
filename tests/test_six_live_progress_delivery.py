"""Offline regressions for native progress freshness and the host output pump."""
from __future__ import annotations

import importlib.util
import fcntl
import io
import json
import os
from pathlib import Path
import queue
import threading
import time

import pytest

from services.gpu.runtime.live_health import CAMERA_IDS, SourceFpsMonitor


ROOT = Path(__file__).resolve().parents[1]
CANDIDATE_LAUNCHER = (
    ROOT / ".runtime/deepstream-fix6-upstream-20261031/host/"
    "services/gpu/runtime/live_launcher.py"
)


def _load_candidate():
    previous_root = os.environ.get("SIX_LIVE_PROJECT_ROOT")
    os.environ["SIX_LIVE_PROJECT_ROOT"] = str(ROOT)
    try:
        spec = importlib.util.spec_from_file_location(
            "fix7f_live_launcher_candidate", CANDIDATE_LAUNCHER)
        assert spec and spec.loader
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        if previous_root is None:
            os.environ.pop("SIX_LIVE_PROJECT_ROOT", None)
        else:
            os.environ["SIX_LIVE_PROJECT_ROOT"] = previous_root


live = _load_candidate()


def progress_line(source_id: int, event_ns: int, count: int, *,
                  generation: int = 0, tracker_count: int | None = None) -> str:
    tracker_count = count if tracker_count is None else tracker_count
    stages = []
    for stage_count in (count, count, count, tracker_count, count):
        stages.append({
            "count": stage_count,
            "objects": 0,
            "frame": stage_count,
            "first_ns": max(0, event_ns - 1_000_000_000),
            "last_ns": max(0, event_ns - 10_000_000),
            "pts": event_ns,
            "pts_regressions": 0,
            "max_gap_ns": 0,
            "width": 1920,
            "height": 1080,
        })
    return "SIX_PROGRESS " + __import__("json").dumps({
        "source_id": source_id,
        "camera_id": CAMERA_IDS[source_id],
        "monotonic_ns": event_ns,
        "source_generation": generation,
        "fatal_metadata": False,
        "stages": stages,
    }, separators=(",", ":")) + "\n"


def feed_round(monitor: SourceFpsMonitor, second: int, counts=None, *, now=None):
    counts = [second * 20] * 6 if counts is None else counts
    for source_id, count in enumerate(counts):
        assert monitor.ingest(
            progress_line(source_id, second * 1_000_000_000, count),
            now=float(second if now is None else now))


def diagnosed_guard(snapshot):
    """Return opt-in classification without changing SourceFpsMonitor policy."""
    diagnostics = live.ChildOutputDiagnostics(source_stall_diagnostics=True)
    diagnostics.record_source_guard_failure(snapshot)
    return diagnostics.snapshot()["source_stall_diagnostics"]["guard_failure"]


class ChildOutput:
    def __init__(self, text: str):
        self.stdout = io.StringIO(text)


class ManualClockMonitor(SourceFpsMonitor):
    def __init__(self):
        super().__init__(min_fps=5, max_age_sec=15, min_consecutive=2)
        self.clock = 3.0

    def ingest(self, line, *, now=None):
        return super().ingest(line, now=self.clock if now is None else now)

    def snapshot(self, *, now=None):
        return super().snapshot(now=self.clock if now is None else now)


def test_normal_delivery_pump_records_bounded_stage_trace(monkeypatch):
    monitor = SourceFpsMonitor()
    diagnostics = live.ChildOutputDiagnostics(
        source_stall_diagnostics=True, max_output_pump_records=24)
    monkeypatch.setattr(live, "print", lambda *args, **kwargs: None, raising=False)
    base_ns = time.monotonic_ns() - 4_000_000_000
    lines = [progress_line(source, base_ns + sec * 1_000_000_000, sec * 20)
             for sec in (1, 2, 3) for source in range(6)]

    live._pump_lines(ChildOutput("".join(lines)), live.CredentialRedactor(),
                     monitor, diagnostics)

    assert monitor.snapshot()["ready"]
    snap = diagnostics.snapshot()["source_stall_diagnostics"]
    trace = snap["output_pump"]
    assert trace["records_observed"] == 18
    assert trace["records_dropped"] == 0
    assert trace["current"]["stage"] == "child_output_eof"
    assert {row["source_id"] for row in trace["recent_records"]} == set(range(6))
    assert all("native_monotonic_ns" in row for row in trace["recent_records"]
               if row["line_kind"] == "SIX_PROGRESS")


def test_emitter_pause_is_reported_as_telemetry_stale_not_camera_stall():
    monitor = SourceFpsMonitor(max_age_sec=15)
    for second in (1, 2, 3):
        feed_round(monitor, second)
    snapshot = monitor.snapshot(now=18.887)
    assert not snapshot["ready"]
    assert not snapshot["fresh"]
    assert snapshot["age_seconds"] > 15
    guard = diagnosed_guard(snapshot)
    assert guard["failure_class"] == "TELEMETRY_STALE"
    assert guard["camera_stall_proven"] is False


def test_delayed_burst_is_visible_as_native_host_lag_in_diagnostics(monkeypatch):
    diagnostics = live.ChildOutputDiagnostics(source_stall_diagnostics=True)
    monkeypatch.setattr(live.time, "monotonic_ns", lambda: 20_000_000_000)
    line = progress_line(0, 8_000_000_000, 80).rstrip("\n")
    assert diagnostics._observe_source_diagnostic(line) is None
    sample = diagnostics.snapshot()["source_stall_diagnostics"]["progress_samples"][0]
    assert sample["native_age_at_host_read_ns"] == 12_000_000_000


def test_native_sample_older_than_fifteen_seconds_is_rejected_by_diagnostics(monkeypatch):
    diagnostics = live.ChildOutputDiagnostics(source_stall_diagnostics=True)
    monkeypatch.setattr(live.time, "monotonic_ns", lambda: 20_000_000_000)
    line = progress_line(0, 4_000_000_000, 80).rstrip("\n")
    assert diagnostics._observe_source_diagnostic(line) == "stale_native_sample"
    diagnostics._record_progress_rejection("stale_native_sample")
    snapshot = diagnostics.snapshot()["source_stall_diagnostics"]
    assert snapshot["progress_samples_observed"] == 0
    assert snapshot["progress_samples_rejected_by_reason"]["stale_native_sample"] == 1


def test_transport_backlog_does_not_change_guard_until_records_are_ingested():
    monitor = SourceFpsMonitor(max_age_sec=15)
    for second in (1, 2, 3):
        feed_round(monitor, second)
    stale = monitor.snapshot(now=18.887)
    assert not stale["fresh"]
    assert diagnosed_guard(stale)["failure_class"] == "TELEMETRY_STALE"
    assert not stale["ready"]
    # A later burst is actual input, so the existing receive-time guard can
    # recover from it. The candidate pump trace records its native timestamps
    # and host receipt timestamps so delayed delivery is visible separately.
    for second in range(4, 20):
        feed_round(monitor, second, now=20.0)
    assert monitor.snapshot(now=20.01)["ready"]


def test_twenty_second_blocked_stdout_does_not_block_reader_or_progress_parser(
        monkeypatch, tmp_path):
    monitor = SourceFpsMonitor(max_age_sec=15, require_native_timestamp_age=True)
    diagnostics = live.ChildOutputDiagnostics(source_stall_diagnostics=True)
    entered = threading.Event()
    release = threading.Event()

    class VirtualClock:
        def __init__(self):
            self.value = 100_000_000_000
            self.lock = threading.Lock()

        def now(self):
            with self.lock:
                return self.value

        def advance(self, amount):
            with self.lock:
                self.value += amount

    clock = VirtualClock()

    class SlowSink:
        def __init__(self):
            self.records = []
            self.lock = threading.Lock()

        def write(self, text):
            if not entered.is_set():
                entered.set()
                assert release.wait(30.0)
            with self.lock:
                self.records.append(text)
            return len(text)

        def flush(self):
            return None

    sink = SlowSink()
    forwarder = live.BoundedOutputForwarder(sink, clock_ns=clock.now)
    diagnostics.attach_output_forwarder(forwarder)
    forwarder.start()
    now_ns = time.monotonic_ns()
    base_ns = now_ns - 5_000_000_000
    lines = "".join(
        progress_line(source, base_ns + second * 1_000_000_000, second * 20)
        for second in (1, 2, 3) for source in range(6))
    thread = threading.Thread(
        target=live._pump_lines,
        args=(ChildOutput(lines), live.CredentialRedactor(), monitor, diagnostics,
              None, None, forwarder), daemon=True)
    thread.start()
    assert entered.wait(1.0)
    thread.join(1.0)
    assert not thread.is_alive(), "native-output reader blocked on the stdout sink"
    assert monitor.snapshot()["ready"]
    assert diagnostics.snapshot()["source_stall_diagnostics"][
        "progress_samples_observed"] == 18

    clock.advance(9_000_000_000)
    assert not forwarder.check_stall()
    clock.advance(11_000_000_000)
    assert forwarder.check_stall()
    blocked = forwarder.snapshot()
    assert blocked["current_writer_duration_ns"] == 20_000_000_000
    assert blocked["writer_stall_events"] == 1
    assert blocked["max_writer_stall_duration_ns"] == 20_000_000_000
    assert blocked["queued_records"] == 0
    assert blocked["dropped_records"] == 17
    assert blocked["dropped_mandatory_records"] == 17
    assert blocked["ambiguous_records"] == 1
    assert forwarder.failure_code == "DELIVERY_FAILURE:writer_stall"

    # The bounded private failure artifact remains writable while the stdout
    # writer is blocked; it contains metadata, never the raw output line.
    runtime = tmp_path / ".runtime"
    runtime.mkdir(mode=0o700)
    monkeypatch.setattr(live, "ROOT", tmp_path)
    report = live._write_failure_report(
        stage="telemetry_output_delivery",
        exc=RuntimeError("DELIVERY_FAILURE:writer_stall"),
        redactor=live.CredentialRedactor(), diagnostics=diagnostics,
        proc=None, exit_code_at_detection=None, docker_run_exit_code=None,
        docker_run_client_killed=False, cleanup_stop_requested=True,
        container_state_before_cleanup=None, container_removed=None,
        cleanup_checks={"cleanup_ok": False})
    saved = json.loads(report.read_text())
    assert (report.stat().st_mode & 0o777) == 0o600
    forwarding = saved["source_stall_diagnostics"]["output_forwarding"]
    assert forwarding["failure_code"] == "DELIVERY_FAILURE:writer_stall"
    assert forwarding["dropped_mandatory_records"] == 17
    assert forwarding["in_flight"]["stage"] == "write"
    assert "SIX_PROGRESS " not in json.dumps(forwarding)

    release.set()
    assert not forwarder.stop(timeout=2.0)
    result = forwarder.snapshot()
    assert result["enqueued_records"] == 18
    assert result["delivered_records"] == 1
    assert result["dropped_records"] == 17
    assert result["ambiguous_records"] == 0
    assert result["max_write_duration_ns"] == 20_000_000_000
    assert len(sink.records) == 1
    assert "SIX_PROGRESS " in sink.records[0]


def test_bounded_forwarder_overflow_is_explicit_delivery_failure():
    entered = threading.Event()
    release = threading.Event()

    class BlockedSink:
        def write(self, text):
            entered.set()
            assert release.wait(3.0)
            return len(text)

        def flush(self):
            return None

    forwarder = live.BoundedOutputForwarder(
        BlockedSink(), max_queue_bytes=32, max_queue_records=3, max_item_bytes=32)
    forwarder.start()
    assert forwarder.submit("one\n", mandatory=True)
    assert entered.wait(1.0)
    accepted = [forwarder.submit("progress\n", mandatory=True) for _ in range(8)]
    assert any(accepted)
    assert not all(accepted)
    snapshot = forwarder.snapshot()
    assert snapshot["failure_code"] == "DELIVERY_FAILURE:queue_capacity"
    assert snapshot["queued_bytes"] <= 32
    assert snapshot["queued_records"] <= 3
    assert snapshot["dropped_mandatory_records"] > 0
    assert snapshot["overflow_events"] > 0
    release.set()
    assert not forwarder.stop(timeout=2.0)


def test_shutdown_while_forwarding_is_blocked_is_bounded_and_not_success():
    entered = threading.Event()
    release = threading.Event()

    class BlockedSink:
        def write(self, text):
            entered.set()
            assert release.wait(3.0)
            return len(text)

        def flush(self):
            return None

    forwarder = live.BoundedOutputForwarder(BlockedSink())
    forwarder.start()
    assert forwarder.submit("SIX_PROGRESS bounded\n", mandatory=True)
    assert entered.wait(1.0)
    started = time.monotonic()
    assert not forwarder.stop(timeout=0.05)
    elapsed = time.monotonic() - started
    assert elapsed < 0.5
    snapshot = forwarder.snapshot()
    assert snapshot["failure_code"] == "DELIVERY_FAILURE:drain_timeout"
    assert snapshot["writer_thread_alive"] is True
    release.set()
    forwarder._writer.join(timeout=1.0)
    assert not forwarder._writer.is_alive()
    assert not forwarder.stop(timeout=0.05)


def test_full_stdout_pipe_blocks_only_writer_not_progress_reader():
    read_fd, write_fd = os.pipe()
    try:
        try:
            fcntl.fcntl(write_fd, fcntl.F_SETPIPE_SZ, 4096)
        except (AttributeError, OSError):
            pass
        os.set_blocking(write_fd, False)
        while True:
            try:
                os.write(write_fd, b"x" * 4096)
            except BlockingIOError:
                break
        os.set_blocking(write_fd, True)
        binary_sink = os.fdopen(write_fd, "wb", buffering=0)
        text_sink = io.TextIOWrapper(binary_sink, encoding="utf-8", write_through=True)
        write_entered = threading.Event()

        class PipeSink:
            def write(self, text):
                write_entered.set()
                return text_sink.write(text)

            def flush(self):
                return text_sink.flush()

        sink = PipeSink()
        forwarder = live.BoundedOutputForwarder(sink)
        forwarder.start()
        monitor = SourceFpsMonitor(max_age_sec=15, require_native_timestamp_age=True)
        diagnostics = live.ChildOutputDiagnostics(source_stall_diagnostics=True)
        diagnostics.attach_output_forwarder(forwarder)
        now_ns = time.monotonic_ns()
        lines = "".join(progress_line(source, now_ns - 3_000_000_000 + second * 1_000_000_000,
                                       second * 20)
                         for second in (1, 2, 3) for source in range(6))
        pump = threading.Thread(
            target=live._pump_lines,
            args=(ChildOutput(lines), live.CredentialRedactor(), monitor,
                  diagnostics, None, None, forwarder), daemon=True)
        pump.start()
        assert write_entered.wait(1.0)
        pump.join(1.0)
        assert not pump.is_alive(), "full stdout pipe stopped native-output parsing"
        assert monitor.snapshot()["ready"]
        assert diagnostics.snapshot()["source_stall_diagnostics"][
            "progress_samples_observed"] == 18
        assert forwarder.snapshot()["in_flight"] is not None

        drained = threading.Event()

        def drain_pipe():
            while os.read(read_fd, 8192):
                pass
            drained.set()

        reader = threading.Thread(target=drain_pipe, daemon=True)
        reader.start()
        assert forwarder.stop(timeout=2.0)
        text_sink.close()
        reader.join(2.0)
        assert drained.is_set()
        assert forwarder.snapshot()["delivered_records"] == 18
    finally:
        try:
            os.close(read_fd)
        except OSError:
            pass


def test_slow_flush_stage_is_distinguished_and_bounded():
    entered = threading.Event()
    release = threading.Event()
    class VirtualClock:
        value = 300_000_000_000
        lock = threading.Lock()

        def now(self):
            with self.lock:
                return self.value

        def advance(self, amount):
            with self.lock:
                self.value += amount

    clock = VirtualClock()

    class SlowFlush:
        def write(self, text):
            return len(text)

        def flush(self):
            entered.set()
            assert release.wait(3.0)

    sink = SlowFlush()
    forwarder = live.BoundedOutputForwarder(sink, clock_ns=clock.now)
    forwarder.start()
    assert forwarder.submit("safe status\n")
    assert entered.wait(1.0)
    current = forwarder.snapshot()["in_flight"]
    assert current["stage"] == "flush"
    clock.advance(5_000_000_000)
    release.set()
    assert forwarder.stop(timeout=2.0)
    snapshot = forwarder.snapshot()
    assert snapshot["delivered_records"] == 1
    assert snapshot["max_flush_duration_ns"] == 5_000_000_000


def test_diagnostic_gap_analysis_reports_endpoint_deltas_not_continuity(monkeypatch):
    diagnostics = live.ChildOutputDiagnostics(source_stall_diagnostics=True)
    times = iter((1_000_000_000, 20_000_000_000, 21_000_000_000))
    last = [0]

    def clock_ns():
        last[0] = next(times, last[0])
        return last[0]

    monkeypatch.setattr(live.time, "monotonic_ns", clock_ns)
    diagnostics.ingest(progress_line(0, 1_000_000_000, 20))
    diagnostics.ingest(progress_line(0, 20_000_000_000, 400))
    analysis = diagnostics.snapshot()["source_stall_diagnostics"][
        "host_delivery_gap_analysis"]
    gap = analysis["largest_receipt_gaps"][0]
    assert gap["host_receipt_gap_ns"] == 19_000_000_000
    assert gap["native_endpoint_delta_ns"] == 19_000_000_000
    assert gap["stage_counter_endpoint_deltas"]["decode"] == 380
    assert gap["continuous_progress_proven"] is False


def test_stale_native_samples_are_not_made_fresh_by_forwarding_burst():
    monitor = SourceFpsMonitor(max_age_sec=15, require_native_timestamp_age=True)
    stale_native_ns = time.monotonic_ns() - 20_000_000_000
    line = progress_line(0, stale_native_ns, 400)
    assert not monitor.ingest(line)
    snapshot = monitor.snapshot()
    assert not snapshot["ready"]
    assert not snapshot["fresh"]
    assert snapshot["samples"] == 0


def test_one_source_missing_isolated_from_five_fresh_sources():
    monitor = SourceFpsMonitor(max_age_sec=15)
    for second in (1, 2, 3):
        feed_round(monitor, second)
    for second in range(4, 19):
        for source in (0, 1, 3, 4, 5):
            assert monitor.ingest(
                progress_line(source, second * 1_000_000_000, second * 20),
                now=float(second))
    snapshot = monitor.snapshot(now=19.0)
    assert not snapshot["ready"]
    assert diagnosed_guard(snapshot)["failure_class"] == "TELEMETRY_STALE"
    assert snapshot["camera_progress"]["CAM-03"]["received_age_seconds"] == 16.0
    assert all(snapshot["camera_progress"][camera]["received_age_seconds"] == 1.0
               for camera in ("CAM-01", "CAM-02", "CAM-04", "CAM-05", "CAM-06"))


def test_all_camera_reporting_loss_does_not_prove_camera_stall():
    monitor = SourceFpsMonitor(max_age_sec=15)
    for second in (1, 2, 3):
        feed_round(monitor, second)
    snapshot = monitor.snapshot(now=18.887)
    assert not snapshot["ready"]
    assert diagnosed_guard(snapshot)["failure_class"] == "TELEMETRY_STALE"
    assert all(values["received_age_seconds"] > 15
               for values in snapshot["camera_progress"].values())


def test_fresh_heartbeat_with_frozen_counters_is_not_healthy():
    monitor = SourceFpsMonitor(max_age_sec=15)
    for second in (1, 2, 3):
        feed_round(monitor, second)
    counts = [60, 80, 80, 80, 80, 80]
    for source, count in enumerate(counts):
        assert monitor.ingest(progress_line(source, 4_000_000_000, count), now=4.0)
    snapshot = monitor.snapshot(now=4.01)
    assert snapshot["fresh"]
    assert not snapshot["ready"]
    assert diagnosed_guard(snapshot)["failure_class"] == "SOURCE_PROGRESS_NOT_ESTABLISHED"
    assert snapshot["camera_progress"]["CAM-01"]["decode_fps"] == 0


def test_fresh_heartbeat_with_all_counters_frozen_is_not_healthy():
    monitor = SourceFpsMonitor(max_age_sec=15)
    for second in (1, 2, 3):
        feed_round(monitor, second)
    for source in range(6):
        assert monitor.ingest(
            progress_line(source, 4_000_000_000, 60), now=4.0)
    snapshot = monitor.snapshot(now=4.01)
    assert snapshot["fresh"]
    assert not snapshot["ready"]
    assert all(row["decode_fps"] == 0 and row["tracker_fps"] == 0
               for row in snapshot["camera_progress"].values())
    assert diagnosed_guard(snapshot)["failure_class"] == \
        "SOURCE_PROGRESS_NOT_ESTABLISHED"


def test_duplicate_out_of_order_malformed_and_wrong_mapping_are_rejected():
    monitor = SourceFpsMonitor()
    for second in (1, 2, 3):
        feed_round(monitor, second)
    assert not monitor.ingest(progress_line(0, 2_000_000_000, 40), now=4)
    assert not monitor.ingest(progress_line(0, 3_000_000_000, 60), now=4)
    assert not monitor.ingest("SIX_PROGRESS {not-json", now=4)
    wrong = progress_line(0, 4_000_000_000, 80).replace("CAM-01", "CAM-06")
    assert not monitor.ingest(wrong, now=4)
    assert monitor.snapshot(now=4)["ready"]


def test_native_and_host_clock_origins_are_not_conflated():
    monitor = SourceFpsMonitor()
    # A stable host/native epoch offset is supported: FPS comes from native
    # deltas while freshness uses host receipt time.
    for second in (1, 2, 3):
        for source in range(6):
            assert monitor.ingest(
                progress_line(source, second * 1_000_000_000, second * 20),
                now=1_000.0 + second)
    snapshot = monitor.snapshot(now=1_003.1)
    assert snapshot["ready"]
    assert all(abs(fps - 20) < 0.01 for fps in snapshot["camera_fps"].values())


def test_wall_clock_discontinuity_does_not_change_monotonic_freshness(monkeypatch):
    monitor = SourceFpsMonitor(max_age_sec=15)
    for second in (1, 2, 3):
        feed_round(monitor, second)
    before = monitor.snapshot(now=3.1)
    assert before["ready"]
    # Health age is calculated from injected monotonic receipt timestamps;
    # wall-clock corrections are not part of this calculation.
    monkeypatch.setattr(time, "time", lambda: -9_000_000_000.0)
    after = monitor.snapshot(now=3.1)
    assert after["ready"]
    assert after["age_seconds"] == before["age_seconds"]


def test_output_pump_tracing_is_disabled_by_default(monkeypatch):
    diagnostics = live.ChildOutputDiagnostics()
    monitor = SourceFpsMonitor()
    monkeypatch.setattr(live, "print", lambda *args, **kwargs: None, raising=False)
    live._pump_lines(
        ChildOutput(progress_line(0, 1_000_000_000, 20)),
        live.CredentialRedactor(), monitor, diagnostics)
    snapshot = diagnostics.snapshot()
    assert snapshot["source_stall_diagnostics"]["enabled"] is False
    assert snapshot["source_stall_diagnostics"]["output_pump"]["current"] is None
    assert snapshot["source_stall_diagnostics"]["output_pump"][
        "records_observed"] == 0
    assert snapshot["child_output_lines_rejected"] == 0


def test_partial_line_is_rejected_and_shutdown_marker_remains_observable(monkeypatch):
    monitor = SourceFpsMonitor()
    diagnostics = live.ChildOutputDiagnostics(source_stall_diagnostics=True)
    monkeypatch.setattr(live, "print", lambda *args, **kwargs: None, raising=False)
    text = ("SIX_PROGRESS {broken-json\n"
            "SIX_SHUTDOWN event=pipeline_null_observed set_result=1 "
            "query_result=1 current_state=NULL pending_state=VOID_PENDING\n")
    live._pump_lines(ChildOutput(text), live.CredentialRedactor(), monitor, diagnostics)
    snap = diagnostics.snapshot()
    assert snap["child_output_lines_rejected"] == 0
    assert snap["source_stall_diagnostics"]["progress_samples_rejected_by_reason"][
        "malformed_json"] == 1
    assert diagnostics.null_completed.is_set()
    assert not monitor.snapshot()["ready"]
    assert snap["source_stall_diagnostics"]["output_pump"]["current"][
        "stage"] == "child_output_eof"


def test_oversized_native_line_is_discarded_without_hiding_following_record(monkeypatch):
    monitor = SourceFpsMonitor()
    diagnostics = live.ChildOutputDiagnostics(
        source_stall_diagnostics=True, max_input_line_chars=1024)
    monkeypatch.setattr(live, "print", lambda *args, **kwargs: None, raising=False)
    oversized = "SIX_PROGRESS " + ("x" * 4096) + "\n"
    valid = progress_line(0, time.monotonic_ns(), 20)
    live._pump_lines(ChildOutput(oversized + valid), live.CredentialRedactor(),
                     monitor, diagnostics)
    result = diagnostics.snapshot()
    assert result["child_output_lines_rejected_oversized"] == 1
    source = result["source_stall_diagnostics"]
    assert source["progress_samples_rejected_by_reason"]["oversized"] == 1
    assert source["progress_samples_observed"] == 1
    assert source["progress_samples"][0]["source_id"] == 0


def test_output_pipe_backpressure_snapshot_is_nonblocking_and_bounded():
    diagnostics = live.ChildOutputDiagnostics(
        source_stall_diagnostics=True, max_output_pump_records=2)
    for source in range(6):
        diagnostics.output_pump_line_started(progress_line(source, 10_000_000_000, 20))
        diagnostics.output_pump_stage("launcher_stdout_write")
        diagnostics.output_pump_line_completed()
    snapshot = diagnostics.snapshot()["source_stall_diagnostics"]["output_pump"]
    assert snapshot["records_observed"] == 6
    assert snapshot["records_dropped"] == 4
    assert len(snapshot["recent_records"]) == 2
    assert snapshot["current"]["stage"] == "child_output_read_wait"


def test_fragmented_child_line_is_not_parsed_until_read_completes(monkeypatch):
    diagnostics = live.ChildOutputDiagnostics(source_stall_diagnostics=True)
    monitor = SourceFpsMonitor()
    read_entered = threading.Event()
    release_read = threading.Event()
    calls = 0

    class FragmentedStream:
        def readline(self, _limit):
            nonlocal calls
            calls += 1
            if calls == 1:
                return progress_line(0, time.monotonic_ns(), 20)
            if calls == 2:
                read_entered.set()
                assert release_read.wait(2.0)
                return "SIX_PROGRESS {partial-json\n"
            return ""

    class Proc:
        stdout = FragmentedStream()

    monkeypatch.setattr(live, "print", lambda *args, **kwargs: None, raising=False)
    pump = threading.Thread(
        target=live._pump_lines,
        args=(Proc(), live.CredentialRedactor(), monitor, diagnostics),
        daemon=True,
    )
    pump.start()
    assert read_entered.wait(1.0)
    current = diagnostics.snapshot()["source_stall_diagnostics"]["output_pump"]["current"]
    assert current["stage"] == "child_output_read_wait"
    assert current["line_kind"] is None
    assert diagnostics.snapshot()["source_stall_diagnostics"][
        "progress_samples_observed"] == 1
    release_read.set()
    pump.join(2.0)
    assert not pump.is_alive()
    result = diagnostics.snapshot()
    assert result["source_stall_diagnostics"][
        "progress_samples_rejected_by_reason"]["malformed_json"] == 1
    recent = result["source_stall_diagnostics"]["output_pump"]["recent_records"]
    assert any((row.get("line_read_wait_ns") or 0) > 0 for row in recent)
