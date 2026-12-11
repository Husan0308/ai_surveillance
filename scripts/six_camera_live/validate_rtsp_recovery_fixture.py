#!/usr/bin/env python3
"""Exercise six-source health recovery with loopback-only H.264 RTSP fixtures.

This does not use camera credentials, NVR endpoints, containers, DeepStream or
production assets. Each source is a separate RTSP server and decoded GStreamer
client. The test drops RTP output while keeping the RTSP service alive, then
checks the production health/recovery state machine against real decoded-frame
progress. Pipeline restart after a sustained all-source outage is exercised by
recreating all six fixture clients only after the 60-second recovery gate fires.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time
import threading

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.runtime.live_health import (  # noqa: E402
    CAMERA_IDS,
    SourceFpsMonitor,
    SourceRecoveryStateMachine,
    configured_recovery_grace_seconds,
)


FIXTURE = ROOT / "scripts/local_rtsp_silent_media_fixture.py"
SAMPLE_PERIOD_SECONDS = 0.5
RECOVERY_WAIT_SECONDS = 15.0


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as stream:
        stream.bind(("127.0.0.1", 0))
        return int(stream.getsockname()[1])


class FixtureServer:
    def __init__(self, source_id: int, directory: Path) -> None:
        self.source_id = source_id
        self.port = _free_port()
        self.log_path = directory / f"fixture-{source_id + 1:02d}.log"
        self.log = self.log_path.open("w", encoding="utf-8")
        self.process = subprocess.Popen(
            [sys.executable, str(FIXTURE), "--port", str(self.port),
             "--width", "640", "--height", "360", "--fps", "20"],
            cwd=ROOT, stdin=subprocess.DEVNULL, stdout=self.log,
            stderr=subprocess.STDOUT, start_new_session=True,
        )

    @property
    def uri(self) -> str:
        return f"rtsp://127.0.0.1:{self.port}/synthetic"

    def wait_ready(self, timeout: float = 10.0) -> None:
        deadline = time.monotonic() + timeout
        marker = "LOCAL_RTSP_SILENT_MEDIA_READY"
        while time.monotonic() < deadline:
            self.log.flush()
            try:
                if marker in self.log_path.read_text(encoding="utf-8", errors="replace"):
                    return
            except OSError:
                pass
            if self.process.poll() is not None:
                raise RuntimeError(f"local RTSP fixture {self.source_id} exited early")
            time.sleep(0.05)
        raise TimeoutError(f"local RTSP fixture {self.source_id} failed to start")

    def toggle_silence(self, *, paused: bool, timeout: float = 3.0) -> int:
        expected = "SILENT_MEDIA_PAUSED" if paused else "SILENT_MEDIA_RESUMED"
        before = self.log_path.stat().st_size
        os.kill(self.process.pid, signal.SIGUSR1)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.log.flush()
            text = self.log_path.read_text(encoding="utf-8", errors="replace")
            suffix = text[before:]
            if expected in suffix:
                for line in reversed(suffix.splitlines()):
                    if line.startswith(expected):
                        record = dict(part.split("=", 1) for part in line.split()[1:]
                                      if "=" in part)
                        return int(record.get("monotonic_ns", "0"))
            if self.process.poll() is not None:
                raise RuntimeError(f"local RTSP fixture {self.source_id} exited during toggle")
            time.sleep(0.02)
        raise TimeoutError(f"local RTSP fixture {self.source_id} did not toggle media")

    def stop(self) -> None:
        if self.process.poll() is None:
            self.process.send_signal(signal.SIGTERM)
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                # This is an owned loopback fixture process, never a production
                # camera or application owner.
                self.process.kill()
                self.process.wait(timeout=2)
        self.log.close()


class DecodedRtspClient:
    def __init__(self, source_id: int, uri: str) -> None:
        try:
            import gi
            gi.require_version("Gst", "1.0")
            gi.require_version("GstRtsp", "1.0")
            from gi.repository import Gst, GstRtsp
        except (ImportError, ValueError) as exc:
            raise RuntimeError("project Python lacks GStreamer RTSP bindings") from exc
        self.Gst = Gst
        self.source_id = source_id
        self.lock = threading.Lock()
        self.frame_count = 0
        self.last_frame_ns = 0
        self.errors: list[str] = []
        pipeline = Gst.Pipeline.new(f"fixture-client-{source_id}")
        self.pipeline = pipeline
        self.source = Gst.ElementFactory.make("rtspsrc", f"rtsp-source-{source_id}")
        depay = Gst.ElementFactory.make("rtph264depay", f"depay-{source_id}")
        parser = Gst.ElementFactory.make("h264parse", f"parse-{source_id}")
        decoder = Gst.ElementFactory.make("avdec_h264", f"decode-{source_id}")
        sink = Gst.ElementFactory.make("fakesink", f"sink-{source_id}")
        if any(element is None for element in (self.source, depay, parser, decoder, sink)):
            raise RuntimeError("required GStreamer RTSP/H.264 fixture plugin is unavailable")
        self.source.set_property("location", uri)
        self.source.set_property("latency", 100)
        self.source.set_property("protocols", GstRtsp.RTSPLowerTrans.TCP)
        sink.set_property("sync", False)
        sink.set_property("async", False)
        sink.set_property("signal-handoffs", True)
        sink.connect("handoff", self._on_handoff)
        self.source.connect("pad-added", self._on_source_pad, depay)
        for element in (self.source, depay, parser, decoder, sink):
            pipeline.add(element)
        for left, right in zip((depay, parser, decoder), (parser, decoder, sink)):
            if not left.link(right):
                raise RuntimeError("failed to link local RTSP decode client")
        self.bus = pipeline.get_bus()
        result = pipeline.set_state(Gst.State.PLAYING)
        if result == Gst.StateChangeReturn.FAILURE:
            raise RuntimeError(f"fixture client {source_id} failed to enter PLAYING")

    def _on_source_pad(self, _source, pad, depay) -> None:
        caps = pad.get_current_caps() or pad.query_caps(None)
        if caps is None or caps.get_size() < 1:
            return
        structure = caps.get_structure(0)
        if (structure.get_name() != "application/x-rtp"
                or structure.get_string("encoding-name") != "H264"):
            return
        target = depay.get_static_pad("sink")
        if not target.is_linked():
            pad.link(target)

    def _on_handoff(self, _sink, _buffer, _pad) -> None:
        now_ns = time.monotonic_ns()
        with self.lock:
            self.frame_count += 1
            self.last_frame_ns = now_ns

    def _on_error(self, _bus, message) -> None:
        error, _debug = message.parse_error()
        with self.lock:
            self.errors.append(str(error)[:240])

    def _on_eos(self, _bus, _message) -> None:
        with self.lock:
            self.errors.append("unexpected EOS")

    def snapshot(self) -> tuple[int, int, list[str]]:
        while True:
            message = self.bus.timed_pop_filtered(
                0, self.Gst.MessageType.ERROR | self.Gst.MessageType.EOS)
            if message is None:
                break
            if message.type == self.Gst.MessageType.ERROR:
                error, _debug = message.parse_error()
                with self.lock:
                    self.errors.append(str(error)[:240])
            elif message.type == self.Gst.MessageType.EOS:
                with self.lock:
                    self.errors.append("unexpected EOS")
        with self.lock:
            return self.frame_count, self.last_frame_ns, list(self.errors)

    def close(self) -> None:
        self.pipeline.set_state(self.Gst.State.NULL)
        self.pipeline.get_state(2 * self.Gst.SECOND)


def _make_monitor_record(source_id: int, generation: int,
                         event_ns: int, count: int, last_ns: int) -> str:
    stages = [{"count": count, "last_ns": last_ns, "objects": 0}
              for _ in range(5)]
    return "SIX_PROGRESS " + json.dumps({
        "source_id": source_id,
        "camera_id": CAMERA_IDS[source_id],
        "source_generation": generation,
        "monotonic_ns": event_ns,
        "fatal_metadata": False,
        "stages": stages,
    }, separators=(",", ":"))


class FixtureRecoveryRun:
    def __init__(self, clients: list[DecodedRtspClient], *, grace_seconds: float) -> None:
        self.clients = clients
        self.monitor = SourceFpsMonitor(min_fps=5.0, max_age_sec=15.0,
                                        min_consecutive=2)
        self.recovery = SourceRecoveryStateMachine(
            min_fps=5.0, grace_seconds=grace_seconds,
            required_good_samples=2, stale_after_seconds=15.0,
        )
        self.generation = [0] * 6
        self.last_counts = [0] * 6
        self.last_observed_ns = [0] * 6
        self.last_recovery = None

    def tick(self) -> dict:
        now_ns = time.monotonic_ns()
        now = now_ns / 1e9
        for source_id, client in enumerate(self.clients):
            count, last_ns, errors = client.snapshot()
            if errors:
                raise RuntimeError(f"RTSP fixture decode error {CAMERA_IDS[source_id]}: {errors[-1]}")
            self.monitor.ingest(
                _make_monitor_record(source_id, self.generation[source_id],
                                     now_ns, count, last_ns), now=now,
            )
        self.last_recovery = self.recovery.update(self.monitor.snapshot(now=now), now=now)
        self.last_counts = [client.snapshot()[0] for client in self.clients]
        self.last_observed_ns = [client.snapshot()[1] for client in self.clients]
        return self.last_recovery

    def sample_for(self, seconds: float) -> dict:
        deadline = time.monotonic() + seconds
        latest = self.last_recovery or {}
        while time.monotonic() < deadline:
            latest = self.tick()
            time.sleep(min(SAMPLE_PERIOD_SECONDS,
                           max(0.0, deadline - time.monotonic())))
        return latest

    def wait_online(self, timeout: float = RECOVERY_WAIT_SECONDS) -> dict:
        deadline = time.monotonic() + timeout
        latest = {}
        while time.monotonic() < deadline:
            latest = self.tick()
            if (self.monitor.snapshot()["ready"]
                    and all(row["state"] == "ONLINE"
                            for row in latest["states"].values())):
                return latest
            time.sleep(SAMPLE_PERIOD_SECONDS)
        raise TimeoutError("local RTSP fixture streams did not return to ONLINE")


def _wait_for_frames(run: FixtureRecoveryRun, minimum: int = 40) -> None:
    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline:
        run.tick()
        if all(client.snapshot()[0] >= minimum for client in run.clients):
            return
        time.sleep(0.1)
    raise TimeoutError("six local RTSP fixtures did not deliver initial decoded frames")


def _run_single_source_outage(run: FixtureRecoveryRun, fixtures: list[FixtureServer],
                              source_id: int, duration: int) -> dict:
    before = [client.snapshot()[0] for client in run.clients]
    started_ns = fixtures[source_id].toggle_silence(paused=True)
    outage_start = started_ns or time.monotonic_ns()
    deadline = time.monotonic() + duration
    states_seen = set()
    max_frame_counts = list(before)
    while time.monotonic() < deadline:
        state = run.tick()
        states_seen.add(state["states"][CAMERA_IDS[source_id]]["state"])
        max_frame_counts = [client.snapshot()[0] for client in run.clients]
        time.sleep(min(SAMPLE_PERIOD_SECONDS, max(0.0, deadline - time.monotonic())))
    paused_counts = [client.snapshot()[0] for client in run.clients]
    resumed_ns = fixtures[source_id].toggle_silence(paused=False)
    recovery = run.wait_online()
    after = [client.snapshot()[0] for client in run.clients]
    unaffected_progress = {
        CAMERA_IDS[index]: paused_counts[index] - before[index]
        for index in range(6) if index != source_id
    }
    return {
        "camera_id": CAMERA_IDS[source_id],
        "requested_outage_seconds": duration,
        "observed_outage_seconds": round((resumed_ns - outage_start) / 1e9, 3),
        "state_during_outage": sorted(states_seen),
        "all_other_sources_progressed_frames": unaffected_progress,
        "affected_source_frames_during_outage": paused_counts[source_id] - before[source_id],
        "affected_source_frames_after_recovery": after[source_id] - paused_counts[source_id],
        "recovery_state": recovery["states"][CAMERA_IDS[source_id]]["state"],
        "whole_pipeline_restart_required": recovery["restart_required"],
        "client_pipelines_recreated": False,
    }


def run(out: Path) -> dict:
    try:
        import gi
        gi.require_version("Gst", "1.0")
        from gi.repository import Gst
        Gst.init(None)
    except (ImportError, ValueError) as exc:
        raise RuntimeError("project Python lacks GStreamer Python bindings") from exc

    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    fixture_log_dir = out / "fixtures"
    fixture_log_dir.mkdir(mode=0o700)
    fixtures: list[FixtureServer] = []
    clients: list[DecodedRtspClient] = []
    result = {
        "schema_version": 1,
        "scope": "loopback_h264_rtsp_media_stall_and_recovery",
        "network_scope": "127.0.0.1 only; no NVR or camera configuration",
        "decoder": "GStreamer avdec_h264 software fixture decoder",
        "fixture_dimensions": [640, 360],
        "fixture_fps": 20,
        "grace_seconds": configured_recovery_grace_seconds(),
        "scenarios": [],
        "errors": [],
    }
    try:
        for source_id in range(6):
            fixture = FixtureServer(source_id, fixture_log_dir)
            fixtures.append(fixture)
            fixture.wait_ready()
        for i, fixture in enumerate(fixtures):
            clients.append(DecodedRtspClient(i, fixture.uri))
        run = FixtureRecoveryRun(clients, grace_seconds=result["grace_seconds"])
        _wait_for_frames(run)
        initial = run.wait_online()
        result["initial"] = {
            "decoded_frames": {CAMERA_IDS[i]: clients[i].snapshot()[0]
                                for i in range(6)},
            "state": initial,
        }

        for duration in (5, 10, 20, 30):
            scenario = _run_single_source_outage(
                run, fixtures, source_id=duration // 5 - 1, duration=duration,
            )
            if scenario["whole_pipeline_restart_required"]:
                raise RuntimeError(f"single-camera outage triggered global restart: {scenario}")
            if any(value <= 0 for value in scenario["all_other_sources_progressed_frames"].values()):
                raise RuntimeError(f"an unaffected RTSP fixture stopped progressing: {scenario}")
            if scenario["affected_source_frames_after_recovery"] <= 0:
                raise RuntimeError(f"affected RTSP fixture did not resume: {scenario}")
            result["scenarios"].append(scenario)

        before = [client.snapshot()[0] for client in clients]
        pause_ns = [fixture.toggle_silence(paused=True) for fixture in fixtures]
        outage_start_ns = max(pause_ns)
        outage_deadline = time.monotonic() + 30
        all_unhealthy_seen = False
        while time.monotonic() < outage_deadline:
            state = run.tick()
            all_unhealthy_seen = all_unhealthy_seen or state["all_sources_unhealthy"]
            time.sleep(SAMPLE_PERIOD_SECONDS)
        mid = run.tick()
        if mid["restart_required"]:
            raise RuntimeError("30-second six-source interruption exceeded the 60-second grace")
        resume_ns = [fixture.toggle_silence(paused=False) for fixture in fixtures]
        recovery = run.wait_online()
        after = [client.snapshot()[0] for client in clients]
        simultaneous = {
            "requested_outage_seconds": 30,
            "observed_outage_seconds": round((min(resume_ns) - outage_start_ns) / 1e9, 3),
            "all_sources_unhealthy_seen": all_unhealthy_seen,
            "restart_required_before_grace": mid["restart_required"],
            "decoded_frames_after_resume": {
                CAMERA_IDS[i]: after[i] - before[i] for i in range(6)},
            "recovery_state": {camera: row["state"]
                               for camera, row in recovery["states"].items()},
            "client_pipelines_recreated": False,
        }
        if not all(value > 0 for value in simultaneous["decoded_frames_after_resume"].values()):
            raise RuntimeError(f"simultaneous outage did not recover all local streams: {simultaneous}")
        result["scenarios"].append({"type": "simultaneous_six_source", **simultaneous})

        # A true prolonged outage exercises the 60-second decision boundary.
        # Once the controller asks for a restart, stop all old clients before
        # reopening six RTSP sessions. The monitor is then rebuilt like a new
        # app process; no source sessions overlap.
        before_long = [client.snapshot()[0] for client in clients]
        pause_ns = [fixture.toggle_silence(paused=True) for fixture in fixtures]
        long_start_ns = max(pause_ns)
        long_deadline = time.monotonic() + result["grace_seconds"] + 2
        restart_decision = False
        while time.monotonic() < long_deadline:
            state = run.tick()
            restart_decision = restart_decision or state["restart_required"]
            if restart_decision:
                break
            time.sleep(SAMPLE_PERIOD_SECONDS)
        if not restart_decision:
            raise TimeoutError("prolonged all-source outage did not reach restart decision")
        decision_ns = time.monotonic_ns()
        # Re-enable the fixture media while each RTSP media pipeline still has
        # a client attached. GstRTSPServer may destroy an unshared media
        # pipeline as soon as its last client disconnects; toggling after all
        # clients are closed is nondeterministic and can leave the fixture
        # unable to resume. Old clients are still fully closed before new
        # clients are created, so the restart overlap assertion remains valid.
        resume_ns = [fixture.toggle_silence(paused=False) for fixture in fixtures]
        for client in clients:
            client.close()
        clients = []
        for i, fixture in enumerate(fixtures):
            clients.append(DecodedRtspClient(i, fixture.uri))
        restarted_run = FixtureRecoveryRun(
            clients, grace_seconds=result["grace_seconds"])
        _wait_for_frames(restarted_run)
        recovery = restarted_run.wait_online()
        after_long = [client.snapshot()[0] for client in clients]
        result["scenarios"].append({
            "type": "prolonged_six_source_and_controlled_restart",
            "outage_seconds_before_restart": round((decision_ns - long_start_ns) / 1e9, 3),
            "restart_required": restart_decision,
            "restart_decision_after_grace_seconds": result["grace_seconds"],
            "all_old_clients_stopped_before_new_clients": True,
            "new_rtsp_sessions": 6,
            "decoded_frames_after_restart": {
                CAMERA_IDS[i]: after_long[i] for i in range(6)},
            "recovered_states": {camera: row["state"]
                                 for camera, row in recovery["states"].items()},
        })
        result["final"] = {
            "decoded_frame_counts": {CAMERA_IDS[i]: clients[i].snapshot()[0]
                                      for i in range(6)},
            "errors": {CAMERA_IDS[i]: clients[i].snapshot()[2]
                       for i in range(6)},
            "all_six_online": all(row["state"] == "ONLINE"
                                   for row in recovery["states"].values()),
            "rtsp_sessions": 6,
        }
    finally:
        for client in clients:
            client.close()
        for fixture in fixtures:
            fixture.stop()
    out.joinpath("result.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True,
                        help="new, private evidence directory (must not exist)")
    args = parser.parse_args(argv)
    try:
        result = run(args.out)
    except Exception as exc:
        print(f"LOCAL_RTSP_RECOVERY_FIXTURE FAIL: {type(exc).__name__}: {exc}",
              file=sys.stderr, flush=True)
        return 1
    print(json.dumps(result, sort_keys=True))
    print("LOCAL_RTSP_RECOVERY_FIXTURE PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
