"""Validate native DeepStream telemetry records before the host IPC publisher.

This is a line receiver for the launcher's already-drained child stdout. It
accepts only bounded JSON records and copies primitive values into the staging
adapter; no native metadata pointer or video buffer crosses the process edge.
"""
from __future__ import annotations

import json
import re
import threading
import time
from typing import Any

from services.camera_v11.monitoring_telemetry_ipc_v1 import DEFAULT_CAMERA_IDS
from services.gpu.runtime.telemetry_staging import StagedTelemetry


MAX_NATIVE_RECORD_BYTES = 256 * 1024
STAGE_NAMES = ("decode", "mux", "pgie", "tracker", "preview")
_TRACKER_SOURCE = re.compile(
    r'^SIX_TRACKER_FRAME\s+\{\s*"source_id"\s*:\s*([0-5])(?:\s*[,}])'
)


class NativeTelemetryReceiver:
    def __init__(self, publisher: StagedTelemetry) -> None:
        self.publisher = publisher
        self.invalid_records = 0
        self.accepted_records = 0

    @staticmethod
    def _mapping(source_id: Any, camera_id: Any) -> int:
        if (type(source_id) is not int or not 0 <= source_id < 6
                or camera_id != DEFAULT_CAMERA_IDS[source_id]):
            raise ValueError("source camera mapping mismatch")
        return source_id

    @staticmethod
    def _integer(value: Any, *, minimum: int = 0) -> bool:
        return type(value) is int and value >= minimum

    def ingest(self, line: str, *, received_ns: int | None = None) -> bool:
        if not isinstance(line, str) or len(line.encode("utf-8", errors="replace")) > MAX_NATIVE_RECORD_BYTES + 64:
            self.invalid_records += 1
            return False
        prefix, separator, raw = line.rstrip("\r\n").partition(" ")
        if not separator or prefix not in {
                "SIX_PIPELINE", "SIX_COMPONENT", "SIX_SOURCE_STATE",
                "SIX_PROGRESS", "SIX_TRACKER_FRAME"}:
            return False
        try:
            if len(raw.encode("utf-8")) > MAX_NATIVE_RECORD_BYTES:
                raise ValueError("native record too large")
            payload = json.loads(raw)
            if not isinstance(payload, dict):
                raise ValueError("native record must be an object")
            stamp = received_ns if received_ns is not None else time.monotonic_ns()
            accepted = self._dispatch(prefix, payload, stamp)
            if accepted:
                self.accepted_records += 1
            return accepted
        except (ValueError, TypeError, KeyError, OverflowError, json.JSONDecodeError):
            self.invalid_records += 1
            return False

    def _dispatch(self, kind: str, payload: dict, received_ns: int) -> bool:
        stamp = payload.get("monotonic_ns")
        if not self._integer(stamp, minimum=1):
            return False
        if kind == "SIX_PIPELINE":
            state = payload.get("status")
            if state not in {"starting", "playing", "error", "stopped"}:
                return False
            return self.publisher.observe_pipeline(state, timestamp_ns=stamp)
        if kind == "SIX_COMPONENT":
            component = payload.get("component")
            enabled = payload.get("enabled")
            if type(enabled) is not bool:
                return False
            if component == "detector":
                return self.publisher.observe_detector(enabled, timestamp_ns=stamp)
            if component == "tracker":
                return self.publisher.observe_tracker(enabled, timestamp_ns=stamp)
            return False
        if kind == "SIX_SOURCE_STATE":
            source_id = self._mapping(payload.get("source_id"), payload.get("camera_id"))
            state = payload.get("state")
            generation = payload.get("source_generation")
            if not self._integer(generation):
                return False
            return self.publisher.observe_source_lifecycle(
                source_id, state, timestamp_ns=stamp, source_epoch=generation)
        if kind == "SIX_PROGRESS":
            source_id = self._mapping(payload.get("source_id"), payload.get("camera_id"))
            if payload.get("fatal_metadata") is not False:
                return False
            generation = payload.get("source_generation")
            stages = payload.get("stages")
            if not self._integer(generation) or not isinstance(stages, list) or len(stages) != 5:
                return False
            parsed = []
            for row in stages:
                if not isinstance(row, dict):
                    return False
                count, last_ns, objects = row.get("count"), row.get("last_ns"), row.get("objects")
                if (not self._integer(count) or not self._integer(last_ns)
                        or not self._integer(objects)):
                    return False
                parsed.append((count, last_ns, objects))
            return self.publisher.observe_progress(
                source_id,
                stages=[(name, count, last_ns) for name, (count, last_ns, _objects)
                        in zip(STAGE_NAMES, parsed)],
                pgie_objects=parsed[2][2], source_epoch=generation)
        if kind == "SIX_TRACKER_FRAME":
            source_id = self._mapping(payload.get("source_id"), payload.get("camera_id"))
            frame_num = payload.get("frame_num")
            pts_ns = payload.get("pts_ns")
            pts_valid = payload.get("pts_valid")
            generation = payload.get("source_generation")
            timestamp = payload.get("monotonic_ns")
            source_size = (payload.get("source_frame_width"), payload.get("source_frame_height"))
            pipeline_size = (payload.get("pipeline_width"), payload.get("pipeline_height"))
            if (not self._integer(frame_num) or not self._integer(generation)
                    or not self._integer(timestamp, minimum=1)
                    or any(not self._integer(dimension, minimum=1)
                           for dimension in (*source_size, *pipeline_size))):
                return False
            if pts_valid is not True or not self._integer(pts_ns):
                self.publisher.clear_tracker_frame(source_id, source_epoch=generation)
                return True
            if payload.get("complete") is not True:
                self.publisher.clear_tracker_frame(source_id, source_epoch=generation)
                return True
            objects = payload.get("objects")
            proposals = payload.get("detector_proposals")
            if not isinstance(objects, list) or not isinstance(proposals, list):
                return False
            return self.publisher.observe_tracker_frame(
                source_id, frame_num=frame_num, pts_ns=pts_ns, timestamp_ns=timestamp,
                source_size=source_size, pipeline_size=pipeline_size,
                objects=objects, detector_proposals=proposals, source_epoch=generation)
        return False


class LatestTrackerFrameDispatcher:
    """Parse current UI tracker snapshots off the native stdout reader.

    The shared-memory tracker contract is latest-only. Keep at most one pending
    frame per camera so a slow JSON/IPC consumer cannot hold up source-health
    heartbeats or grow an unbounded queue. This does not touch the video or
    analytics path; DeepStream continues to process every frame.
    """

    def __init__(self, receiver: NativeTelemetryReceiver) -> None:
        self.receiver = receiver
        self._condition = threading.Condition()
        self._pending: dict[int, str] = {}
        self._stopping = False
        self._thread: threading.Thread | None = None
        self._next_source = 0
        self.submitted = 0
        self.processed = 0
        self.coalesced = 0
        self.failure_code: str | None = None

    def start(self) -> None:
        with self._condition:
            if self._thread is not None:
                return
            self._thread = threading.Thread(
                target=self._run, name="latest-tracker-telemetry",
                args=(), daemon=False)
            self._thread.start()

    def submit(self, line: str) -> bool:
        match = _TRACKER_SOURCE.match(line)
        if match is None:
            # Preserve receiver validation/error accounting for malformed rows.
            return self.receiver.ingest(line)
        source_id = int(match.group(1))
        with self._condition:
            if self._stopping:
                return False
            self.submitted += 1
            if source_id in self._pending:
                self.coalesced += 1
            self._pending[source_id] = line
            self._condition.notify()
        return True

    def _run(self) -> None:
        while True:
            with self._condition:
                while not self._pending and not self._stopping:
                    self._condition.wait()
                if not self._pending and self._stopping:
                    return
                source_id = next(
                    (self._next_source + offset) % len(DEFAULT_CAMERA_IDS)
                    for offset in range(len(DEFAULT_CAMERA_IDS))
                    if (self._next_source + offset) % len(DEFAULT_CAMERA_IDS) in self._pending
                )
                line = self._pending.pop(source_id)
                self._next_source = (source_id + 1) % len(DEFAULT_CAMERA_IDS)
            try:
                self.receiver.ingest(line)
                self.processed += 1
            except Exception as exc:  # Preserve output draining; surface failure safely.
                self.failure_code = f"TRACKER_TELEMETRY_WORKER_FAILED:{type(exc).__name__}"
                with self._condition:
                    self._pending.clear()
                    self._stopping = True
                    self._condition.notify_all()
                return

    def stop(self, *, timeout: float = 5.0) -> bool:
        with self._condition:
            self._stopping = True
            self._condition.notify_all()
            thread = self._thread
        if thread is None:
            return True
        thread.join(timeout=max(0.0, timeout))
        return not thread.is_alive() and self.failure_code is None


class TelemetryPublisherLoop:
    """Publish latest adapter state off the child-output and GStreamer threads."""
    def __init__(self, publisher: StagedTelemetry, *, period_sec: float = 0.25) -> None:
        if not 0.05 <= period_sec <= 1.0:
            raise ValueError("publisher period must be between 50ms and 1s")
        self.publisher = publisher
        self.period_sec = period_sec
        self.stop_event = __import__("threading").Event()
        self.thread = None
        self.failure_code: str | None = None

    def start(self) -> None:
        import threading
        if self.thread is not None:
            return
        self.publisher.publish_once()
        self.thread = threading.Thread(target=self._run, args=(),
                                       name="deepstream-ml-telemetry", daemon=False)
        self.thread.start()

    def _run(self) -> None:
        while not self.stop_event.wait(self.period_sec):
            try:
                self.publisher.publish_once()
            except (OSError, RuntimeError, ValueError, TypeError):
                self.failure_code = "IPC_PUBLISH_FAILED"
                return

    def stop(self) -> bool:
        self.stop_event.set()
        if self.thread is not None and self.thread.is_alive():
            self.thread.join(timeout=2.0)
        if self.thread is not None and self.thread.is_alive():
            return False
        published = False
        try:
            self.publisher.observe_pipeline("stopped", timestamp_ns=time.monotonic_ns())
            published = self.publisher.publish_once()
        except (OSError, RuntimeError, ValueError, TypeError):
            self.failure_code = "IPC_CLEANUP_FAILED"
        try:
            closed = self.publisher.close()
        except (OSError, RuntimeError, ValueError, TypeError):
            self.failure_code = "IPC_CLEANUP_FAILED"
            return False
        if not published:
            self.failure_code = self.failure_code or "FINAL_STATUS_PUBLISH_FAILED"
        return closed and published
