"""Bounded native and Qt child output diagnostics."""
from __future__ import annotations

from collections import deque
import json
import math
import re
import threading
import time

from services.camera_v11.mosaic_preview_ipc_v1 import MOSAIC_CAMERA_IDS


class ChildOutputDiagnostics:
    """Bounded, credential-redacted output retained for a failed live launch."""

    _EVENT_MARKERS = (
        "warning", "error", "critical", "fatal", "eos", "signal",
        "reconnect", "timeout", "not-negotiated", "failed", "unknown key",
        "pipeline ready", "pipeline running", "pipeline stopped", "mosaic_", "fullscreen_",
        "six_rtsp_shutdown",
    )
    _ERROR_MARKERS = (
        "not-negotiated", "internal data stream error",
    )
    _SEVERITY = re.compile(r"\b(?:ERROR|CRITICAL|FATAL)\b")
    _GST_SOURCE_SEVERITY = re.compile(
        r"\b(?P<severity>ERROR|WARNING|CRITICAL|FATAL) from "
        r"(?P<element>[A-Za-z0-9_.-]+)\s*:"
    )
    _CANONICAL_SOURCE_ELEMENT = re.compile(r"\bsrc_elem_?(?P<source_id>[0-5])\b")
    _SOURCE_ID_FIELD = re.compile(r"\bsource_id\s*[:=]\s*(?P<source_id>[0-5])\b")

    def __init__(self, *, max_tail: int = 64, max_events: int = 48,
                 max_errors: int = 16, max_rtsp_events: int = 64,
                 max_pixel_provenance_events: int = 12,
                 max_pixel_provenance_line_chars: int = 32768,
                 max_line_chars: int = 1200,
                 source_stall_diagnostics: bool = False,
                 max_source_progress_samples: int = 720,
                 max_source_events: int = 128) -> None:
        self.null_started = threading.Event()
        self.null_completed = threading.Event()
        self._lock = threading.Lock()
        self._tail = deque(maxlen=max_tail)
        self._events = deque(maxlen=max_events)
        self._errors = deque(maxlen=max_errors)
        self._progress = deque(maxlen=max_events)
        self._rtsp_shutdown = deque(maxlen=max_rtsp_events)
        self._rtsp_shutdown_total = 0
        self._pixel_provenance = deque()
        self._pixel_provenance_capacity = max(0, int(max_pixel_provenance_events))
        self._pixel_provenance_line_limit = max(0, int(max_pixel_provenance_line_chars))
        self._pixel_provenance_total = 0
        self._pixel_provenance_dropped = 0
        self._pixel_provenance_summary: str | None = None
        self._mosaic_label_metadata: str | None = None
        self._max_line_chars = max_line_chars
        self._pending_error: dict | None = None
        self._pending_context = 0
        self._source_stall_diagnostics_enabled = bool(source_stall_diagnostics)
        self._source_progress_capacity = max(0, int(max_source_progress_samples))
        self._source_event_capacity = max(0, int(max_source_events))
        self._source_progress_samples = deque()
        self._source_events = deque()
        self._source_progress_total = 0
        self._source_progress_dropped = 0
        self._source_events_total = 0
        self._source_events_dropped = 0
        self._source_guard_failure: dict | None = None

    @staticmethod
    def _valid_source_id(value: object) -> bool:
        return isinstance(value, int) and not isinstance(value, bool) and 0 <= value < 6

    def _append_source_event(self, event: dict) -> None:
        if self._source_event_capacity == 0:
            self._source_events_dropped += 1
            return
        if len(self._source_events) >= self._source_event_capacity:
            self._source_events.popleft()
            self._source_events_dropped += 1
        self._source_events.append(event)

    def _observe_source_diagnostic(self, line: str) -> None:
        """Retain bounded numeric progress/event classes, never log text or URIs."""
        host_ns = time.monotonic_ns()
        if line.startswith("SIX_PROGRESS "):
            try:
                sample = json.loads(line.partition(" ")[2])
            except (TypeError, json.JSONDecodeError):
                return
            if not isinstance(sample, dict):
                return
            source_id = sample.get("source_id")
            expected_camera = (f"CAM-{source_id + 1:02d}"
                               if self._valid_source_id(source_id) else None)
            stages = sample.get("stages")
            if (expected_camera is None or sample.get("camera_id") != expected_camera
                    or not isinstance(stages, list) or len(stages) < 4
                    or not all(isinstance(stages[index], dict) for index in (0, 3))):
                return
            decode, tracker = stages[0], stages[3]
            fields = (
                sample.get("monotonic_ns"), sample.get("source_generation"),
                decode.get("count"), decode.get("last_ns"), decode.get("pts"),
                tracker.get("count"), tracker.get("last_ns"), tracker.get("pts"),
            )
            if not all(isinstance(value, int) and not isinstance(value, bool) and value >= 0
                       for value in fields):
                return
            row = {
                "host_receipt_monotonic_ns": host_ns,
                "native_monotonic_ns": fields[0],
                "source_id": source_id,
                "camera_id": expected_camera,
                "source_generation": fields[1],
                "decode_count": fields[2],
                "decode_last_ns": fields[3],
                "decode_pts": fields[4],
                "tracker_count": fields[5],
                "tracker_last_ns": fields[6],
                "tracker_pts": fields[7],
            }
            with self._lock:
                self._source_progress_total += 1
                if self._source_progress_capacity == 0:
                    self._source_progress_dropped += 1
                else:
                    if len(self._source_progress_samples) >= self._source_progress_capacity:
                        self._source_progress_samples.popleft()
                        self._source_progress_dropped += 1
                    self._source_progress_samples.append(row)
            return

        event = None
        source_id = None
        source_generation = None
        native_ns = None
        severity = None
        condition = None
        if line.startswith("SIX_SOURCE_STATE ") or line.startswith("SIX_SOURCE_EVENT "):
            prefix, _, payload = line.partition(" ")
            try:
                record = json.loads(payload)
            except (TypeError, json.JSONDecodeError):
                return
            if not isinstance(record, dict) or not self._valid_source_id(record.get("source_id")):
                return
            source_id = record["source_id"]
            generation = record.get("source_generation")
            if isinstance(generation, int) and not isinstance(generation, bool) and generation >= 0:
                source_generation = generation
            native_ns = record.get("monotonic_ns")
            if (not isinstance(native_ns, int) or isinstance(native_ns, bool)
                    or native_ns < 0):
                native_ns = None
            if prefix == "SIX_SOURCE_STATE":
                state = record.get("state")
                if state not in {"online", "reconnecting", "offline"}:
                    return
                event = f"source_{state}"
            else:
                kind = record.get("event")
                if kind not in {"warning", "error", "eos", "timeout",
                                "reconnecting", "reconnect_attempt_exceeded"}:
                    return
                event = f"source_{kind}"
                severity_value = record.get("severity")
                if severity_value in {"warning", "error"}:
                    severity = severity_value
        else:
            lowered = line.lower()
            severity_match = self._GST_SOURCE_SEVERITY.search(line)
            if severity_match:
                severity = severity_match.group("severity").lower()
            source_match = self._SOURCE_ID_FIELD.search(line)
            if source_match:
                source_id = int(source_match.group("source_id"))
            else:
                if severity_match:
                    element_match = self._CANONICAL_SOURCE_ELEMENT.search(
                        severity_match.group("element"))
                    if element_match:
                        source_id = int(element_match.group("source_id"))
            if ("reconnect attempt exceeded" in lowered
                    or "reconnection attempts exceeded" in lowered):
                event = "reconnect_attempt_exceeded"
                condition = "attempts_exceeded"
            elif "timed out" in lowered or "timeout" in lowered:
                event = "timeout"
                condition = "gstreamer_timeout" if severity else "timeout"
            elif "received eos" in lowered or "gst_message_eos" in lowered:
                event = "eos"
                condition = "end_of_stream"
            else:
                if severity_match:
                    event = f"gstreamer_{severity_match.group('severity').lower()}"
        if event is not None:
            with self._lock:
                self._source_events_total += 1
                self._append_source_event({
                    "event": event,
                    "source_id": source_id,
                    "source_generation": source_generation,
                    "severity": severity,
                    "condition": condition,
                    "native_monotonic_ns": native_ns,
                    # Native bus text has no timestamp in this build; this marks
                    # host receipt, not the exact time the GStreamer event arose.
                    "host_receipt_monotonic_ns": host_ns,
                })

    def record_source_guard_failure(self, snapshot: dict) -> None:
        """Capture the unchanged guard decision and numeric source state."""
        if not self._source_stall_diagnostics_enabled:
            return
        safe_fields = (
            "native_monotonic_ns", "received_age_seconds", "decode_count",
            "tracker_count", "decode_fps", "tracker_fps", "stage_age_seconds",
            "consecutive_good",
        )
        cameras = snapshot.get("camera_progress", {})
        safe_cameras = {
            camera_id: {key: values.get(key) for key in safe_fields}
            for camera_id, values in cameras.items()
            if isinstance(camera_id, str) and camera_id.startswith("CAM-")
            and isinstance(values, dict)
        }
        with self._lock:
            self._source_guard_failure = {
                "host_monotonic_ns": time.monotonic_ns(),
                "ready": bool(snapshot.get("ready")),
                "fresh": bool(snapshot.get("fresh")),
                "guard_thresholds": snapshot.get("guard_thresholds", {}),
                "camera_progress": safe_cameras,
            }

    def ingest(self, sanitized_line: str) -> None:
        raw_line = sanitized_line.rstrip("\r\n")
        is_pixel_event = raw_line.startswith("MOSAIC_PIXEL_PROVENANCE ")
        is_pixel_summary = raw_line.startswith("MOSAIC_PIXEL_PROVENANCE_SUMMARY ")
        pixel_line_too_long = (is_pixel_event and
                               len(raw_line) > self._pixel_provenance_line_limit)
        line = raw_line[:self._max_line_chars]
        if is_pixel_event:
            with self._lock:
                self._pixel_provenance_total += 1
                if (pixel_line_too_long or self._pixel_provenance_capacity == 0
                        or len(self._pixel_provenance) >= self._pixel_provenance_capacity):
                    self._pixel_provenance_dropped += 1
                else:
                    # Keep the complete, already-redacted JSON record. The
                    # generic rolling tail remains short and bounded.
                    self._pixel_provenance.append(raw_line)
        elif is_pixel_summary:
            with self._lock:
                self._pixel_provenance_summary = line
        if line.startswith("SIX_TRACKER_FRAME "):
            # Object-level metadata is delivered through the host receiver;
            # retain neither boxes nor object identifiers in diagnostic logs.
            return
        if "SIX_SHUTDOWN event=pipeline_null_started" in line:
            self.null_started.set()
        if "SIX_SHUTDOWN event=pipeline_null_observed" in line:
            self.null_completed.set()
        if self._source_stall_diagnostics_enabled:
            self._observe_source_diagnostic(line)
        lowered = line.lower()
        with self._lock:
            self._tail.append(line)
            # Preserve the one native post-tiler source/pad layout record
            # separately from the rolling event tail. Periodic preview stats
            # otherwise evict this startup-only mapping evidence.
            if line.startswith("MOSAIC_LABEL_METADATA ") and self._mosaic_label_metadata is None:
                self._mosaic_label_metadata = line
            if line.startswith("SIX_RTSP_SHUTDOWN "):
                self._rtsp_shutdown_total += 1
                self._rtsp_shutdown.append(line)
            # SIX_PROGRESS is structured telemetry. Its JSON fields include
            # fatal_metadata and source_errors, not GStreamer log severities.
            if line.startswith("SIX_PROGRESS "):
                self._progress.append(line)
                return
            if any(marker in lowered for marker in self._EVENT_MARKERS):
                self._events.append(line)
            if (self._SEVERITY.search(line)
                    or any(marker in lowered for marker in self._ERROR_MARKERS)):
                self._pending_error = {"message": line, "following_lines": []}
                self._errors.append(self._pending_error)
                self._pending_context = 4
            elif self._pending_context:
                if self._pending_error is not None:
                    self._pending_error["following_lines"].append(line)
                self._pending_context -= 1
                if self._pending_context == 0:
                    self._pending_error = None

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "recent_child_output": list(self._tail),
                "diagnostic_events": list(self._events),
                "source_progress_messages": list(self._progress),
                "mosaic_label_metadata": self._mosaic_label_metadata,
                "rtsp_shutdown_events": list(self._rtsp_shutdown),
                "rtsp_shutdown_events_observed": self._rtsp_shutdown_total,
                "rtsp_shutdown_events_dropped": max(
                    0, self._rtsp_shutdown_total - len(self._rtsp_shutdown)),
                "mosaic_pixel_provenance_events": list(self._pixel_provenance),
                "mosaic_pixel_provenance_events_observed": self._pixel_provenance_total,
                "mosaic_pixel_provenance_events_dropped": self._pixel_provenance_dropped,
                "mosaic_pixel_provenance_summary": self._pixel_provenance_summary,
                "source_stall_diagnostics": {
                    "enabled": self._source_stall_diagnostics_enabled,
                    "progress_samples": list(self._source_progress_samples),
                    "progress_samples_observed": self._source_progress_total,
                    "progress_samples_dropped": self._source_progress_dropped,
                    "events": list(self._source_events),
                    "events_observed": self._source_events_total,
                    "events_dropped": self._source_events_dropped,
                    "guard_failure": self._source_guard_failure,
                },
                "gstreamer_errors": [
                    {"message": item["message"],
                     "following_lines": list(item["following_lines"])}
                    for item in self._errors
                ],
            }


class CameraWallOutputDiagnostics:
    """Bounded credential-redacted tail of PySide6 output for failure reports."""

    def __init__(self, *, max_lines: int = 64, max_line_chars: int = 1200) -> None:
        self._lines = deque(maxlen=max_lines)
        self._max_line_chars = max_line_chars
        self._lock = threading.Lock()

    def ingest(self, sanitized_line: str) -> None:
        with self._lock:
            self._lines.append(sanitized_line.rstrip("\r\n")[:self._max_line_chars])

    def snapshot(self) -> list[str]:
        with self._lock:
            return list(self._lines)
