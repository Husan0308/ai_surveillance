"""Read-only per-source liveness guard using official deepstream-app PERF lines.

DeepStream 9.1 prints the recent per-source FPS every configured perf interval,
five seconds in our live config. This is post-pipeline progress evidence, NOT
exact frame-index/PTS continuity or proof of display or exposure timestamps.

No RTSP connection and no native/GPU imports are required by this module.
"""
from __future__ import annotations

import re
import json
import math
import os
import threading
import time

CAMERA_IDS = ("CAM-01", "CAM-02", "CAM-03", "CAM-04", "CAM-05", "CAM-06")
# deepstream-app uses **PERF: for one application with multiple sources.
# Each source is printed as recent (cumulative) FPS.
_PERF_LINE = re.compile(r"^\s*\*\*PERF:\s*(.*?)\s*$")
_FPS_PAIR = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*\(\s*([0-9]+(?:\.[0-9]+)?)\s*\)")


class SourceFpsMonitor:
    def __init__(self, *, min_fps: float = 5.0, max_age_sec: float = 15.0,
                 min_consecutive: int = 2,
                 require_native_timestamp_age: bool = False) -> None:
        if min_fps <= 0 or max_age_sec <= 0 or min_consecutive < 1:
            raise ValueError("invalid monitoring thresholds")
        self.min_fps = min_fps
        self.max_age_sec = max_age_sec
        self.min_consecutive = min_consecutive
        self.require_native_timestamp_age = bool(require_native_timestamp_age)
        self._lock = threading.Lock()
        self._seen_at: float | None = None
        self._fps: tuple[float, ...] = ()
        self._streak = 0
        self._samples = 0
        self._native_progress_seen = False
        self._native = {
            camera_id: {
                "received_at": None,
                "source_generation": None,
                "event_ns": None,
                "native_age_at_receipt_seconds": None,
                "decode_count": None,
                "tracker_count": None,
                "decode_fps": 0.0,
                "tracker_fps": 0.0,
                "stage_age_seconds": None,
                "streak": 0,
                "lifecycle_state": None,
                "lifecycle_generation": None,
                "lifecycle_event_ns": None,
                "lifecycle_received_at": None,
            }
            for camera_id in CAMERA_IDS
        }

    @staticmethod
    def _nonnegative_int(value: object) -> bool:
        return isinstance(value, int) and not isinstance(value, bool) and value >= 0

    def _ingest_native_progress(self, line: str, stamp: float) -> bool:
        prefix, separator, payload = line.partition(" ")
        if prefix != "SIX_PROGRESS" or not separator:
            return False
        try:
            sample = json.loads(payload)
        except (TypeError, json.JSONDecodeError):
            return False
        if not isinstance(sample, dict):
            return False

        source_id = sample.get("source_id")
        if (not self._nonnegative_int(source_id) or source_id >= len(CAMERA_IDS)
                or sample.get("camera_id") != CAMERA_IDS[source_id]
                or sample.get("fatal_metadata") is not False):
            return False
        generation = sample.get("source_generation")
        # Old progress fixtures may omit generation. Once a source reports
        # a known generation, however, subsequent unknown generations cannot
        # safely be compared with that source's previous counters.
        if generation is not None and not self._nonnegative_int(generation):
            return False
        event_ns = sample.get("monotonic_ns")
        stages = sample.get("stages")
        if (not self._nonnegative_int(event_ns) or event_ns == 0
                or not isinstance(stages, list) or len(stages) < 4):
            return False
        native_age_at_receipt_ns = None
        if self.require_native_timestamp_age:
            # The opt-in Fix 7C container shares the host CLOCK_MONOTONIC
            # domain. Reject buffered records older than the unchanged
            # freshness budget instead of refreshing receipt time when a
            # delayed burst is parsed. A 0.5s future tolerance covers only
            # timestamp sampling/float conversion skew; larger mismatches fail
            # closed as an unknown clock-domain relationship.
            received_ns = int(stamp * 1_000_000_000)
            native_age_at_receipt_ns = received_ns - event_ns
            if (native_age_at_receipt_ns < -500_000_000
                    or native_age_at_receipt_ns > self.max_age_sec * 1_000_000_000):
                return False
        decode, tracker = stages[0], stages[3]
        if not isinstance(decode, dict) or not isinstance(tracker, dict):
            return False
        decode_count, decode_last_ns = decode.get("count"), decode.get("last_ns")
        tracker_count, tracker_last_ns = tracker.get("count"), tracker.get("last_ns")
        if not all(self._nonnegative_int(v) for v in (
                decode_count, decode_last_ns, tracker_count, tracker_last_ns)):
            return False

        # Native monotonic time comes from the same host kernel clock inside
        # the default container time namespace. Rates use deltas of that clock;
        # receipt time is used separately for the supervisor's freshness check.
        # Reject timestamps newer than the native sample.
        if decode_last_ns > event_ns or tracker_last_ns > event_ns:
            return False

        # Both required stages must be fresh; use the older stage.
        stage_age_ns = max(
            event_ns - decode_last_ns,
            event_ns - tracker_last_ns,
        )

        camera_id = CAMERA_IDS[source_id]
        with self._lock:
            self._native_progress_seen = True
            state = self._native[camera_id]
            previous_ns = state["event_ns"]
            previous_generation = state["source_generation"]
            # Ignore stale/unknown generations without corrupting a newer
            # source's baseline. Native generations increase on reconnect.
            if previous_generation is not None and (
                    generation is None or generation < previous_generation):
                return False
            if previous_ns is not None and event_ns <= previous_ns:
                return False
            generation_changed = (previous_ns is not None
                                  and generation != previous_generation)
            previous_decode = state["decode_count"]
            previous_tracker = state["tracker_count"]
            if generation_changed:
                # New source generation may restart frame counters at zero.
                # Never divide deltas across the reconnect boundary.
                previous_ns = previous_decode = previous_tracker = None
            decode_fps = tracker_fps = 0.0
            progressing = False
            if (previous_ns is not None and event_ns > previous_ns
                    and previous_decode is not None and previous_tracker is not None):
                elapsed = (event_ns - previous_ns) / 1_000_000_000.0
                decode_delta = decode_count - previous_decode
                tracker_delta = tracker_count - previous_tracker
                if decode_delta >= 0 and tracker_delta >= 0 and elapsed > 0:
                    decode_fps = decode_delta / elapsed
                    tracker_fps = tracker_delta / elapsed
                    progressing = decode_delta > 0 and tracker_delta > 0

            stage_age_seconds = stage_age_ns / 1_000_000_000.0
            good = (progressing and decode_fps >= self.min_fps
                    and tracker_fps >= self.min_fps
                    and stage_age_seconds <= self.max_age_sec)
            state.update({
                "received_at": stamp,
                "source_generation": generation,
                "event_ns": event_ns,
                "native_age_at_receipt_seconds": (
                    native_age_at_receipt_ns / 1_000_000_000
                    if native_age_at_receipt_ns is not None else None),
                "decode_count": decode_count,
                "tracker_count": tracker_count,
                "decode_fps": decode_fps,
                "tracker_fps": tracker_fps,
                "stage_age_seconds": stage_age_seconds,
                "streak": state["streak"] + 1 if good else 0,
            })
            self._samples += 1
        return True

    def _ingest_native_lifecycle(self, line: str, stamp: float) -> None:
        try:
            record = json.loads(line.partition(" ")[2])
        except (TypeError, json.JSONDecodeError):
            return
        if not isinstance(record, dict):
            return
        source_id = record.get("source_id")
        generation = record.get("source_generation")
        event_ns = record.get("monotonic_ns")
        state = record.get("state")
        if (not self._nonnegative_int(source_id) or source_id >= len(CAMERA_IDS)
                or record.get("camera_id") != CAMERA_IDS[source_id]
                or not self._nonnegative_int(generation)
                or not self._nonnegative_int(event_ns) or event_ns == 0
                or state not in {"online", "reconnecting", "offline"}):
            return
        with self._lock:
            current = self._native[CAMERA_IDS[source_id]]
            prior_generation = current["lifecycle_generation"]
            prior_event_ns = current["lifecycle_event_ns"]
            if prior_generation is not None and generation < prior_generation:
                return
            if (prior_generation == generation and prior_event_ns is not None
                    and event_ns <= prior_event_ns):
                return
            current["lifecycle_state"] = state
            current["lifecycle_generation"] = generation
            current["lifecycle_event_ns"] = event_ns
            current["lifecycle_received_at"] = stamp

    def ingest(self, line: str, *, now: float | None = None) -> bool:
        stamp = time.monotonic() if now is None else now
        if line.startswith("SIX_SOURCE_STATE "):
            self._ingest_native_lifecycle(line, stamp)
            return False
        if line.startswith("SIX_PROGRESS "):
            return self._ingest_native_progress(line, stamp)
        match = _PERF_LINE.match(line)
        if not match:
            return False
        pairs = _FPS_PAIR.findall(match.group(1))
        # Excludes header lines and half-written lines.
        if len(pairs) != len(CAMERA_IDS):
            return False
        latest = tuple(float(value) for value, _average in pairs)
        with self._lock:
            if self._seen_at is None or stamp - self._seen_at > self.max_age_sec:
                self._streak = 0
            self._fps = latest
            self._seen_at = stamp
            self._samples += 1
            if all(value >= self.min_fps for value in latest):
                self._streak += 1
            else:
                self._streak = 0
        return True

    def snapshot(self, *, now: float | None = None) -> dict:
        stamp = time.monotonic() if now is None else now
        with self._lock:
            if self._native_progress_seen:
                ages = {
                    camera_id: (None if state["received_at"] is None else
                                max(0.0, stamp - state["received_at"]))
                    for camera_id, state in self._native.items()
                }
                fresh = all(
                    age is not None and age <= self.max_age_sec
                    and self._native[camera_id]["stage_age_seconds"] is not None
                    and self._native[camera_id]["stage_age_seconds"] <= self.max_age_sec
                    for camera_id, age in ages.items()
                )
                lifecycle_ok = all(
                    state["lifecycle_state"] not in {"reconnecting", "offline"}
                    or state["lifecycle_received_at"] is None
                    or stamp - state["lifecycle_received_at"] > self.max_age_sec
                    for state in self._native.values()
                )
                ready = fresh and lifecycle_ok and all(
                    state["streak"] >= self.min_consecutive
                    for state in self._native.values()
                )
                return {
                    "ready": ready,
                    "fresh": fresh,
                    "lifecycle_ok": lifecycle_ok,
                    "age_seconds": max((age for age in ages.values() if age is not None),
                                        default=None),
                    "samples": self._samples,
                    "consecutive_good": min(
                        (state["streak"] for state in self._native.values()), default=0),
                    "camera_fps": {
                        camera_id: state["tracker_fps"]
                        for camera_id, state in self._native.items()
                    },
                    "camera_stage_fps": {
                        camera_id: {"decode": state["decode_fps"],
                                    "tracker": state["tracker_fps"]}
                        for camera_id, state in self._native.items()
                    },
                    "camera_stage_age_seconds": {
                        camera_id: state["stage_age_seconds"]
                        for camera_id, state in self._native.items()
                    },
                    "require_native_timestamp_age": self.require_native_timestamp_age,
                    # Keep the exact native counter state available to an
                    # opt-in failure diagnostic. These are observations from
                    # the same monotonic progress records used by the guard;
                    # they do not change readiness or failure thresholds.
                    "camera_lifecycle": {
                        camera_id: {
                            "state": state["lifecycle_state"],
                            "source_generation": state["lifecycle_generation"],
                            "native_monotonic_ns": state["lifecycle_event_ns"],
                            "received_age_seconds": (None if state["lifecycle_received_at"] is None
                                else max(0.0, stamp - state["lifecycle_received_at"])),
                        }
                        for camera_id, state in self._native.items()
                    },
                    "camera_progress": {
                        camera_id: {
                            "native_monotonic_ns": state["event_ns"],
                            "native_age_at_receipt_seconds":
                                state["native_age_at_receipt_seconds"],
                            "source_generation": state["source_generation"],
                            "received_age_seconds": ages[camera_id],
                            "decode_count": state["decode_count"],
                            "tracker_count": state["tracker_count"],
                            "decode_fps": state["decode_fps"],
                            "tracker_fps": state["tracker_fps"],
                            "stage_age_seconds": state["stage_age_seconds"],
                            "consecutive_good": state["streak"],
                        }
                        for camera_id, state in self._native.items()
                    },
                    "source_progress_mode": "native_decode_and_tracker_counters",
                    "guard_thresholds": {
                        "minimum_fps": self.min_fps,
                        "maximum_age_seconds": self.max_age_sec,
                        "required_consecutive_good_samples": self.min_consecutive,
                    },
                    "limited_to": "in-process stage frame counts; not visual display or exact exposure time",
                }
            age = None if self._seen_at is None else max(0.0, stamp - self._seen_at)
            fresh = age is not None and age <= self.max_age_sec
            ready = fresh and self._streak >= self.min_consecutive
            return {
                "ready": ready,
                "fresh": fresh,
                "lifecycle_ok": True,
                "age_seconds": age,
                "samples": self._samples,
                "consecutive_good": self._streak,
                "camera_fps": dict(zip(CAMERA_IDS, self._fps)),
                "camera_stage_fps": {},
                "source_progress_mode": "deepstream_perf_log",
                "guard_thresholds": {
                    "minimum_fps": self.min_fps,
                    "maximum_age_seconds": self.max_age_sec,
                    "required_consecutive_good_samples": self.min_consecutive,
                },
                "limited_to": "DeepStream app recent FPS; not exact frame PTS",
            }


RECOVERY_STATES = ("CONNECTING", "ONLINE", "DEGRADED", "RECONNECTING", "RECOVERED")
DEFAULT_RECOVERY_GRACE_SECONDS = 60.0
MIN_RECOVERY_GRACE_SECONDS = 45.0
MAX_RECOVERY_GRACE_SECONDS = 60.0


def configured_recovery_grace_seconds(value: str | None = None) -> float:
    """Return the bounded daily all-source recovery window (45–60 seconds)."""
    raw = os.environ.get("SIX_LIVE_RECOVERY_GRACE_SECONDS") if value is None else value
    if raw is None or not raw.strip():
        return DEFAULT_RECOVERY_GRACE_SECONDS
    try:
        result = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("SIX_LIVE_RECOVERY_GRACE_SECONDS must be 45..60 seconds") from exc
    if (not math.isfinite(result)
            or not MIN_RECOVERY_GRACE_SECONDS <= result <= MAX_RECOVERY_GRACE_SECONDS):
        raise ValueError("SIX_LIVE_RECOVERY_GRACE_SECONDS must be 45..60 seconds")
    return result


class SourceRecoveryStateMachine:
    """Track per-camera health separately from whole-application restart policy.

    The five-FPS guard is unchanged. Native source retries run while an
    individual camera is degraded; only after that camera remains unhealthy
    for the configured grace does the daily owner become restart-eligible.
    If every source is unhealthy, the same grace applies to the whole outage.
    Initial startup uses the same bounded grace per source.
    """

    def __init__(self, *, min_fps: float = 5.0,
                 grace_seconds: float = DEFAULT_RECOVERY_GRACE_SECONDS,
                 reconnecting_after_seconds: float = 3.0,
                 required_good_samples: int = 2,
                 stale_after_seconds: float = 15.0) -> None:
        if (not math.isfinite(min_fps) or min_fps < 5.0
                or not math.isfinite(grace_seconds)
                or not MIN_RECOVERY_GRACE_SECONDS <= grace_seconds <= MAX_RECOVERY_GRACE_SECONDS
                or not math.isfinite(reconnecting_after_seconds)
                or reconnecting_after_seconds <= 0
                or type(required_good_samples) is not int or required_good_samples < 1
                or not math.isfinite(stale_after_seconds) or stale_after_seconds <= 0):
            raise ValueError("invalid source recovery policy")
        self.min_fps = float(min_fps)
        self.grace_seconds = float(grace_seconds)
        self.reconnecting_after_seconds = float(reconnecting_after_seconds)
        self.required_good_samples = required_good_samples
        self.stale_after_seconds = float(stale_after_seconds)
        self.states = {camera_id: "CONNECTING" for camera_id in CAMERA_IDS}
        self._started_at: float | None = None
        self._all_down_since: float | None = None
        self._unhealthy_since: dict[str, float | None] = {
            camera_id: None for camera_id in CAMERA_IDS
        }
        self._ever_online = False

    @staticmethod
    def _mapping(value: object) -> dict:
        return value if isinstance(value, dict) else {}

    @staticmethod
    def _finite_nonnegative(value: object) -> bool:
        return (isinstance(value, (int, float)) and not isinstance(value, bool)
                and math.isfinite(value) and value >= 0)

    def update(self, snapshot: dict, *, now: float | None = None) -> dict:
        stamp = time.monotonic() if now is None else float(now)
        if not math.isfinite(stamp):
            raise ValueError("recovery time must be finite")
        if self._started_at is None:
            self._started_at = stamp
        progress = self._mapping(snapshot.get("camera_progress"))
        lifecycle = self._mapping(snapshot.get("camera_lifecycle"))
        good_by_camera: dict[str, bool] = {}
        transitions: list[dict] = []
        state_rows: dict[str, dict] = {}

        for camera_id in CAMERA_IDS:
            row = self._mapping(progress.get(camera_id))
            life = self._mapping(lifecycle.get(camera_id))
            decode_fps = row.get("decode_fps")
            tracker_fps = row.get("tracker_fps")
            received_age = row.get("received_age_seconds")
            stage_age = row.get("stage_age_seconds")
            streak = row.get("consecutive_good", 0)
            native_state = life.get("state")
            valid_numbers = all(self._finite_nonnegative(value) for value in
                                (decode_fps, tracker_fps, streak))
            age_ok = (self._finite_nonnegative(received_age)
                      and self._finite_nonnegative(stage_age)
                      and received_age <= self.stale_after_seconds
                      and stage_age <= self.stale_after_seconds)
            healthy = bool(valid_numbers and age_ok
                           and streak >= self.required_good_samples
                           and decode_fps >= self.min_fps
                           and tracker_fps >= self.min_fps
                           and native_state not in {"reconnecting", "offline"})
            good_by_camera[camera_id] = healthy
            if healthy:
                self._unhealthy_since[camera_id] = None
            elif self._unhealthy_since[camera_id] is None:
                self._unhealthy_since[camera_id] = stamp
            previous = self.states[camera_id]

            if healthy:
                next_state = ("RECOVERED" if previous in {"DEGRADED", "RECONNECTING"}
                              else "ONLINE")
                if previous == "RECOVERED":
                    next_state = "ONLINE"
                self._ever_online = True
            elif native_state in {"reconnecting", "offline"}:
                next_state = "RECONNECTING"
            elif received_age is None:
                next_state = "CONNECTING" if not self._ever_online else "RECONNECTING"
            elif (not self._finite_nonnegative(stage_age)
                  or stage_age > self.reconnecting_after_seconds
                  or received_age > self.reconnecting_after_seconds):
                next_state = "RECONNECTING"
            else:
                next_state = "DEGRADED"

            self.states[camera_id] = next_state
            if previous != next_state:
                transitions.append({
                    "camera_id": camera_id, "from": previous, "to": next_state,
                    "monotonic_seconds": stamp, "decode_fps": decode_fps,
                    "tracker_fps": tracker_fps, "stage_age_seconds": stage_age,
                    "source_generation": row.get("source_generation"),
                })
            state_rows[camera_id] = {
                "state": next_state, "healthy": healthy,
                "decode_fps": decode_fps, "tracker_fps": tracker_fps,
                "received_age_seconds": received_age,
                "stage_age_seconds": stage_age,
                "source_generation": row.get("source_generation"),
            }

        all_unhealthy = not any(good_by_camera.values())
        if self._ever_online:
            if all_unhealthy:
                if self._all_down_since is None:
                    self._all_down_since = stamp
            else:
                self._all_down_since = None
            outage_seconds = (None if self._all_down_since is None
                              else max(0.0, stamp - self._all_down_since))
        else:
            outage_seconds = max(0.0, stamp - self._started_at)
        unhealthy_seconds = {
            camera_id: (None if started is None else max(0.0, stamp - started))
            for camera_id, started in self._unhealthy_since.items()
        }
        expired_sources = [camera_id for camera_id, age in unhealthy_seconds.items()
                           if age is not None and age >= self.grace_seconds]
        if not self._ever_online:
            restart_reason = "startup_not_ready"
        elif all_unhealthy and outage_seconds is not None and outage_seconds >= self.grace_seconds:
            restart_reason = "all_sources_unhealthy"
        else:
            restart_reason = "source_recovery_grace_exceeded"
        restart_required = bool(expired_sources)
        return {
            "states": state_rows,
            "transitions": transitions,
            "all_sources_unhealthy": all_unhealthy,
            "all_source_outage_seconds": outage_seconds,
            "source_unhealthy_seconds": unhealthy_seconds,
            "recovery_expired_sources": expired_sources,
            "grace_seconds": self.grace_seconds,
            "restart_required": restart_required,
            "restart_reason": restart_reason if restart_required else None,
        }
