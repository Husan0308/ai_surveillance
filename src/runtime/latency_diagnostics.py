"""Bounded parser and summary builder for opt-in six-camera latency evidence."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import stat
from typing import Iterable


CAMERAS = {index: f"CAM-{index + 1:02d}" for index in range(6)}
MAX_NATIVE_SAMPLES = 720  # 6 sources x 1 sample/s x 120 seconds
MAX_MOSAIC_STATS = 180
MAX_QT_ROWS = 1440  # 6 tiles x 2 samples/s x 120 seconds
MAX_QT_PRESENTATION_STATS = 720  # 6 cards x 1 summary/s x 120 seconds
MAX_QT_LOG_BYTES = 3 * 1024 * 1024
MAX_ROW_BYTES = 8192


def _percentiles(values: Iterable[float]) -> dict:
    ordered = sorted(float(value) for value in values if math.isfinite(float(value)))
    if not ordered:
        return {"valid_sample_count": 0, "p50": None, "p95": None, "max": None}

    def nearest_rank(p: float) -> float:
        index = max(0, math.ceil(p * len(ordered)) - 1)
        return round(ordered[index], 6)

    return {
        "valid_sample_count": len(ordered),
        "p50": nearest_rank(0.50),
        "p95": nearest_rank(0.95),
        "max": round(ordered[-1], 6),
    }


def _uint(value: object, maximum: int = (1 << 64) - 1) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= maximum:
        return None
    return value


class LatencyRunCollector:
    """Retain only a bounded set of validated native and UI timing rows."""

    def __init__(self) -> None:
        self.native_samples: list[dict] = []
        self.native_observed = 0
        self.native_invalid = 0
        self.native_dropped = 0
        self.native_clock: dict | None = None
        self.native_summary: dict | None = None
        self.mosaic_stats: list[dict] = []
        self.mosaic_stats_observed = 0
        self.mosaic_stats_dropped = 0

    @staticmethod
    def _json_payload(line: str, prefix: str) -> dict | None:
        if not line.startswith(prefix):
            return None
        try:
            value = json.loads(line[len(prefix):].strip())
        except (json.JSONDecodeError, TypeError):
            return None
        return value if isinstance(value, dict) else None

    def ingest_child_line(self, line: str) -> bool:
        """Ingest one already-redacted native stdout line."""
        clock = self._json_payload(line, "SIX_LATENCY_CLOCK ")
        if clock is not None:
            if clock.get("clock") == "CLOCK_MONOTONIC":
                inode = _uint(clock.get("time_namespace_inode"))
                self.native_clock = {"clock": "CLOCK_MONOTONIC", "time_namespace_inode": inode}
            else:
                self.native_invalid += 1
            return True

        summary = self._json_payload(line, "SIX_LATENCY_SUMMARY ")
        if summary is not None:
            self.native_summary = summary
            return True

        sample = self._json_payload(line, "SIX_LATENCY_SAMPLE ")
        if sample is not None:
            self.native_observed += 1
            source_id = _uint(sample.get("source_id"), 5)
            frame_num = _uint(sample.get("frame_num"), (1 << 32) - 1)
            sample_ns = _uint(sample.get("sample_monotonic_ns"))
            latency = sample.get("latency_ms")
            exact = sample.get("frame_meta_exact_match")
            pts = sample.get("source_pts_ns")
            generation = sample.get("source_generation")
            camera = CAMERAS.get(source_id) if source_id is not None else None
            if (source_id is None or frame_num is None or sample_ns is None
                    or isinstance(latency, bool) or not isinstance(latency, (int, float))
                    or not math.isfinite(float(latency)) or float(latency) < 0.0
                    or not isinstance(exact, bool)
                    or sample.get("camera_id") != camera
                    or (pts is not None and _uint(pts) is None)
                    or (pts is not None and not exact)
                    or (generation is not None and
                        (_uint(generation) is None or not exact or pts is None))):
                self.native_invalid += 1
                return True
            if len(self.native_samples) >= MAX_NATIVE_SAMPLES:
                self.native_dropped += 1
                return True
            self.native_samples.append({
                "source_id": source_id,
                "camera_id": camera,
                "frame_num": frame_num,
                "source_pts_ns": pts,
                "frame_meta_exact_match": exact,
                "source_generation": generation,
                "latency_ms": float(latency),
                "sample_monotonic_ns": sample_ns,
            })
            return True

        stats = self._json_payload(line, "MOSAIC_PREVIEW_STATS ")
        if stats is not None:
            self.mosaic_stats_observed += 1
            if len(self.mosaic_stats) >= MAX_MOSAIC_STATS:
                self.mosaic_stats_dropped += 1
                return True
            self.mosaic_stats.append(stats)
            return True
        return False

    @staticmethod
    def _read_qt_rows(path: Path | None) -> tuple[list[dict], list[dict], dict]:
        if path is None:
            return [], [], {"available": False, "reason": "not_configured", "invalid_rows": 0,
                            "dropped_rows": 0, "presentation_stats_dropped": 0}
        try:
            info = path.lstat()
            if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                    or stat.S_IMODE(info.st_mode) != 0o600):
                return [], [], {"available": False, "reason": "not_regular_file", "invalid_rows": 0,
                                "dropped_rows": 0, "presentation_stats_dropped": 0}
            if info.st_size > MAX_QT_LOG_BYTES:
                return [], [], {"available": False, "reason": "size_limit_exceeded",
                                "invalid_rows": 0, "dropped_rows": 0,
                                "presentation_stats_dropped": 0}
            raw = path.read_bytes()
        except FileNotFoundError:
            return [], [], {"available": False, "reason": "not_created", "invalid_rows": 0,
                            "dropped_rows": 0, "presentation_stats_dropped": 0}
        except OSError:
            return [], [], {"available": False, "reason": "read_error", "invalid_rows": 0,
                            "dropped_rows": 0, "presentation_stats_dropped": 0}

        rows: list[dict] = []
        presentation_stats: list[dict] = []
        invalid = 0
        dropped = 0
        presentation_dropped = 0
        for line in raw.splitlines():
            if len(line) > MAX_ROW_BYTES:
                invalid += 1
                continue
            try:
                value = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                invalid += 1
                continue
            if not isinstance(value, dict):
                invalid += 1
                continue
            scope = value.get("measurement_scope")
            if scope == "qt_painted_composite_rate":
                if len(presentation_stats) >= MAX_QT_PRESENTATION_STATS:
                    presentation_dropped += 1
                else:
                    presentation_stats.append(value)
                continue
            if scope != "mosaic_publication_to_qt_tile_paint":
                continue
            if len(rows) >= MAX_QT_ROWS:
                dropped += 1
                continue
            rows.append(value)
        return rows, presentation_stats, {"available": True, "reason": None,
                                          "invalid_rows": invalid,
                                          "dropped_rows": dropped,
                                          "presentation_stats_dropped": presentation_dropped,
                                          "paint_rows": len(rows),
                                          "presentation_rate_rows": len(presentation_stats),
                                          "bytes": len(raw)}

    def snapshot(self, qt_log_path: Path | None, *, host_time_namespace_inode: int) -> dict:
        qt_rows, qt_rate_rows, qt_read = self._read_qt_rows(qt_log_path)
        native_inode = (self.native_clock or {}).get("time_namespace_inode")
        native_host_clock_match = (native_inode is not None and
                                   native_inode == host_time_namespace_inode)
        qt_rows_valid: list[dict] = []
        invalid_order = 0
        source_identity_unavailable = 0
        seen_tile_sequences: set[tuple[str, int]] = set()
        duplicate_tile_sequences = 0
        for row in qt_rows:
            camera = row.get("camera_id")
            source_id = _uint(row.get("source_id"), 5)
            sequence = _uint(row.get("mosaic_sequence"))
            publish_ns = _uint(row.get("t6_mosaic_publish_monotonic_ns"))
            ipc_ns = _uint(row.get("t7_ipc_read_completed_monotonic_ns"))
            image_ns = _uint(row.get("t7b_owned_image_ready_monotonic_ns"))
            paint_ns = _uint(row.get("t8_qt_paint_complete_monotonic_ns"))
            qt_inode = _uint(row.get("time_namespace_inode"))
            if (source_id is None or CAMERAS[source_id] != camera or sequence is None
                    or publish_ns is None or ipc_ns is None or image_ns is None
                    or paint_ns is None):
                invalid_order += 1
                continue
            if (not (publish_ns <= ipc_ns <= image_ns <= paint_ns)
                    or row.get("clock_order_valid") is not True
                    or qt_inode != host_time_namespace_inode
                    or not native_host_clock_match):
                invalid_order += 1
                continue
            key = (camera, sequence)
            if key in seen_tile_sequences:
                duplicate_tile_sequences += 1
                continue
            seen_tile_sequences.add(key)
            identity = row.get("source_frame_identity")
            if identity in (None, "UNAVAILABLE_IN_MOSAIC_IPC_V4",
                            "NOT_OBSERVED_MOSAIC_V4"):
                source_identity_unavailable += 1
            qt_rows_valid.append({
                "camera_id": camera,
                "source_id": source_id,
                "mosaic_sequence": sequence,
                "publish_to_ipc_read_ms": (ipc_ns - publish_ns) / 1e6,
                "ipc_read_to_qt_paint_ms": (paint_ns - ipc_ns) / 1e6,
                "ipc_read_to_qimage_ready_ms": (image_ns - ipc_ns) / 1e6,
                "qimage_ready_to_qt_paint_ms": (paint_ns - image_ns) / 1e6,
                "publish_to_qt_paint_ms": (paint_ns - publish_ns) / 1e6,
                "source_frame_identity": identity,
            })

        native_by_source = {}
        qt_by_camera = {}
        host_ipc_to_qt_by_camera = {}
        qt_rate_by_camera = {}
        native_summary_sources = ((self.native_summary or {}).get("per_source")
                                  if isinstance(self.native_summary, dict) else None)
        if not isinstance(native_summary_sources, list):
            native_summary_sources = []
        for source_id, camera in CAMERAS.items():
            native_values = [row["latency_ms"] for row in self.native_samples
                             if row["source_id"] == source_id]
            source_rows = [row for row in self.native_samples
                           if row["source_id"] == source_id]
            native_by_source[camera] = {
                **_percentiles(native_values),
                "sample_attempts": (native_summary_sources[source_id].get("sample_attempts")
                                    if source_id < len(native_summary_sources) and
                                    isinstance(native_summary_sources[source_id], dict) else None),
                "samples_missing_from_api": (native_summary_sources[source_id].get("api_missing")
                                             if source_id < len(native_summary_sources) and
                                             isinstance(native_summary_sources[source_id], dict) else None),
                "source_frame_identity_match_count": sum(
                    row["frame_meta_exact_match"] for row in source_rows),
                "source_pts_missing_count": sum(row["source_pts_ns"] is None for row in source_rows),
                "first_sample_monotonic_ns": min((row["sample_monotonic_ns"] for row in source_rows),
                                                  default=None),
                "last_sample_monotonic_ns": max((row["sample_monotonic_ns"] for row in source_rows),
                                                 default=None),
            }
            camera_rows = [row["publish_to_qt_paint_ms"] for row in qt_rows_valid
                           if row["camera_id"] == camera]
            qt_by_camera[camera] = _percentiles(camera_rows)
            host_ipc_rows = [row["ipc_read_to_qt_paint_ms"] for row in qt_rows_valid
                             if row["camera_id"] == camera]
            host_ipc_to_qt_by_camera[camera] = _percentiles(host_ipc_rows)
            rate_values = []
            for row in qt_rate_rows:
                source_id = _uint(row.get("source_id"), 5)
                fps = row.get("qt_paint_fps")
                elapsed = _uint(row.get("interval_monotonic_ns"))
                first_seq = _uint(row.get("first_mosaic_sequence"))
                last_seq = _uint(row.get("last_mosaic_sequence"))
                distinct = _uint(row.get("distinct_composites_painted"))
                if (source_id is None or CAMERAS.get(source_id) != camera
                        or row.get("camera_id") != camera
                        or _uint(row.get("time_namespace_inode")) != host_time_namespace_inode
                        or elapsed is None or elapsed == 0 or first_seq is None
                        or last_seq is None or last_seq <= first_seq
                        or distinct is None or distinct < 2
                        or isinstance(fps, bool) or not isinstance(fps, (int, float))
                        or not math.isfinite(float(fps)) or float(fps) <= 0):
                    continue
                rate_values.append(float(fps))
            qt_rate_by_camera[camera] = _percentiles(rate_values)

        return {
            "clock_domains": {
                "host_clock": "CLOCK_MONOTONIC",
                "host_time_namespace_inode": host_time_namespace_inode,
                "native_clock": (self.native_clock or {}).get("clock"),
                "native_time_namespace_inode": native_inode,
                "native_matches_host": native_host_clock_match,
                "qt_rows_match_host_namespace": bool(qt_rows) and all(
                    _uint(row.get("time_namespace_inode")) == host_time_namespace_inode
                    for row in qt_rows if isinstance(row, dict)),
                "clock_origin_rule": "never combine DeepStream system timestamps or RTP PTS with host monotonic timestamps",
            },
            "deepstream_decoder_input_to_sink_latency": {
                "measurement_boundary": "NVIDIA nvds_measure_buffer_latency at the existing post-OSD sink probe; decoder input to probe call",
                "per_camera": native_by_source,
                "samples": self.native_samples,
                "observed": self.native_observed,
                "invalid": self.native_invalid,
                "collector_dropped": self.native_dropped,
                "queue_summary": self.native_summary,
            },
            "mosaic_preview_callback_to_ipc_publish": {
                "measurement_boundary": "existing preview appsink callback start through composite IPC publication; not upstream DeepStream processing latency",
                "periodic_stats": self.mosaic_stats,
                "observed": self.mosaic_stats_observed,
                "collector_dropped": self.mosaic_stats_dropped,
            },
            "composite_ipc_to_qt_paint": {
                "measurement_boundary": "composite publication timestamp through host IPC read, owned QImage creation, and Qt paintEvent completion; not physical scanout",
                "clock_compatible": native_host_clock_match,
                "per_camera_card": qt_by_camera,
                "host_ipc_read_to_qt_paint_per_camera_card": host_ipc_to_qt_by_camera,
                "qt_presentation_fps_by_camera_card": qt_rate_by_camera,
                "matched_tile_observations": qt_rows_valid,
                "qt_log": qt_read,
                "invalid_clock_or_order_rows": invalid_order,
                "duplicate_tile_sequences": duplicate_tile_sequences,
                "rows_without_per_source_identity": source_identity_unavailable,
            },
            "per_camera_source_frame_to_tile_latency": "NOT_MEASURED: mosaic IPC v4 does not contain the exact source frame contributing to each cached tiler tile",
            "total_decoder_input_to_qt_latency": "NOT_MEASURED: no exact source-frame-to-tile correlation",
            "camera_capture_to_screen_latency": "NOT_MEASURED: no trusted camera capture timestamp or external synchronization",
            "screen_scanout_latency": "NOT_MEASURED: Qt paint completion is not physical display scanout",
            "diagnostic_limits": {
                "max_native_records": MAX_NATIVE_SAMPLES,
                "max_mosaic_stats_records": MAX_MOSAIC_STATS,
                "max_qt_records": MAX_QT_ROWS,
                "max_qt_log_bytes": MAX_QT_LOG_BYTES,
                "first_native_record_present": bool(self.native_samples),
                "last_native_record_present": bool(self.native_samples),
            },
        }
