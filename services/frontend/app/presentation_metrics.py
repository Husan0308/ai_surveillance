"""Bounded paint metrics and diagnostic file output."""
from __future__ import annotations

import atexit
import json
import os
from pathlib import Path
from typing import TextIO


_TIMING_HANDLES: dict[Path, TextIO] = {}
_TIMING_PENDING_ROWS = 0
_TIMING_FLUSH_ROWS = 12
_PREVIEW_TIMING_SAMPLE_LIMIT = 240  # 2 Hz/card for a maximum 120-second run.
# Long-run summaries are intentionally periodic rather than per-paint.  The
# detailed timing sample limit above remains bounded, while these summaries
# keep a 13-hour diagnostic comfortably below the report budget.
PRESENTATION_SUMMARY_INTERVAL_NS = 60_000_000_000


class PaintTelemetryAccumulator:
    """Bounded per-card paint acknowledgments for long-running diagnostics."""
    def __init__(self, camera_id: str, source_id: int) -> None:
        self.camera_id = camera_id
        self.source_id = int(source_id)
        self.last_sequence = 0
        self.last_paint_monotonic_ns = 0
        self.last_progress_monotonic_ns = 0
        self.new_painted_frames = 0
        self.duplicate_paints = 0
        self.out_of_order = 0
        self.max_paint_gap_ns = 0
        self.stale_intervals = 0
        self.stale_started_ns = 0
        self.max_stale_duration_ns = 0

    def observe_paint(self, sequence: int, now_ns: int) -> None:
        sequence, now_ns = int(sequence), int(now_ns)
        if self.last_paint_monotonic_ns:
            self.max_paint_gap_ns = max(self.max_paint_gap_ns,
                                        now_ns - self.last_paint_monotonic_ns)
        self.last_paint_monotonic_ns = now_ns
        if sequence <= self.last_sequence:
            self.duplicate_paints += 1
            if sequence < self.last_sequence:
                self.out_of_order += 1
            return
        self.last_sequence = sequence
        self.last_progress_monotonic_ns = now_ns
        self.new_painted_frames += 1

    def observe_state(self, state: str, now_ns: int) -> None:
        now_ns = int(now_ns)
        if state == "stale" and not self.stale_started_ns:
            self.stale_started_ns = now_ns
            self.stale_intervals += 1
        elif state == "fresh" and self.stale_started_ns:
            self.max_stale_duration_ns = max(
                self.max_stale_duration_ns, now_ns - self.stale_started_ns)
            self.stale_started_ns = 0

    def snapshot(self, now_ns: int) -> dict:
        now_ns = int(now_ns)
        stale_age = now_ns - self.stale_started_ns if self.stale_started_ns else 0
        return {
            "type": "qt_card_presentation_summary",
            "camera_id": self.camera_id,
            "expected_source_id": self.source_id,
            "ipc_identity_scope": "composite_mosaic_v4",
            "sequence_scope": "shared_composite_ipc_sequence",
            "paint_scope": "qt_tile_widget_paint",
            "per_camera_source_freshness": "NOT_OBSERVED_MOSAIC_V4",
            "source_frame_identity": "NOT_OBSERVED_MOSAIC_V4",
            "source_frame_identity_reason": "tiler cache may reuse a prior source frame within a newer composite",
            "latest_painted_sequence": self.last_sequence,
            "latest_paint_monotonic_ns": self.last_paint_monotonic_ns,
            "latest_progress_monotonic_ns": self.last_progress_monotonic_ns,
            "new_painted_frames": self.new_painted_frames,
            "duplicate_paints": self.duplicate_paints,
            "out_of_order_sequences": self.out_of_order,
            "max_paint_gap_ns": self.max_paint_gap_ns,
            "stale_intervals": self.stale_intervals,
            "current_stale_age_ns": stale_age,
            "max_stale_duration_ns": self.max_stale_duration_ns,
            "clock_domain": "CLOCK_MONOTONIC",
        }


def _time_namespace_inode() -> int | None:
    try:
        return os.stat("/proc/self/ns/time").st_ino
    except OSError:
        return None


_TIME_NAMESPACE_INODE = _time_namespace_inode()


def _flush_timing_handles() -> None:
    global _TIMING_PENDING_ROWS
    for handle in tuple(_TIMING_HANDLES.values()):
        try:
            handle.flush()
            handle.close()
        except OSError:
            pass
    _TIMING_HANDLES.clear()
    _TIMING_PENDING_ROWS = 0


atexit.register(_flush_timing_handles)


def _write_timing_row(output: Path, row: dict) -> None:
    """Append diagnostic telemetry without opening the file on every paint."""
    global _TIMING_PENDING_ROWS
    try:
        handle = _TIMING_HANDLES.get(output)
        if handle is None or handle.closed:
            output.parent.mkdir(parents=True, exist_ok=True)
            # The parent is a private per-run directory; mode 0600 keeps the
            # timing record private even when the caller has a permissive umask.
            fd = os.open(output, os.O_WRONLY | os.O_CREAT | os.O_APPEND |
                         getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0), 0o600)
            os.fchmod(fd, 0o600)
            handle = os.fdopen(fd, "a", encoding="utf-8", buffering=16 * 1024)
            _TIMING_HANDLES[output] = handle
        handle.write(json.dumps(row, separators=(",", ":")) + "\n")
        _TIMING_PENDING_ROWS += 1
        # The long-run soak consumes these summaries while the GUI is alive.
        # Flush summary rows at their cadence so a 60 s UI record interval does
        # not become a 120 s visibility interval due to the batch flush count.
        summary = row.get("type") in {
            "qt_card_presentation_summary", "qt_ui_heartbeat",
        }
        if summary or _TIMING_PENDING_ROWS >= _TIMING_FLUSH_ROWS:
            # At the configured sample rate this flush is about once per
            # second, including failure cases where the UI receives SIGTERM.
            for open_handle in tuple(_TIMING_HANDLES.values()):
                open_handle.flush()
            _TIMING_PENDING_ROWS = 0
    except OSError:
        # Timing telemetry is diagnostic-only and must never disrupt UI.
        pass
