from __future__ import annotations

import sys
import os
import signal
import time
from pathlib import Path

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QHBoxLayout, QLabel, QMainWindow, QPushButton, QVBoxLayout, QWidget

from services.frontend.app.api_client import ApiClient
from services.frontend.app.camera_wall import CameraWall, _write_timing_row
from services.frontend.app.config import effective_frame_refresh_interval_ms, load_settings
from services.camera_v11.mosaic_preview_ipc_v1 import (
    MOSAIC_PREVIEW_PATH,
    feature_enabled,
    wall_feature_enabled,
)


ALL_CAMERAS = tuple(f"CAM-{index:02d}" for index in range(1, 7))


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.settings = load_settings()
        self.setWindowTitle("AI Surveillance")
        self.resize(1920, 1080)

        self.api_status = QLabel("API: checking...")
        self.ml_status = QLabel("ML: checking...")
        self.camera_count = QLabel("Camera wall: checking...")
        self.tracking_status = QLabel("Track IDs: local NvDCF")

        self.mosaic_wall_enabled = wall_feature_enabled()
        self.camera_wall = CameraWall(
            mosaic_backed_preview=self.mosaic_wall_enabled,
            mosaic_preview_path=os.getenv("V11_UI_MOSAIC_PREVIEW_PATH", MOSAIC_PREVIEW_PATH),
        )
        self.camera_wall.set_cameras(list(ALL_CAMERAS))

        status_row = QHBoxLayout()
        status_row.addWidget(self.api_status)
        status_row.addWidget(self.ml_status)
        status_row.addWidget(self.camera_count)
        status_row.addWidget(self.tracking_status)
        # Keep the legacy standalone mosaic dialog available for its old
        # opt-in mode, but never create a second reader in mosaic-backed wall
        # mode.
        if feature_enabled() and not self.mosaic_wall_enabled:
            self.mosaic_preview_button = QPushButton("DeepStream mosaic")
            self.mosaic_preview_button.clicked.connect(
                lambda: self.camera_wall.open_mosaic_preview()
            )
            status_row.addWidget(self.mosaic_preview_button)
        status_row.addStretch(1)

        layout = QVBoxLayout()
        layout.addLayout(status_row)
        layout.addWidget(self.camera_wall, 1)
        container = QWidget()
        container.setLayout(layout)
        self.setCentralWidget(container)

        self.api = ApiClient(self.settings.api_base_url, self)
        self.api.api_health_received.connect(self._on_api_health)
        self.api.ml_health_received.connect(self._on_ml_health)
        self.api.request_failed.connect(self._on_request_failed)

        self._frame_tick_previous_ns = 0
        self._api_refresh_tick_count = 0
        refresh_log = os.getenv("CAMERA_WALL_REFRESH_DIAGNOSTICS_LOG")
        self._refresh_diagnostics_path = Path(refresh_log) if refresh_log else None
        heartbeat_log = os.getenv("CAMERA_WALL_HEARTBEAT_LOG")
        self._heartbeat_path = Path(heartbeat_log) if heartbeat_log else None
        self._heartbeat_last_ns = 0
        self._heartbeat_ticks = 0
        self._heartbeat_max_gap_ns = 0
        self.api_timer = QTimer(self)
        self.api_timer.setInterval(self.settings.refresh_interval_ms)
        self.api_timer.timeout.connect(self._refresh_api)
        self.api_timer.start()

        self.frame_timer = QTimer(self)
        self.frame_timer_interval_ms = effective_frame_refresh_interval_ms(
            self.settings.frame_refresh_interval_ms,
            self.camera_wall.preview_notify_notifier is not None,
            self.settings.notify_watchdog_interval_ms,
        )
        self.frame_timer.setInterval(self.frame_timer_interval_ms)
        self.frame_timer.timeout.connect(self._refresh_frames)
        self.frame_timer.start()

        self.api.refresh_health()

    def _refresh_api(self) -> None:
        self._api_refresh_tick_count += 1
        self.api.refresh_health()

    def _refresh_frames(self) -> None:
        tick_start = time.monotonic_ns()
        interval_ns = int(self.frame_timer.interval()) * 1_000_000
        actual_gap_ns = tick_start - self._frame_tick_previous_ns if self._frame_tick_previous_ns else None
        event_loop_lateness_ns = max(0, actual_gap_ns - interval_ns) if actual_gap_ns is not None else 0
        camera_metrics = self.camera_wall.refresh_frames()
        self._heartbeat_ticks += 1
        if self._frame_tick_previous_ns:
            self._heartbeat_max_gap_ns = max(
                self._heartbeat_max_gap_ns, tick_start - self._frame_tick_previous_ns)
        if self.mosaic_wall_enabled:
            self.camera_count.setText(self.camera_wall.mosaic_status_text())
        else:
            online, total = self.camera_wall.connection_counts()
            self.camera_count.setText(f"Camera wall: {online}/{total}")
        tick_end = time.monotonic_ns()
        if (self._heartbeat_path is not None and
                (self._heartbeat_last_ns == 0 or tick_end - self._heartbeat_last_ns >= 60_000_000_000)):
            _write_timing_row(self._heartbeat_path, {
                "type": "qt_ui_heartbeat",
                "heartbeat_monotonic_ns": tick_end,
                "event_loop_tick_count": self._heartbeat_ticks,
                "max_frame_tick_gap_ns": self._heartbeat_max_gap_ns,
                "per_camera": camera_metrics.get("cameras", {}),
                "clock_domain": "CLOCK_MONOTONIC",
            })
            self._heartbeat_last_ns = tick_end
            self._heartbeat_ticks = 0
            self._heartbeat_max_gap_ns = 0
        if self._refresh_diagnostics_path is not None:
            _write_timing_row(self._refresh_diagnostics_path, {
                "type": "ui_refresh_tick",
                "t_refresh_begin_monotonic_ns": tick_start,
                "t_refresh_end_monotonic_ns": tick_end,
                "scheduled_interval_ms": int(self.frame_timer.interval()),
                "configured_frame_refresh_interval_ms": int(self.settings.frame_refresh_interval_ms),
                "notify_watchdog_interval_ms": int(self.settings.notify_watchdog_interval_ms),
                "notification_driven": self.camera_wall.preview_notify_notifier is not None,
                "actual_tick_gap_ns": actual_gap_ns,
                "event_loop_lateness_ns": event_loop_lateness_ns,
                "timer_type": int(self.frame_timer.timerType().value),
                "total_refresh_duration_ns": tick_end - tick_start,
                "tiles_with_new_sequence": camera_metrics["tiles_with_new_sequence"],
                "tiles_unchanged": camera_metrics["tiles_unchanged"],
                "same_sequence_tile_renders": camera_metrics["same_sequence_tile_renders"],
                "same_sequence_paint_events": camera_metrics["same_sequence_paint_events"],
                "api_refresh_ticks_since_last_frame_tick": self._api_refresh_tick_count,
                "per_camera": camera_metrics["cameras"],
            })
            self._api_refresh_tick_count = 0
        self._frame_tick_previous_ns = tick_start

    def _on_api_health(self, data: dict) -> None:
        self.api_status.setText(f"API: {data.get('status', 'unknown')}")

    def _on_ml_health(self, data: dict) -> None:
        process = data.get("process_status", data.get("status", "unknown"))
        analytics = data.get("analytics_status", "unknown")
        readiness = data.get("six_camera_readiness", "unknown")
        self.ml_status.setText(f"ML: {process} | detection: {analytics} | cameras: {readiness}")

    def _on_request_failed(self, request_name: str, reason: str) -> None:
        if request_name == "api_health":
            self.api_status.setText(f"API: unavailable ({reason})")
        elif request_name == "ml_health":
            self.ml_status.setText(f"ML: unavailable ({reason})")

    def closeEvent(self, event) -> None:  # noqa: N802
        self.camera_wall.close_readers()
        super().closeEvent(event)


def main() -> None:
    app = QApplication(sys.argv)
    window = MainWindow()
    window.showMaximized()

    def request_close(_signum, _frame) -> None:
        # Keep signal handlers away from QWidget cleanup. Queue the close onto
        # Qt's GUI thread so socket notifiers/readers and fullscreen windows
        # are released through the normal closeEvent path.
        QTimer.singleShot(0, window.close)

    previous = {sig: signal.signal(sig, request_close)
                for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        exit_code = app.exec()
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
