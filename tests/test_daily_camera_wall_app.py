from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QWidget

from services.frontend.app import api_client as api_client_module
from services.frontend.app import main as main_module
from services.frontend.app.config import FrontendSettings


def _app():
    return QApplication.instance() or QApplication([])


def test_daily_window_keeps_six_camera_wall_without_global_identity_panel(monkeypatch):
    _app()

    class Signal:
        def connect(self, callback):
            self.callback = callback

    class Wall(QWidget):
        def __init__(self, **_kwargs):
            super().__init__()
            self.preview_notify_notifier = None
            self.camera_ids = []
            self.closed = False

        def set_cameras(self, camera_ids):
            self.camera_ids = list(camera_ids)

        def close_readers(self):
            self.closed = True

        def connection_counts(self):
            return 0, 6

        def refresh_frames(self):
            return {
                "tiles_with_new_sequence": 0,
                "tiles_unchanged": 6,
                "same_sequence_tile_renders": 0,
                "same_sequence_paint_events": 0,
                "cameras": {},
            }

    class Api:
        def __init__(self, _base_url, _parent):
            self.api_health_received = Signal()
            self.ml_health_received = Signal()
            self.request_failed = Signal()
            self.refreshes = 0

        def refresh_health(self):
            self.refreshes += 1

    settings = FrontendSettings(
        api_base_url="http://127.0.0.1:8000",
        refresh_interval_ms=1000,
        frame_refresh_interval_ms=16,
        notify_watchdog_interval_ms=100,
    )
    monkeypatch.setattr(main_module, "load_settings", lambda: settings)
    monkeypatch.setattr(main_module, "CameraWall", Wall)
    monkeypatch.setattr(main_module, "ApiClient", Api)
    monkeypatch.setattr(main_module, "wall_feature_enabled", lambda: False)
    monkeypatch.setattr(main_module, "feature_enabled", lambda: False)

    window = main_module.MainWindow()
    try:
        assert window.camera_wall.camera_ids == [f"CAM-{index:02d}" for index in range(1, 7)]
        assert not hasattr(window, "room_pair_panel")
        assert window.tracking_status.text() == "Track IDs: local NvDCF"
        assert window.api.refreshes == 1
    finally:
        window.api_timer.stop()
        window.frame_timer.stop()
        window.close()
        _app().processEvents()
        assert window.camera_wall.closed


def test_daily_api_client_polls_only_service_health(monkeypatch):
    _app()
    client = api_client_module.ApiClient("http://127.0.0.1:8000")
    requested = []
    monkeypatch.setattr(client, "_get", lambda name, path: requested.append((name, path)))

    client.refresh_health()

    assert requested == [
        ("api_health", "/health"),
        ("ml_health", "/api/v1/ml/health"),
    ]
    assert not hasattr(client, "room_pair_received")
    assert not hasattr(client, "acceptance_candidates_received")
