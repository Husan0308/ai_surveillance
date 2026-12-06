from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from services.shared.deployment import load_deployment


@pytest.fixture(autouse=True)
def _isolated_service_bind_environment(monkeypatch):
    # API/ML modules load their bind settings at import time. Keep tests
    # independent of a developer's shell or another test's remote-bind setup.
    monkeypatch.setenv("API_HOST", "127.0.0.1")
    monkeypatch.setenv("ML_HOST", "127.0.0.1")
    monkeypatch.delenv("SURVEILLANCE_API_TOKEN", raising=False)


def test_deployment_defaults_and_derived_overrides(monkeypatch):
    for key in ("API_HOST", "API_PORT", "ML_HOST", "ML_PORT", "ML_SERVICE_URL",
                "FRONTEND_API_BASE_URL", "SURVEILLANCE_API_TOKEN"):
        monkeypatch.delenv(key, raising=False)
    config = load_deployment()
    assert (config.api_port, config.ml_port) == (8100, 8101)
    assert config.api_host == config.ml_host == "127.0.0.1"
    monkeypatch.setenv("API_PORT", "18100")
    monkeypatch.setenv("ML_PORT", "18101")
    config = load_deployment()
    assert config.ml_service_url == "http://127.0.0.1:18101"
    assert config.frontend_api_base_url == "http://127.0.0.1:18100"
    monkeypatch.setenv("FRONTEND_API_BASE_URL", "https://example.org/surveillance/")
    assert load_deployment().frontend_api_base_url == "https://example.org/surveillance"


def test_remote_bind_requires_strong_token_and_propagates_only_when_configured(monkeypatch):
    monkeypatch.setenv("API_HOST", "0.0.0.0")
    monkeypatch.setenv("ML_HOST", "127.0.0.1")
    monkeypatch.delenv("SURVEILLANCE_API_TOKEN", raising=False)
    with pytest.raises(ValueError, match="SURVEILLANCE_API_TOKEN"):
        load_deployment()
    token = "t" * 40
    monkeypatch.setenv("SURVEILLANCE_API_TOKEN", token)
    deployment = load_deployment()
    assert deployment.environment()["SURVEILLANCE_API_TOKEN"] == token


@pytest.mark.parametrize("value", ["0", "65536", "bad"])
def test_invalid_port_fails_closed(monkeypatch, value):
    monkeypatch.setenv("API_PORT", value)
    with pytest.raises(ValueError):
        load_deployment()


def test_ml_camera_only_health_and_no_historical_identity(tmp_path, monkeypatch):
    from services.camera_v11.monitoring_telemetry_ipc_v1 import MonitoringTelemetryWriter, MonitoringTelemetryReader, offline_snapshot
    import services.ml_service.app.main as ml
    monkeypatch.setenv("SURVEILLANCE_ANALYTICS_ENABLED", "0")
    path = tmp_path / "monitor.json"
    payload = offline_snapshot()
    payload["runtime"]["status"] = "live"
    for row in payload["cameras"]:
        row["online"] = True
    MonitoringTelemetryWriter(path).publish(payload)
    monkeypatch.setattr(ml, "telemetry", MonitoringTelemetryReader(path))
    with TestClient(ml.app) as client:
        assert client.get("/health").json()["status"] == "ok"
        assert client.get("/api/v1/room-pair/identity").status_code == 404
        assert client.get("/cameras").status_code == 404
        assert client.get("/api/v1/monitoring/snapshot").status_code == 404
        assert client.get("/api/v1/tracked-objects").status_code == 404
        payload["cameras"][0]["online"] = False
        MonitoringTelemetryWriter(path).publish(payload)
        health = client.get("/health").json()
        assert health["status"] == "ok"
        assert health["process_status"] == "running"
        assert health["six_camera_readiness"] == "not_ready"
        assert health["online_camera_count"] == 5


def test_api_health_does_not_claim_ok_when_ml_disappears():
    import services.api_service.app.main as api
    from services.api_service.app.ml_client import MLServiceUnavailable
    class Client:
        async def health(self):
            raise MLServiceUnavailable("offline")
    with TestClient(api.app) as client:
        client.app.state.ml_client = Client()
        health = client.get("/health").json()
        assert health == {
            "service": "api_service", "status": "ok", "process_status": "running",
            "ml_accessible": False, "ml_status": "unavailable",
            "analytics_status": "unavailable", "six_camera_readiness": "unknown"}


def test_camera_wall_has_no_video_network_fallback_and_overlay_uses_frame(monkeypatch, tmp_path):
    from PySide6.QtWidgets import QApplication
    from PySide6.QtGui import QImage
    from services.frontend.app.camera_wall import CameraTile
    app = QApplication.instance() or QApplication([])
    monkeypatch.setenv("FRONTEND_USE_V11_SHARED_MEMORY", "0")
    monkeypatch.setenv("V11_UI_PREVIEW_PATH_CAM02", str(tmp_path / "missing.bin"))
    tile = CameraTile("CAM-02")
    try:
        assert tile.preview_reader is not None and tile.reader is None
        tile._draw_frame(QImage(16, 16, QImage.Format.Format_RGB32))
        assert not tile.is_connected()
    finally:
        tile.close_reader()
        tile.close()
