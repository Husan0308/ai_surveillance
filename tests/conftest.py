import os
import shutil
from pathlib import Path

import pytest

from src.main import ROOT


@pytest.fixture
def project(tmp_path: Path, monkeypatch) -> Path:
    for key in list(os.environ):
        if "RTSP_" in key or key in ("NVR_ENDPOINT", "PEOPLENET_ENGINE_SHA256"):
            monkeypatch.delenv(key)
    shutil.copytree(ROOT / "config", tmp_path / "config")
    models = tmp_path / "models"
    models.mkdir()
    shutil.copyfile(ROOT / "models/labels.txt", models / "labels.txt")
    (models / "peoplenet.onnx").write_bytes(b"unit-test-model")
    (tmp_path / ".env").write_text(
        "SURVEILLANCE_RTSP_USERNAME=user@local\n"
        "SURVEILLANCE_RTSP_PASSWORD='private:#pass'\n"
        "NVR_ENDPOINT=192.0.2.10:554\n"
    )
    return tmp_path
