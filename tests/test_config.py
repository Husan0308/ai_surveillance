import configparser
import io
import tarfile

import pytest
import yaml

from src.camera import CHANNELS, IDS, endpoint, settings, sources
from src.main import main, ownership
from src.pipeline import application, payload
from src.redaction import CredentialRedactor


def parse(text):
    cfg = configparser.ConfigParser(interpolation=None)
    cfg.read_string(text)
    return cfg


def test_live_config(project):
    cams = sources(project, settings(project), CredentialRedactor())
    app = parse(application(project, cams))
    assert [c.name for c in cams] == list(IDS)
    assert [c.latency for c in cams] == [20, 20, 20, 80, 80, 80]
    assert [c.surfaces for c in cams] == [4, 4, 4, 8, 4, 4]
    assert "private" not in repr(cams)
    assert CHANNELS == (101, 201, 301, 601, 501, 401)
    for i, channel in enumerate(CHANNELS):
        src = app[f"source{i}"]
        assert src["type"] == "4"
        assert src["uri"] == (
            f"rtsp://user%40local:private%3A%23pass@192.0.2.10:554/Streaming/Channels/{channel}"
        )
        assert src["camera-id"] == str(i + 1)
        assert src["select-rtp-protocol"] == "4"
        assert src["rtsp-reconnect-interval-sec"] == "10"
        assert src["rtsp-reconnect-attempts"] == "3"
        assert src["low-latency-decode"] == src["drop-on-latency"] == "1"
    assert app["streammux"]["live-source"] == "1"
    assert app["streammux"]["batch-size"] == app["primary-gie"]["batch-size"] == "6"
    assert app["tracker"]["display-tracking-id"] == "1"
    assert app["osd"]["display-bbox"] == app["osd"]["display-text"] == "1"
    assert app["tiled-display"]["columns"] == "3"
    assert app["tiled-display"]["rows"] == "2"
    assert app["sink0"]["type"] == "2"
    assert "kitti-track-output-dir" not in app["application"]
    assert not any(key.startswith(("secondary", "sink1")) for key in app)


def test_per_camera_override(project, monkeypatch):
    monkeypatch.setenv("CAM_02_RTSP_PASSWORD", "a/b?")
    cams = sources(project, settings(project), CredentialRedactor())
    assert "a%2Fb%3F@" in cams[1].uri and "a%2Fb" not in cams[2].uri


@pytest.mark.parametrize(
    "value", ["localhost", "1.2.3.4:0", "256.1.1.1", "1.2.3.4:65536", "1.2.3.4\nuri=x"]
)
def test_bad_endpoint(value):
    with pytest.raises(ValueError):
        endpoint(value)


@pytest.mark.parametrize(
    "change",
    [
        {"id": "CAM-04"},
        {"latency_ms": 0},
        {"decoder_low_latency_mode": "False"},
        {"decoder_extra_surfaces": 25},
        {"channel": 201},
        {"uri": "rtsp://user:pw@192.0.2.1:554/Streaming/Channels/101"},
        {"uri": "rtsp://192.0.2.10:554/Streaming/Channels/101\n[extra]"},
        {"channel": None},
    ],
)
def test_invalid_source(project, change):
    path = project / "config/cameras.yaml"
    data = yaml.safe_load(path.read_text())
    data["cameras"][0].update(change)
    path.write_text(yaml.safe_dump(data))
    env = settings(project)
    with pytest.raises(ValueError):
        sources(project, env, CredentialRedactor())


def test_offline_check(project, monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        pytest.fail("no external process allowed")

    monkeypatch.setattr("subprocess.Popen", forbidden)
    assert main(["check"], project) == 0
    assert not (project / ".runtime").exists()
    (project / ".env").unlink()
    assert main(["check"], project) == 1
    output = capsys.readouterr()
    assert "private" not in output.out + output.err


def test_config_archive_is_private():
    buf = io.BytesIO(payload("app-data", "infer-data"))
    with tarfile.open(fileobj=buf) as archive:
        assert archive.getnames() == ["app.txt", "infer.txt"]
        assert archive.extractfile("app.txt").read() == b"app-data"
        assert all(item.mode == 0o600 for item in archive)


def test_locks_release_on_failure(tmp_path):
    with pytest.raises(ZeroDivisionError), ownership(tmp_path):
        with pytest.raises(RuntimeError, match="already in use"), ownership(tmp_path):
            pytest.fail("second owner")
        raise ZeroDivisionError
    with ownership(tmp_path) as stop:
        assert not stop.exists()
        stop.touch()
    assert not stop.exists()


def test_missing_endpoint_blocks_startup(project):
    env = settings(project)
    del env["NVR_ENDPOINT"]
    with pytest.raises(ValueError, match="NVR_ENDPOINT"):
        sources(project, env, CredentialRedactor())


def test_forbidden_newline_in_secret(project):
    env = settings(project)
    env["SURVEILLANCE_RTSP_PASSWORD"] = "bad\npass"
    with pytest.raises(ValueError, match="credentials"):
        sources(project, env, CredentialRedactor())
