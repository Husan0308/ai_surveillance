import configparser

import pytest

from src.camera import settings, sources
from src.health import FpsGuard
from src.metadata import verify_tracks
from src.pipeline import application
from src.redaction import CredentialRedactor

ROW = "person 0 0.0 0 0.0 100 50 140 165 0 0 0 0 0 0 0 0.95\n"


def test_replay_is_isolated_and_uses_the_live_detector_and_tracker(project):
    cameras = sources(project, settings(project), CredentialRedactor())
    live = configparser.ConfigParser(interpolation=None)
    replay = configparser.ConfigParser(interpolation=None)
    live.read_string(application(project, cameras))
    text = application(project, None)
    replay.read_string(text)
    assert replay["tracker"] == live["tracker"]
    assert replay["primary-gie"] == live["primary-gie"]
    assert replay["tracker"]["ll-config-file"].endswith("/config_tracker_NvDCF_perf.yml")
    assert replay["tracker"]["tracker-width"] == "960"
    assert replay["tracker"]["tracker-height"] == "544"
    assert replay["application"]["kitti-track-output-dir"] == "/tracks"
    assert replay["sink0"]["type"] == "1"
    assert replay["streammux"]["live-source"] == "0"
    assert "rtsp" not in text and "private" not in text
    assert text.count("file:///input.mp4") == 6


def test_track_ids_are_scoped_by_source(tmp_path):
    for i in range(6):
        for frame in range(3):
            (tmp_path / f"00_{i:03}_{frame:06}.txt").write_text(ROW)
    verify_tracks(tmp_path)
    # The same ID in the other five streams must not conceal a lost track.
    (tmp_path / "00_003_000002.txt").write_text(ROW.replace("person 0", "person 1"))
    with pytest.raises(RuntimeError, match="CAM-04"):
        verify_tracks(tmp_path)


def test_repeated_row_not_three_frames(tmp_path):
    (tmp_path / "00_000_000001.txt").write_text(ROW * 3)
    with pytest.raises(RuntimeError, match="CAM-01"):
        verify_tracks(tmp_path)


@pytest.mark.parametrize(
    "value",
    [
        "bag 1 0 0 0 1 1 10 10",
        "person 2",
        "person -1 0 0 0 1 1 10 10",
        "person 18446744073709551615 0 0 0 1 1 10 10",
        "person 1 0 0 0 1 1 nan 10",
        "person 1 0 0 0 10 1 10 10",
        "person 1 0 0 0 1 10 10 1",
    ],
)
def test_bad_track_row(tmp_path, value):
    (tmp_path / "00_000_000001.txt").write_text(value)
    with pytest.raises(ValueError):
        verify_tracks(tmp_path)


def perf(fps=20, count=6):
    return "**PERF: " + "\t".join([f"{fps:.2f} (19.98)"] * count)


def test_liveness():
    guard = FpsGuard(0)
    guard.feed(perf(), 1)
    guard.feed(perf(20, 5), 3)
    assert not guard.ready
    guard.feed(perf(), 6)
    assert guard.ready
    guard.check(20)
    with pytest.raises(RuntimeError, match="fresh"):
        guard.check(22)


@pytest.mark.parametrize(
    "line", [perf(4), perf(0), perf(20, 7), perf(20, 5), "**PERF: FPS 0 (Avg)", "junk"]
)
def test_partial_or_unhealthy_reports_do_not_pass_startup(line):
    guard = FpsGuard(0)
    guard.feed(line, 110)
    guard.feed(line, 115)
    assert not guard.ready
    with pytest.raises(RuntimeError, match="startup"):
        guard.check(120)


def test_stalled_camera():
    guard = FpsGuard(0)
    guard.feed(perf(), 1)
    guard.feed(perf(), 6)
    with pytest.raises(RuntimeError, match="below"):
        guard.feed(perf().replace("20.00", "0.00", 1), 11)
