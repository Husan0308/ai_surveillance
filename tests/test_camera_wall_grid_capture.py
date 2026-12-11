"""Synthetic, offscreen Qt checks; no API, IPC producer, GPU or cameras."""
import threading
import time
from types import SimpleNamespace

import pytest
from PySide6.QtGui import QColor, QImage, QPainter, QPixmap
from PySide6.QtWidgets import QApplication, QVBoxLayout, QWidget

from scripts import validate_production_wall as capture
from src.ipc.mosaic_preview_ipc_v1 import MOSAIC_CAMERA_IDS
from src.ui.camera_wall import CameraWall
from src.ui import mosaic_preview


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def grid(app, monkeypatch, tmp_path):
    readers = []

    class Reader:
        def __init__(self, *args):
            readers.append(self)
        def start(self): pass
        def stop(self): pass
        def join(self, **kwargs): pass
        def is_alive(self): return False

    monkeypatch.setattr(mosaic_preview, "_MosaicReaderThread", Reader)
    class ActiveTestWindow(QWidget):
        def isActiveWindow(self):  # noqa: N802 - Qt virtual method spelling
            return True

        def isMaximized(self):  # noqa: N802 - headless Qt has no window manager
            return True

    window = ActiveTestWindow()
    window.setWindowTitle("Synthetic CPU grid capture test")
    monkeypatch.setenv("V11_UI_FULLSCREEN_REQUEST_PATH", str(tmp_path / "fullscreen-request"))
    wall = CameraWall(mosaic_backed_preview=True,
                      mosaic_preview_path=str(tmp_path / "unused-slot"))

    class TelemetryReader:
        def __init__(self):
            self.states = {camera_id: "ONLINE" for camera_id in MOSAIC_CAMERA_IDS}

        def read(self):
            return {
                "telemetry_status": "fresh",
                "cameras": [
                    {"camera_id": camera_id,
                     "online": self.states[camera_id] == "ONLINE",
                     "current_state": self.states[camera_id]}
                    for camera_id in MOSAIC_CAMERA_IDS
                ],
            }

    wall.mosaic_telemetry_reader = TelemetryReader()
    wall.mosaic_telemetry_read_at = 0.0
    window.camera_wall = wall
    layout = QVBoxLayout(window)
    layout.addWidget(wall)
    wall.set_cameras(list(MOSAIC_CAMERA_IDS))
    window.showMaximized()
    window.activateWindow()
    app.processEvents()
    colors = [QColor(name) for name in ("red", "green", "blue", "cyan", "magenta", "yellow")]

    def publish(sequence=7, colors_override=None):
        frame_colors = colors if colors_override is None else colors_override
        image = QImage(1920, 720, QImage.Format.Format_RGB32)
        painter = QPainter(image)
        for index, color in enumerate(frame_colors):
            row, col = divmod(index, 3)
            painter.fillRect(col * 640, row * 360, 640, 360, color)
            if index == 4 and colors_override is None:
                # Give CAM-05 visible spatial variation as well as a unique
                # base color so the screenshot sampler exercises real pixels
                # across the tile instead of a single uniform sample value.
                painter.fillRect(col * 640 + 32, row * 360 + 32, 128, 96, QColor("orange"))
        painter.end()
        wall.mosaic_mailbox.replace(mosaic_preview.MosaicPreviewFrame(image, time.monotonic()), sequence)
        wall.refresh_frames()
        app.processEvents()

    grabs = []
    def grab_window(window_id):
        assert window_id == int(window.windowHandle().winId())
        assert all(t.fullscreen_dialog is None or not t.fullscreen_dialog.isVisible()
                   for t in wall.tiles.values())
        assert capture.fresh_grid_frames(window, time.monotonic()) is not None
        grabs.append(window_id)
        return window.grab()  # CPU widget rendering, explicitly not desktop evidence.

    state = SimpleNamespace(window=window, wall=wall, app=app, publish=publish,
                            colors=colors, grabs=grabs,
                            screen=SimpleNamespace(grabWindow=grab_window), readers=readers)
    yield state
    wall.close_readers()
    window.close()
    app.processEvents()


def test_individual_source_health_hides_only_affected_mosaic_tile(grid):
    grid.publish(sequence=7)
    assert all(tile.current_image is not None for tile in grid.wall.tiles.values())

    grid.wall.mosaic_telemetry_reader.states["CAM-02"] = "RECONNECTING"
    grid.wall.mosaic_telemetry_read_at = 0.0
    grid.publish(sequence=8)
    assert grid.wall.tiles["CAM-02"].current_image is None
    assert grid.wall.tiles["CAM-02"].status.text() == "RECONNECTING"
    assert "RECONNECTING" in grid.wall.tiles["CAM-02"].video.text()
    assert grid.wall.tiles["CAM-01"].current_image is not None
    assert grid.wall.tiles["CAM-03"].current_image is not None

    # A fresh mosaic may still contain a cached tile from the NVR/tiler. It is
    # refused until the source is healthy again, and the old crop is not shown.
    grid.wall.tiles["CAM-02"].set_mosaic_frame(
        QImage(640, 360, QImage.Format.Format_RGB32), 9, time.monotonic()
    )
    assert grid.wall.tiles["CAM-02"].current_image is None

    grid.wall.mosaic_telemetry_reader.states["CAM-02"] = "ONLINE"
    grid.wall.mosaic_telemetry_read_at = 0.0
    grid.publish(sequence=10)
    assert grid.wall.tiles["CAM-02"].current_image is not None
    assert grid.wall.tiles["CAM-02"].status.text() == "MOSAIC VIEW"


def _fullscreen_identity_was_painted(label, identity):
    identity_fields = (
        "camera_id", "source_id", "sequence", "source_frame_sequence", "pts_ns",
        "source_frame_num", "selection_generation", "source_identity_stage",
        "identity_correlation", "width", "height",
    )
    return any(
        all(row.get(key) == identity.get(key) for key in identity_fields)
        for row in label.presented_history
    )


def test_no_capture_before_all_six_cards_have_frames(grid, tmp_path):
    path = tmp_path / "wall.png"
    assert capture.capture_grid_screenshot(grid.window, path, screen=grid.screen) is None
    grid.publish()
    grid.wall.tiles["CAM-06"].current_image = None
    assert capture.capture_grid_screenshot(grid.window, path, screen=grid.screen) is None
    assert not grid.grabs and not path.exists()


def test_mosaic_readiness_does_not_claim_individual_rtsp_connectivity(grid):
    grid.publish()
    assert all(not tile.is_connected() for tile in grid.wall.tiles.values())
    rows = capture.fresh_grid_frames(grid.window, time.monotonic())
    assert tuple(rows) == MOSAIC_CAMERA_IDS
    assert all(row["sequence"] == 7 for row in rows.values())


def test_cam05_pixel_provenance_samples_owned_tile_with_exact_sequence_and_geometry():
    from PySide6.QtCore import QRect

    image = QImage(640, 360, QImage.Format.Format_RGB32)
    image.fill(QColor("green"))
    evidence = capture._pixel_sample_evidence(
        image, camera_id="CAM-05", stage="qt_owned_tile_image",
        publication_sequence=100, observed_monotonic_ns=123456,
        tile_rect_value=(640, 360, 640, 360),
    )

    assert evidence["status"] == "SAMPLED"
    assert evidence["camera_id"] == "CAM-05"
    assert evidence["source_id"] == 4
    assert evidence["publication_sequence"] == 100
    assert evidence["dimensions"] == [640, 360]
    assert evidence["tile_rect"] == [640, 360, 640, 360]
    assert evidence["sample_count"] == 64
    # Qt's CSS "green" is #008000, not full-intensity #00ff00.
    assert evidence["unmasked_mean_luma"] == pytest.approx(91.5456, abs=0.02)
    assert evidence["unmasked_fraction_luma_above_8"] == 1.0
    assert evidence["source_frame_identity"] == "JOIN_NATIVE_BY_PUBLICATION_SEQUENCE"
    assert evidence["overlay_mask"] == "NATIVE_RECTANGLE_MASK_JOIN_REQUIRED"
    assert len(evidence["sample_fingerprint_sha256"]) == 64
    assert all(0 < point["x"] < 640 and 0 < point["y"] < 360
               for point in evidence["sample_points"])


def test_cam05_pixel_provenance_preserves_black_as_measurement_not_verdict():
    from PySide6.QtCore import QRect

    black = QImage(640, 360, QImage.Format.Format_RGB32)
    black.fill(QColor("black"))
    evidence = capture._pixel_sample_evidence(
        black, camera_id="CAM-05", stage="host_ipc_tile_crop",
        publication_sequence=200, observed_monotonic_ns=456789,
        sample_rect=QRect(0, 0, 640, 360),
    )
    assert evidence["status"] == "SAMPLED"
    assert evidence["unmasked_mean_luma"] == 0
    assert evidence["unmasked_luma_stddev"] == 0
    assert evidence["unmasked_fraction_luma_above_8"] == 0
    assert len({tuple(point["rgb"]) for point in evidence["sample_points"]}) == 1


def test_qt_pixel_sampling_uses_actual_fitted_video_rect_only():
    from PySide6.QtCore import QRect

    widget = QImage(800, 500, QImage.Format.Format_RGB32)
    widget.fill(QColor("black"))
    fitted = QRect(20, 25, 760, 427)
    painter = QPainter(widget)
    painter.fillRect(fitted, QColor("lime"))
    painter.end()
    evidence = capture._pixel_sample_evidence(
        widget, camera_id="CAM-05", stage="qt_painted_widget",
        publication_sequence=400, observed_monotonic_ns=77,
        sample_rect=fitted,
    )
    assert evidence["status"] == "SAMPLED"
    assert evidence["sample_rect"] == [20, 25, 760, 427]
    assert all(20 <= point["x"] < 780 and 25 <= point["y"] < 452
               for point in evidence["sample_points"])
    assert evidence["unmasked_fraction_luma_above_8"] == 1.0


def test_qt_pixel_sampling_fails_closed_when_fitted_video_rect_is_unknown():
    widget = QImage(800, 500, QImage.Format.Format_RGB32)
    widget.fill(QColor("lime"))
    evidence = capture._pixel_sample_evidence(
        widget, camera_id="CAM-05", stage="qt_painted_widget",
        publication_sequence=500, observed_monotonic_ns=88,
    )
    assert evidence == {
        "status": "UNAVAILABLE", "reason": "DISPLAYED_RECT_UNAVAILABLE"
    }


def test_verifier_sequence_log_is_exclusive_and_private(tmp_path):
    path = tmp_path / "sequence.jsonl"
    with capture._open_private_sequence_log(path) as log:
        log.write('{"event":"fixture"}\n')
    assert path.read_text() == '{"event":"fixture"}\n'
    assert path.stat().st_mode & 0o777 == 0o600
    with pytest.raises(FileExistsError):
        capture._open_private_sequence_log(path)

    link = tmp_path / "sequence-link.jsonl"
    link.symlink_to(path)
    with pytest.raises(OSError):
        capture._open_private_sequence_log(link)


@pytest.mark.parametrize(
    ("current", "target", "expected"),
    [(99, 100, "WAIT"), (100, 100, "MATCH"), (101, 100, "SKIPPED"),
     (0, 0, "INVALID"), (-1, 100, "INVALID")],
)
def test_pixel_provenance_never_correlates_a_nearby_sequence(current, target, expected):
    assert capture.pixel_provenance_sequence_state(current, target) == expected


def test_cam05_pixel_provenance_localizes_downstream_blackening_without_overclaim(grid):
    from PySide6.QtCore import QRect

    source_mosaic = QImage(1920, 720, QImage.Format.Format_RGB32)
    source_mosaic.fill(QColor("navy"))
    source_rect = capture.tile_rect(4)
    painter = QPainter(source_mosaic)
    painter.fillRect(QRect(*source_rect), QColor("lime"))
    painter.end()
    nonblack = source_mosaic.copy(*source_rect)
    black = QImage(640, 360, QImage.Format.Format_RGB32)
    black.fill(QColor("black"))

    upstream = capture._pixel_sample_evidence(
        nonblack, camera_id="CAM-05", stage="post_tiler_osd_bgrx",
        publication_sequence=300, observed_monotonic_ns=1,
        tile_rect_value=source_rect,
    )
    ipc = capture._pixel_sample_evidence(
        black, camera_id="CAM-05", stage="host_ipc_tile_crop",
        publication_sequence=300, observed_monotonic_ns=2,
        tile_rect_value=source_rect,
    )
    qt = capture._pixel_sample_evidence(
        black, camera_id="CAM-05", stage="qt_owned_tile_image",
        publication_sequence=300, observed_monotonic_ns=3,
        tile_rect_value=source_rect,
    )

    assert source_rect == (640, 360, 640, 360)
    assert upstream["publication_sequence"] == ipc["publication_sequence"] == qt["publication_sequence"]
    assert upstream["unmasked_fraction_luma_above_8"] == 1.0
    assert ipc["unmasked_fraction_luma_above_8"] == 0.0
    assert qt["sample_fingerprint_sha256"] == ipc["sample_fingerprint_sha256"]
    # These synthetic stage readings localize the change after the native
    # sample and before host IPC, but remain measurements rather than verdicts.
    assert all(row["source_frame_identity"] == "JOIN_NATIVE_BY_PUBLICATION_SEQUENCE"
               for row in (upstream, ipc, qt))


def test_cam05_pixel_provenance_sampling_budget_is_fixed_and_bounded():
    assert capture.PIXEL_PROVENANCE_SEQUENCE_INTERVAL == 100
    assert capture.PIXEL_PROVENANCE_MAX_SAMPLES == 12
    assert len(capture.PIXEL_PROVENANCE_POINTS) == 64
    assert all(0.25 < x < 0.96 and 0.27 < y < 0.90
               for x, y in capture.PIXEL_PROVENANCE_POINTS)


def test_fullscreen_preflight_recognizes_all_six_ordered_camera_source_ids(grid, tmp_path):
    output_dir = tmp_path / "fullscreen-private"
    output_dir.mkdir(mode=0o700)
    output_dir.chmod(0o700)
    output = output_dir / "sequence.jsonl"
    window = SimpleNamespace(camera_wall=grid.wall, isVisible=lambda: True)

    assert capture.fullscreen_preflight_error(window, str(output)) is None

    grid.wall.tiles = dict(reversed(list(grid.wall.tiles.items())))
    assert capture.fullscreen_preflight_error(window, str(output)) == "CAMERA_IDS_INVALID"


def test_fullscreen_preflight_rejects_missing_or_nonprivate_output(grid, tmp_path):
    window = SimpleNamespace(camera_wall=grid.wall, isVisible=lambda: True)
    assert capture.fullscreen_preflight_error(window, None) == "OUTPUT_PATH_MISSING"

    output_dir = tmp_path / "public-output"
    output_dir.mkdir(mode=0o755)
    output_dir.chmod(0o755)
    assert capture.fullscreen_preflight_error(
        window, str(output_dir / "sequence.jsonl")
    ) == "OUTPUT_PATH_NOT_PRIVATE"


def test_preflight_only_starts_and_closes_the_verifier_window(grid, tmp_path, monkeypatch, capsys):
    output_dir = tmp_path / "fullscreen-preflight"
    output_dir.mkdir(mode=0o700)
    output_dir.chmod(0o700)
    monkeypatch.setenv("V11_UI_FULLSCREEN_SEQUENCE_OUTPUT",
                       str(output_dir / "sequence.jsonl"))
    class PreflightWindow:
        camera_wall = grid.wall
        visible = False

        def showMaximized(self):
            self.visible = True

        def isVisible(self):
            return self.visible

        def close(self):
            self.visible = False
            self.camera_wall.mosaic_reader_thread = None

    monkeypatch.setattr(capture, "MainWindow", PreflightWindow)

    assert capture._preflight_only(grid.app) == 0
    result = capsys.readouterr()
    expected = "FULLSCREEN_VERIFIER_PREFLIGHT_PASS camera_source_ids=" + ",".join(
        f"{camera_id}:{source_id}"
        for source_id, camera_id in enumerate(MOSAIC_CAMERA_IDS)
    )
    assert expected in result.out


@pytest.mark.parametrize("problem", ["stale_card", "different_sequence", "stale_mosaic", "wrong_grid"])
def test_stale_or_inconsistent_cards_never_trigger_grab(grid, tmp_path, problem):
    grid.publish()
    tile = grid.wall.tiles["CAM-05"]
    if problem == "stale_card":
        tile.last_frame_mono -= 2
    elif problem == "different_sequence":
        tile.last_version -= 1
    elif problem == "stale_mosaic":
        old = grid.wall.mosaic_last_frame
        grid.wall.mosaic_last_frame = mosaic_preview.MosaicPreviewFrame(old.image, time.monotonic() - 2)
    else:
        grid.wall.grid.removeWidget(tile)
        grid.wall.grid.addWidget(tile, 0, 0)
    path = tmp_path / "wall.png"
    assert capture.capture_grid_screenshot(grid.window, path, screen=grid.screen) is None
    assert not grid.grabs and not path.exists()


def test_grid_capture_never_closes_fullscreen_as_a_side_effect(grid, tmp_path):
    grid.publish()
    tile = grid.wall.tiles["CAM-04"]
    tile._open_fullscreen()
    grid.app.processEvents()
    assert tile.fullscreen_dialog.isVisible()
    assert tile.fullscreen_reader is not None
    path = tmp_path / "wall.png"
    assert capture.capture_grid_screenshot(grid.window, path, screen=grid.screen) is None
    assert path.exists() is False
    assert tile.fullscreen_dialog.isVisible()
    tile.fullscreen_dialog.close()  # The verifier owns this transition.
    assert not tile.fullscreen_dialog.isVisible()
    grid.app.processEvents()
    result = capture.capture_grid_screenshot(grid.window, path, screen=grid.screen)
    assert result is not None
    assert result["view"] == "main_3x2_grid"
    assert tuple(result["cameras"]) == MOSAIC_CAMERA_IDS
    pixel_evidence = {
        camera_id: row["qt_video_pixel_evidence"]
        for camera_id, row in result["cameras"].items()
    }
    assert all(row["status"] == "sampled" for row in pixel_evidence.values())
    assert pixel_evidence["CAM-05"]["mapped_source_id"] == 4
    assert pixel_evidence["CAM-05"]["mean_luma_0_255"] > 0
    assert pixel_evidence["CAM-05"]["distinct_sampled_rgb_values"] > 1
    assert len(grid.readers) == 1 and grid.grabs == [int(grid.window.winId())]
    image = QImage(str(path))
    assert not image.isNull()
    for index, card in enumerate(grid.wall.tiles.values()):
        point = card.video.mapTo(grid.window, card.video.rect().center())
        assert image.pixelColor(point) == grid.colors[index]
    assert path.stat().st_mode & 0o777 == 0o600
    assert result["capture_kind"] == "x11_window"


def test_hidden_card_is_rejected_but_qt_capture_targets_inactive_camera_wall(grid, tmp_path, monkeypatch):
    grid.publish()
    tile = grid.wall.tiles["CAM-02"]
    tile.hide()
    assert capture.capture_grid_screenshot(grid.window, tmp_path / "hidden.png", screen=grid.screen) is None
    tile.show()
    grid.app.processEvents()
    monkeypatch.setattr(grid.window, "isActiveWindow", lambda: False)
    result = capture.capture_grid_screenshot(grid.window, tmp_path / "inactive.png")
    assert result is not None
    assert result["capture_kind"] == "qt_widget"
    assert not grid.grabs


def test_empty_screen_capture_fails_without_creating_evidence(grid, tmp_path):
    grid.publish()
    screen = SimpleNamespace(grabWindow=lambda window_id: QPixmap())
    with pytest.raises(RuntimeError, match="target X11 window capture failed"):
        capture.capture_grid_screenshot(grid.window, tmp_path / "null.png", screen=screen)
    assert not (tmp_path / "null.png").exists()


def test_card_becoming_stale_during_screen_grab_discards_screenshot(grid, tmp_path):
    grid.publish()
    def delayed_grab(window_id):
        image = grid.window.grab()
        grid.wall.tiles["CAM-06"].last_frame_mono -= 2
        return image
    path = tmp_path / "stale.png"
    assert capture.capture_grid_screenshot(
        grid.window, path, screen=SimpleNamespace(grabWindow=delayed_grab)) is None
    assert not path.exists()


def test_existing_screenshot_is_preserved(grid, tmp_path):
    grid.publish()
    path = tmp_path / "wall.png"
    path.write_bytes(b"preserve existing evidence")
    with pytest.raises(FileExistsError):
        capture.capture_grid_screenshot(grid.window, path, screen=grid.screen)
    assert path.read_bytes() == b"preserve existing evidence"


def test_capture_rejects_worker_thread(grid, tmp_path):
    errors = []
    def worker():
        try:
            capture.capture_grid_screenshot(grid.window, tmp_path / "wrong-thread.png", screen=grid.screen)
        except RuntimeError as exc:
            errors.append(str(exc))
    thread = threading.Thread(target=worker)
    thread.start()
    thread.join(timeout=1)
    assert not thread.is_alive()
    assert errors == ["grid capture must run on the GUI thread"]
    assert not grid.grabs


def test_default_capture_is_the_requested_qt_widget_not_the_foreground_window(grid, tmp_path):
    grid.publish()
    path = tmp_path / "widget.png"
    result = capture.capture_grid_screenshot(grid.window, path)
    assert result is not None
    assert result["capture_kind"] == "qt_widget"
    image = QImage(str(path))
    assert not image.isNull()
    for index, tile in enumerate(grid.wall.tiles.values()):
        point = tile.video.mapTo(grid.window, tile.video.rect().center())
        assert image.pixelColor(point) == grid.colors[index]
    assert result["cameras"]["CAM-05"]["qt_video_pixel_evidence"]["mapped_source_id"] == 4


def test_qt_capture_reports_black_cam05_pixels_without_calling_them_missing_video(grid, tmp_path):
    colors = list(grid.colors)
    colors[4] = QColor("black")
    grid.publish(sequence=8, colors_override=colors)
    path = tmp_path / "black-cam05.png"
    result = capture.capture_grid_screenshot(grid.window, path)
    assert result is not None
    evidence = result["cameras"]["CAM-05"]["qt_video_pixel_evidence"]
    assert evidence["status"] == "sampled"
    assert evidence["mapped_source_id"] == 4
    assert evidence["mean_luma_0_255"] == 0, evidence
    assert evidence["fraction_luma_above_8"] == 0
    assert evidence["distinct_sampled_rgb_values"] == 1
    assert "not a video-failure verdict" in evidence["interpretation"]


def test_x11_capture_rejects_pixels_from_another_foreground_window(grid, tmp_path):
    grid.publish()
    other = QPixmap(grid.window.size())
    other.fill(QColor("black"))
    path = tmp_path / "wrong-window.png"
    with pytest.raises(RuntimeError, match="do not match the target Camera Wall"):
        capture.capture_grid_screenshot(
            grid.window, path,
            screen=SimpleNamespace(grabWindow=lambda _window_id: other),
        )
    assert not path.exists()


def test_fullscreen_label_acknowledges_distinct_painted_frames(
        grid, wait_for_qt_paint_ack):
    grid.publish()
    tile = grid.wall.tiles["CAM-03"]
    assert tile._open_fullscreen()
    label = tile.fullscreen_video
    first = QPixmap(1920, 1080)
    first.fill(QColor("red"))
    first_identity = {
        "camera_id": "CAM-03", "source_id": 2, "sequence": 1,
        "source_frame_sequence": 1, "pts_ns": 100, "source_frame_num": 10,
        "selection_generation": 3,
        "source_identity_stage": "post_tracker_pre_tiler",
        "identity_correlation": "gst_buffer_pts_exact", "width": 1920, "height": 1080,
    }
    label.set_video_frame(first, first_identity)
    assert wait_for_qt_paint_ack(
        label, lambda: _fullscreen_identity_was_painted(label, first_identity)
    )
    second = QPixmap(1920, 1080)
    second.fill(QColor("blue"))
    second_identity = {
        "camera_id": "CAM-03", "source_id": 2, "sequence": 2,
        "source_frame_sequence": 2, "pts_ns": 200, "source_frame_num": 11,
        "selection_generation": 3,
        "source_identity_stage": "post_tracker_pre_tiler",
        "identity_correlation": "gst_buffer_pts_exact", "width": 1920, "height": 1080,
    }
    label.set_video_frame(second, second_identity)
    assert wait_for_qt_paint_ack(
        label, lambda: _fullscreen_identity_was_painted(label, second_identity)
    )
    assert [row["sequence"] for row in label.presented_history] == [1, 2]
    assert [row["selection_generation"] for row in label.presented_history] == [3, 3]
    assert label.presented_history[0]["pts_ns"] < label.presented_history[1]["pts_ns"]
    tile.fullscreen_dialog.close()


def test_failed_fullscreen_request_is_reported_and_does_not_open_dialog(grid, monkeypatch):
    grid.publish()
    tile = grid.wall.tiles["CAM-02"]
    monkeypatch.setattr(
        "src.ui.camera_wall._set_fullscreen_preview_request",
        lambda *_args, **_kwargs: False,
    )
    assert tile._open_fullscreen() is False
    assert tile.fullscreen_request_error == "fullscreen_request_write_failed"
    assert tile.fullscreen_dialog is not None and not tile.fullscreen_dialog.isVisible()
    assert tile.fullscreen_reader is None


def test_pre_request_fullscreen_slot_frame_is_rejected(grid, monkeypatch):
    from src.ui import camera_wall as camera_wall_module

    tile = grid.wall.tiles["CAM-01"]
    tile.current_image = QImage(640, 360, QImage.Format.Format_RGB32)

    class Image:
        Format = SimpleNamespace(Format_RGB32=object())
        def __init__(self, *_args): pass
        def isNull(self): return False

    def frame(sequence, timestamp_ns):
        snapshot = {
            "camera_id": "CAM-01", "source_id": 0, "pts_ns": sequence * 100,
            "frame_num": sequence, "source_frame_num": sequence, "objects": [],
            "source_frame_sequence": sequence,
                "selection_generation": 1,
            "source_identity_stage": "post_tracker_pre_tiler",
            "identity_correlation": "gst_buffer_pts_exact",
            "source_frame_num_valid": True, "source_pts_valid": True,
            "source_generation_valid": False, "source_generation": None,
        }
        return SimpleNamespace(
            sequence=sequence, timestamp_ns=timestamp_ns, width=1920, height=1080,
            stride=1920 * 4, payload=b"synthetic", fps=20.0,
            tracker_snapshot=snapshot, pts_ns=sequence * 100, source_frame_num=sequence,
            tracker_frame_num=sequence, decoder_reference_ns=0, decoder_out_ns=0,
            preview_prepare_start_ns=0, preview_prepare_complete_ns=0, tracker_ready_ns=0,
            source_generation_valid=False, source_generation=None,
        )

    class Reader:
        def __init__(self, *_args):
            self.reads = 0
        def read_latest(self, **kwargs):
            if kwargs.get("metadata_only"):
                return None
            self.reads += 1
            if self.reads == 1:
                return frame(1, tile.fullscreen_request_sent_monotonic_ns - 1)
            return frame(2, tile.fullscreen_request_sent_monotonic_ns + 1)
        def close(self): pass

    monkeypatch.setattr(camera_wall_module, "PreviewFrameReader", Reader)
    monkeypatch.setattr(camera_wall_module, "QImage", Image)
    monkeypatch.setattr(camera_wall_module, "_set_fullscreen_preview_request", lambda *_args: True)
    monkeypatch.setattr(camera_wall_module, "source_overlay_dimensions", lambda *_args: (1920, 1080))
    monkeypatch.setattr(camera_wall_module, "snapshot_bbox_coordinate_dimensions",
                        lambda *_args: (1920, 1080))
    monkeypatch.setattr(camera_wall_module, "snapshot_bbox_rows", lambda *_args: [])
    monkeypatch.setattr(tile, "_update_fullscreen_pixmap", lambda: None)

    assert tile._open_fullscreen()
    assert tile.fullscreen_invalid_frame_count == 1
    assert tile.fullscreen_valid_frame_count == 0
    assert tile.fullscreen_request_received_monotonic_ns == 0
    tile._refresh_fullscreen_preview()
    assert tile.fullscreen_valid_frame_count == 1
    assert tile.fullscreen_request_received_monotonic_ns > tile.fullscreen_request_sent_monotonic_ns
    assert tile.fullscreen_current_frame["sequence"] == 2
    assert tile.fullscreen_current_frame["selection_generation"] == 1
    tile.fullscreen_dialog.close()


def test_sequential_verifier_checks_three_painted_tracking_frames_and_grid_restore(
        grid, tmp_path, wait_for_qt_paint_ack):
    from scripts.validate_production_wall import FullscreenSequenceController

    grid.publish(sequence=7)
    events = []
    verifier = FullscreenSequenceController(
        grid.window, list(MOSAIC_CAMERA_IDS), tmp_path,
        frame_timeout_sec=8.0, capture_mode="qt-widget", log_event=events.append,
        tracking_collection_timeout_sec=5.0,
    )
    verifier.tick()
    assert verifier.state == "waiting_fullscreen_frames"
    tile = grid.wall.tiles[MOSAIC_CAMERA_IDS[0]]
    assert tile.fullscreen_video.presented_frame_count == 0
    verifier.tick()
    assert verifier.index == 0  # Never selects the next source before current proof.

    for camera_index, camera_id in enumerate(MOSAIC_CAMERA_IDS):
        tile = grid.wall.tiles[camera_id]
        if camera_index:
            assert verifier.state == "starting_camera"
            verifier.tick()
        assert verifier.state == "waiting_fullscreen_frames"
        assert tile.fullscreen_dialog.isVisible()
        source_id = camera_index
        tile.fullscreen_request_received_monotonic_ns = (
            tile.fullscreen_request_sent_monotonic_ns + 1
        )
        for offset, color in enumerate((QColor("red"), QColor("blue"), QColor("green"))):
            sequence = camera_index * 2 + offset + 1
            pts = sequence * 100
            frame_num = sequence * 10
            image = QImage(1920, 1080, QImage.Format.Format_RGB32)
            image.fill(color)
            tile.fullscreen_current_image = image
            tile.fullscreen_current_frame = {
                "sequence": sequence, "source_id": source_id, "camera_id": camera_id,
                "pts_ns": pts, "source_frame_num": frame_num,
                "frame_num": frame_num,
                "source_frame_sequence": offset + 1,
                "selection_generation": camera_index + 1,
                "source_generation_valid": True, "source_generation": 0,
                "source_generation_status": "AVAILABLE",
                "source_frame_width": 1920, "source_frame_height": 1080,
                "source_objects_truncated": False, "fullscreen_objects_truncated": False,
                "source_identity_stage": "post_tracker_pre_tiler",
                "identity_correlation": "gst_buffer_pts_exact",
                "fullscreen_metadata": {
                    "matched": True, "selection_generation": camera_index + 1,
                    "branch_pts_valid": True, "branch_pts_ns": pts + 17,
                },
            }
            tile.fullscreen_valid_frame_count += 1
            tile.fullscreen_tracked_objects = [{
                "camera_id": camera_id, "source_id": source_id,
                "frame_num": frame_num, "source_frame_num": frame_num,
                "pts_ns": pts, "object_id": 1000 + camera_index,
                "source_generation_valid": True, "source_generation": 0,
                "native_track_id": 1000 + camera_index, "tracked": True,
                "class_id": 0, "obj_label": "Person", "detector_confidence": 0.91,
                "tracker_confidence": 0.88, "bbox": [100, 80, 300, 400],
                "bbox_source": "post_tracker_rect_params",
                "bbox_coordinate_space": "pipeline", "bbox_coordinate_width": 1920,
                "bbox_coordinate_height": 1080,
                "detector_bbox_info": {"left": 100, "top": 80, "width": 200, "height": 320},
                "tracker_bbox_info": {"left": 102, "top": 82, "width": 198, "height": 318},
                "rect_params": {"left": 102, "top": 82, "width": 198, "height": 318},
                "osd_text": {"display_text": f"Person {1000 + camera_index}",
                             "x_offset": 102, "y_offset": 72},
            }]
            tile.fullscreen_tiler_objects = [{
                **tile.fullscreen_tracked_objects[0],
                "bbox_source": "post_fullscreen_tiler_pre_osd_rect_params",
                "rect_params": {"left": 104, "top": 84, "width": 196, "height": 316},
            }]
            tile.fullscreen_tiler_metadata = tile.fullscreen_current_frame["fullscreen_metadata"]
            paint_identity = {
                "camera_id": camera_id, "source_id": source_id, "sequence": sequence,
                "pts_ns": pts, "source_frame_num": frame_num,
                "frame_num": frame_num, "source_generation": 0,
                "source_generation_valid": True,
                "source_generation_status": "AVAILABLE",
                "source_frame_sequence": offset + 1,
                "selection_generation": camera_index + 1,
                "source_identity_stage": "post_tracker_pre_tiler",
                "identity_correlation": "gst_buffer_pts_exact",
                "width": 1920, "height": 1080,
            }
            paint_identity["tracking_frame"] = tile._fullscreen_tracking_frame_bundle(
                tile.fullscreen_current_frame
            )
            tile.fullscreen_video.set_video_frame(QPixmap.fromImage(image), paint_identity)
            assert wait_for_qt_paint_ack(
                tile.fullscreen_video,
                lambda: _fullscreen_identity_was_painted(tile.fullscreen_video, paint_identity),
            )
            if offset == 1:
                verifier.tick()
                assert len(verifier.results) == camera_index
                assert verifier.state == "waiting_fullscreen_frames"
        verifier.tick()
        assert verifier.results[camera_index]["status"] == "PASS"
        assert verifier.results[camera_index]["request_received"] is True
        assert verifier.results[camera_index]["request_sent_monotonic_ns"] < verifier.results[camera_index]["request_received_monotonic_ns"]
        pair = verifier.results[camera_index]["motion_frames"]
        assert pair[0]["source_frame_sequence"] < pair[1]["source_frame_sequence"]
        assert verifier.results[camera_index]["post_tiler_metadata_correlated"] is True
        assert verifier.results[camera_index]["selection_generation"] == camera_index + 1
        assert verifier.results[camera_index]["fullscreen_metadata"]["branch_pts_ns"] != verifier.results[camera_index]["pts_ns"]
        assert verifier.results[camera_index]["matching_person_object_ids"] == [1000 + camera_index]
        assert verifier.results[camera_index]["temporal_tracking_status"] == "PASS"
        assert verifier.results[camera_index]["temporal_tracking"]["stable_presented_sequences"] == [1, 2, 3]
        assert verifier.results[camera_index]["object_metadata_frame_identity"]["source_frame_sequence"] == pair[-1]["source_frame_sequence"]
        assert verifier.results[camera_index]["tracked_objects_for_presented_pts"][0]["detector_bbox_info"]["left"] == 100
        assert verifier.results[camera_index]["post_tiler_objects_for_presented_pts"][0]["rect_params"]["left"] == 104
        assert verifier.results[camera_index]["post_tiler_objects_for_presented_pts"][0]["osd_text"]["display_text"] == f"Person {1000 + camera_index}"
        assert (tmp_path / f"fullscreen-{camera_id}.png").is_file()
        assert verifier.state == "waiting_grid_restore"
        if camera_index < len(MOSAIC_CAMERA_IDS) - 1:
            grid.publish(sequence=8 + camera_index)
            verifier.tick()
    grid.publish(sequence=8 + len(MOSAIC_CAMERA_IDS) - 1)
    verifier.tick()
    assert verifier.state == "complete"
    assert [row["camera_id"] for row in verifier.results] == list(MOSAIC_CAMERA_IDS)
    assert all(row["status"] == "PASS" for row in verifier.results)
    tracking_events = [row for row in events
                       if row.get("event") == "fullscreen_tracking_frame"]
    assert len(tracking_events) == 18
    assert all(row["paint_ack"] is True for row in tracking_events)
    assert all(row["source_generation_status"] == "AVAILABLE" for row in tracking_events)
    summary = next(row for row in events
                   if row.get("event") == "fullscreen_sequence_complete")
    assert summary["temporal_tracking_status"] == "PASS"
    assert summary["all_temporal_tracking_verified"] is True


def test_identical_fullscreen_frames_do_not_count_as_motion(grid, wait_for_qt_paint_ack):
    from scripts.validate_production_wall import fullscreen_frame_pair

    grid.publish()
    tile = grid.wall.tiles["CAM-01"]
    assert tile._open_fullscreen()
    pixmap = QPixmap(1920, 1080)
    pixmap.fill(QColor("gray"))
    for sequence in (1, 2):
        identity = {
            "sequence": sequence, "camera_id": "CAM-01", "source_id": 0,
            "pts_ns": sequence * 100, "source_frame_num": sequence,
            "source_frame_sequence": sequence, "selection_generation": 2,
            "source_identity_stage": "post_tracker_pre_tiler",
            "identity_correlation": "gst_buffer_pts_exact", "width": 1920, "height": 1080,
        }
        tile.fullscreen_current_frame = dict(identity)
        tile.fullscreen_video.set_video_frame(pixmap, identity)
        assert wait_for_qt_paint_ack(
            tile.fullscreen_video,
            lambda: _fullscreen_identity_was_painted(tile.fullscreen_video, identity),
        )
    assert tile.fullscreen_video.presented_frame_count == 2
    assert fullscreen_frame_pair(tile, "CAM-01") is None
    tile.fullscreen_dialog.close()


def test_native_post_tiler_match_uses_generation_not_cross_domain_pts(grid):
    from scripts.validate_production_wall import _fullscreen_metadata_is_correlated

    grid.publish()
    tile = grid.wall.tiles["CAM-03"]
    assert tile._open_fullscreen()
    identity = {
        "sequence": 9, "camera_id": "CAM-03", "source_id": 2,
        "pts_ns": 300, "source_frame_num": 30, "source_frame_sequence": 6,
        "selection_generation": 12, "source_identity_stage": "post_tracker_pre_tiler",
        "identity_correlation": "gst_buffer_pts_exact",
    }
    tile.fullscreen_current_frame = dict(identity)
    tile.fullscreen_video.presented_history = [dict(identity)]
    tile.fullscreen_tiler_metadata = {
        "matched": True, "selection_generation": 12,
        "branch_pts_valid": True, "branch_pts_ns": 887,
    }

    assert _fullscreen_metadata_is_correlated(tile, "CAM-03") is True
    # The two PTS values intentionally differ: native exact branch-buffer
    # matching establishes correlation, while generation/source guards bind
    # it to this selected frame.
    tile.fullscreen_tiler_metadata["selection_generation"] = 11
    assert _fullscreen_metadata_is_correlated(tile, "CAM-03") is False
    tile.fullscreen_tiler_metadata["selection_generation"] = 12
    tile.fullscreen_tiler_metadata["matched"] = False
    assert _fullscreen_metadata_is_correlated(tile, "CAM-03") is False
    tile.fullscreen_dialog.close()


def test_no_person_metadata_does_not_fail_video_or_suppress_fullscreen_screenshot(
        grid, tmp_path, wait_for_qt_paint_ack):
    from scripts.validate_production_wall import FullscreenSequenceController

    grid.publish()
    events = []
    verifier = FullscreenSequenceController(
        grid.window, ["CAM-03"], tmp_path, frame_timeout_sec=0.01,
        capture_mode="qt-widget", log_event=events.append,
        tracking_collection_timeout_sec=0.0,
    )
    verifier.tick()
    tile = grid.wall.tiles["CAM-03"]
    for sequence, color in ((1, QColor("red")), (2, QColor("blue"))):
        pts = sequence * 100
        frame_num = sequence * 10
        image = QImage(1920, 1080, QImage.Format.Format_RGB32)
        image.fill(color)
        identity = {
            "sequence": sequence, "camera_id": "CAM-03", "source_id": 2,
            "pts_ns": pts, "source_frame_num": frame_num,
            "source_frame_sequence": sequence, "selection_generation": 4,
            "source_identity_stage": "post_tracker_pre_tiler",
            "identity_correlation": "gst_buffer_pts_exact",
        }
        tile.fullscreen_current_frame = dict(identity)
        tile.fullscreen_current_image = image.copy()
        tile.fullscreen_tracked_objects = []
        tile.fullscreen_tiler_objects = []
        # Missing OSD metadata must not invalidate the independent video proof.
        tile.fullscreen_tiler_metadata = None
        tile.fullscreen_valid_frame_count += 1
        paint_identity = {**identity, "width": 1920, "height": 1080}
        tile.fullscreen_video.set_video_frame(QPixmap.fromImage(image), paint_identity)
        assert wait_for_qt_paint_ack(
            tile.fullscreen_video,
            lambda: _fullscreen_identity_was_painted(tile.fullscreen_video, paint_identity),
        )

    verifier.tick()
    result = verifier.results[0]
    assert result["status"] == "PASS"
    assert result["fullscreen_video_status"] == "PASS"
    assert result["frame_identity_status"] == "PASS"
    assert result["person_detection_status"] == "NOT_OBSERVED"
    assert result["person_box_alignment_status"] == "NOT_OBSERVED"
    assert result["tracking_id_alignment_status"] == "NOT_OBSERVED"
    assert result["post_tiler_metadata_correlated"] is False
    assert result["presented_frames"] == 2
    screenshot = QImage(str(tmp_path / "fullscreen-CAM-03.png"))
    assert not screenshot.isNull()
    grid.publish(sequence=8)
    verifier.tick()
    summary = next(row for row in events
                   if row.get("event") == "fullscreen_sequence_complete")
    assert summary["all_fullscreen_video_passed"] is True
    assert summary["person_detection_status"] == "NOT_OBSERVED"
    assert summary["person_box_alignment_status"] == "NOT_OBSERVED"
    assert summary["tracking_id_alignment_status"] == "NOT_OBSERVED"
    assert summary["overall_acceptance_status"] == "PARTIAL"


def test_no_person_metadata_does_not_mask_frozen_fullscreen_video_failure(
        grid, tmp_path, wait_for_qt_paint_ack):
    from scripts.validate_production_wall import FullscreenSequenceController

    grid.publish()
    verifier = FullscreenSequenceController(
        grid.window, ["CAM-03"], tmp_path, frame_timeout_sec=0.01,
        capture_mode="qt-widget", log_event=lambda _event: None,
    )
    verifier.tick()
    tile = grid.wall.tiles["CAM-03"]
    pixmap = QPixmap(1920, 1080)
    pixmap.fill(QColor("blue"))
    for sequence in (1, 2):
        identity = {
            "sequence": sequence, "camera_id": "CAM-03", "source_id": 2,
            "pts_ns": sequence * 100, "source_frame_num": sequence,
            "source_frame_sequence": sequence, "selection_generation": 4,
            "source_identity_stage": "post_tracker_pre_tiler",
            "identity_correlation": "gst_buffer_pts_exact",
        }
        tile.fullscreen_current_frame = dict(identity)
        tile.fullscreen_current_image = QImage(1920, 1080, QImage.Format.Format_RGB32)
        tile.fullscreen_current_image.fill(QColor("blue"))
        paint_identity = {**identity, "width": 1920, "height": 1080}
        tile.fullscreen_video.set_video_frame(pixmap, paint_identity)
        assert wait_for_qt_paint_ack(
            tile.fullscreen_video,
            lambda: _fullscreen_identity_was_painted(tile.fullscreen_video, paint_identity),
        )
    tile.fullscreen_valid_frame_count = 2
    verifier.state_started -= 1
    verifier.tick()
    assert verifier.results[0]["status"] == "FAIL"
    assert verifier.results[0]["failure_step"] == "motion_confirmation"
    assert verifier.results[0]["failure_code"] == "no_visual_change_between_presented_frames"
    assert verifier.results[0].get("person_box_alignment_status") is None
    assert not (tmp_path / "fullscreen-CAM-03.png").exists()


def test_fullscreen_motion_rejects_pixels_without_advancing_source_identity(
        grid, wait_for_qt_paint_ack):
    from scripts.validate_production_wall import fullscreen_frame_pair

    grid.publish()
    tile = grid.wall.tiles["CAM-05"]
    assert tile._open_fullscreen()
    for sequence, color in ((1, QColor("red")), (2, QColor("blue"))):
        image = QPixmap(1920, 1080)
        image.fill(color)
        identity = {
            "camera_id": "CAM-05", "source_id": 4, "sequence": sequence,
            "pts_ns": sequence * 100, "source_frame_num": 0,
            "source_frame_sequence": 0,
            "selection_generation": 1,
            "source_identity_stage": "post_tracker_pre_tiler",
            "identity_correlation": "gst_buffer_pts_exact",
            "width": 1920, "height": 1080,
        }
        tile.fullscreen_video.set_video_frame(image, identity)
        assert wait_for_qt_paint_ack(
            tile.fullscreen_video,
            lambda: _fullscreen_identity_was_painted(tile.fullscreen_video, identity),
        )
    assert tile.fullscreen_video.presented_frame_count == 2
    tile.fullscreen_current_frame = {
        "sequence": 2, "camera_id": "CAM-05", "source_id": 4,
        "pts_ns": 200, "source_frame_num": 0, "source_frame_sequence": 0,
        "selection_generation": 1, "source_identity_stage": "post_tracker_pre_tiler",
        "identity_correlation": "gst_buffer_pts_exact",
    }
    assert fullscreen_frame_pair(tile, "CAM-05") is None
    tile.fullscreen_dialog.close()
