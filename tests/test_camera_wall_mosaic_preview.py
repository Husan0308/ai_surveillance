from __future__ import annotations

import ast
import json
from pathlib import Path
import threading
import time

import pytest
import yaml

try:
    from PySide6.QtGui import QColor, QImage, QPainter
    from PySide6.QtWidgets import QApplication
except ModuleNotFoundError:
    QColor = QImage = QPainter = None
    QT_AVAILABLE = False
else:
    QT_AVAILABLE = True

from services.camera_v11.mosaic_preview_ipc_v1 import (
    FullscreenPreviewSlot,
    MOSAIC_CAMERA_IDS,
    MOSAIC_FULLSCREEN_HEIGHT,
    MOSAIC_FULLSCREEN_PREVIEW_PATH,
    MOSAIC_FULLSCREEN_WIDTH,
    MOSAIC_HEIGHT,
    MOSAIC_PAYLOAD_SIZE,
    MOSAIC_SOURCE_TO_CAMERA,
    MOSAIC_STRIDE,
    MOSAIC_WIDTH,
    aspect_fit_size,
    mosaic_label_layout,
    tile_rect,
    wall_feature_enabled,
)
from services.gpu.runtime.live_config import CAMERAS, CHANNELS
from services.camera_v11.mosaic_preview_ipc_v1 import LatestFrameMailbox
from services.camera_v11.ui_preview_ipc_v1 import (
    HEADER_SIZE_V5, HEADER_V4, HEADER_V5_EXT, PreviewFrameWriter,
)

if QT_AVAILABLE:
    from services.frontend.app.mosaic_preview import (
        MosaicPreviewFrame,
        _MosaicReaderThread,
        MosaicTileAdapter,
        mosaic_frame_state,
        owned_mosaic_image,
    )


ROOT = Path(__file__).resolve().parents[1]


if QT_AVAILABLE:
    @pytest.fixture(scope="module")
    def app():
        return QApplication.instance() or QApplication([])


def test_mosaic_source_rectangles_and_camera_ids_are_row_major():
    assert list(MOSAIC_SOURCE_TO_CAMERA.items()) == list(enumerate(MOSAIC_CAMERA_IDS))
    assert [tile_rect(index) for index in range(6)] == [
        (0, 0, 640, 360), (640, 0, 640, 360), (1280, 0, 640, 360),
        (0, 360, 640, 360), (640, 360, 640, 360), (1280, 360, 640, 360),
    ]
    assert MOSAIC_CAMERA_IDS == CAMERAS
    assert tuple(CHANNELS) == (101, 201, 301, 601, 501, 401)
    assert mosaic_label_layout(MOSAIC_SOURCE_TO_CAMERA) == (
        (0, "CAM-01", 12, 10), (1, "CAM-02", 652, 10), (2, "CAM-03", 1292, 10),
        (3, "CAM-04", 12, 370), (4, "CAM-05", 652, 370), (5, "CAM-06", 1292, 370),
    )


def test_room_names_and_channels_remain_aligned_with_existing_camera_registry():
    # Read only non-secret registry fields; the test never prints or asserts URI
    # or credential values.
    config = yaml.safe_load((ROOT / "config/cameras.yaml").read_text(encoding="utf-8"))
    public_rows = [
        {key: row.get(key) for key in ("id", "name", "room")}
        for row in config["cameras"]
    ]
    assert [row["id"] for row in public_rows] == list(CAMERAS)
    assert [row["room"] for row in public_rows] == [
        "Devs", "Entrance", "Main Rooms", "Devs", "Entrance", "Main Rooms",
    ]
    assert dict(zip(CAMERAS, CHANNELS, strict=True)) == {
        "CAM-01": 101, "CAM-02": 201, "CAM-03": 301,
        "CAM-04": 601, "CAM-05": 501, "CAM-06": 401,
    }


@pytest.mark.skipif(not QT_AVAILABLE, reason="PySide6 QImage is unavailable in this environment")
def test_adapter_crops_six_640_by_360_owned_images_without_distortion():
    mosaic = QImage(MOSAIC_WIDTH, MOSAIC_HEIGHT, QImage.Format.Format_RGB32)
    mosaic.fill(QColor("black"))
    painter = QPainter(mosaic)
    colors = [QColor(255, 0, 0), QColor(0, 255, 0), QColor(0, 0, 255),
              QColor(255, 255, 0), QColor(255, 0, 255), QColor(0, 255, 255)]
    for index, color in enumerate(colors):
        x, y, width, height = tile_rect(index)
        painter.fillRect(x, y, width, height, color)
    painter.end()

    tiles = MosaicTileAdapter().split(mosaic)
    assert tuple(tiles) == MOSAIC_CAMERA_IDS
    for index, camera_id in enumerate(MOSAIC_CAMERA_IDS):
        tile = tiles[camera_id]
        assert (tile.width(), tile.height()) == (640, 360)
        assert tile.width() / tile.height() == pytest.approx(16 / 9)
        assert tile.pixelColor(320, 180) == colors[index]
    assert aspect_fit_size(640, 360, 400, 400) == (400, 225)


def test_adapter_rejects_unverified_mapping_and_wrong_mosaic_geometry():
    with pytest.raises(ValueError, match="verified six-camera manifest"):
        mosaic_label_layout({0: "CAM-02", 1: "CAM-01", 2: "CAM-03",
                             3: "CAM-04", 4: "CAM-05", 5: "CAM-06"})
    if not QT_AVAILABLE:
        pytest.skip("PySide6 QImage is unavailable for tile geometry validation")
    image = QImage(640, 360, QImage.Format.Format_RGB32)
    with pytest.raises(ValueError, match="1920x720"):
        MosaicTileAdapter().split(image)


@pytest.mark.skipif(not QT_AVAILABLE, reason="PySide6 QImage is unavailable in this environment")
def test_owned_image_detaches_from_ipc_payload_and_validates_stride():
    payload = bytearray(MOSAIC_PAYLOAD_SIZE)
    payload[0:4] = bytes((10, 20, 30, 255))
    image = owned_mosaic_image(MOSAIC_WIDTH, MOSAIC_HEIGHT, MOSAIC_STRIDE, payload)
    assert (image.width(), image.height()) == (MOSAIC_WIDTH, MOSAIC_HEIGHT)
    original = image.pixelColor(0, 0)
    payload[0:4] = bytes((200, 201, 202, 255))
    assert image.pixelColor(0, 0) == original
    with pytest.raises(ValueError, match="invalid dimensions, stride, or payload"):
        owned_mosaic_image(MOSAIC_WIDTH, MOSAIC_HEIGHT, MOSAIC_STRIDE - 4, bytes(16))
    with pytest.raises(ValueError, match="invalid dimensions, stride, or payload"):
        owned_mosaic_image(MOSAIC_WIDTH, MOSAIC_HEIGHT, MOSAIC_STRIDE, bytes(16))


@pytest.mark.skipif(not QT_AVAILABLE, reason="PySide6 QImage is unavailable in this environment")
def test_owned_image_accepts_padded_row_stride():
    padded_stride = MOSAIC_STRIDE + 16
    payload = bytearray(padded_stride * MOSAIC_HEIGHT)
    payload[:4] = bytes((10, 20, 30, 255))
    image = owned_mosaic_image(MOSAIC_WIDTH, MOSAIC_HEIGHT, padded_stride, payload)
    assert (image.width(), image.height()) == (MOSAIC_WIDTH, MOSAIC_HEIGHT)
    assert image.bytesPerLine() == MOSAIC_STRIDE
    assert image.pixelColor(0, 0).alpha() == 255


def test_fullscreen_slot_uses_private_1920x1080_v5_geometry(tmp_path):
    slot = FullscreenPreviewSlot(tmp_path / "fullscreen-v1.bin").create()
    try:
        header = slot.path.read_bytes()[:HEADER_SIZE_V5]
        fields = HEADER_V4.unpack(header[:HEADER_V4.size])
        assert fields[1] == 5
        assert (fields[4], fields[5], fields[6]) == (
            MOSAIC_FULLSCREEN_WIDTH, MOSAIC_FULLSCREEN_HEIGHT,
            MOSAIC_FULLSCREEN_WIDTH * 4,
        )
        assert fields[7] == MOSAIC_FULLSCREEN_WIDTH * MOSAIC_FULLSCREEN_HEIGHT * 4
        assert slot.path.stat().st_size == HEADER_SIZE_V5 + fields[7]
        ext = HEADER_V5_EXT.unpack(header[92:92 + HEADER_V5_EXT.size])
        assert ext == (0, 0, 0, 0, 0)
        assert slot.path.stat().st_mode & 0o777 == 0o600
    finally:
        slot.close()
    assert not slot.path.exists()
    assert not slot.lock_path.exists()


@pytest.mark.skipif(not QT_AVAILABLE, reason="PySide6 QImage is unavailable in this environment")
def test_tile_adapter_enforces_camera_wall_thread_ownership():
    adapter = MosaicTileAdapter()
    image = QImage(MOSAIC_WIDTH, MOSAIC_HEIGHT, QImage.Format.Format_RGB32)
    errors: list[BaseException] = []

    def split_from_other_thread():
        try:
            adapter.split(image)
        except BaseException as exc:  # captured for assertion on the test thread
            errors.append(exc)

    thread = threading.Thread(target=split_from_other_thread)
    thread.start()
    thread.join(timeout=2)
    assert not thread.is_alive()
    assert len(errors) == 1 and isinstance(errors[0], RuntimeError)


@pytest.mark.skipif(not QT_AVAILABLE, reason="PySide6 QImage is unavailable in this environment")
def test_mosaic_reader_states_cover_offline_fresh_stale_and_restart_recovery():
    now = time.monotonic()
    assert mosaic_frame_state(None, now) == "offline"
    image = QImage(MOSAIC_WIDTH, MOSAIC_HEIGHT, QImage.Format.Format_RGB32)
    stale = MosaicPreviewFrame(image, now - 2.0)
    fresh = MosaicPreviewFrame(image, now)
    invalid = MosaicPreviewFrame(None, now, "invalid")
    assert mosaic_frame_state(stale, now) == "stale"
    assert mosaic_frame_state(fresh, now) == "fresh"
    assert mosaic_frame_state(invalid, now) == "invalid"
    # A replacement object represents the restarted producer even if its IPC
    # sequence restarts at a value seen in the previous run.
    restarted = MosaicPreviewFrame(image.copy(), now + 0.01)
    assert restarted is not fresh
    assert mosaic_frame_state(restarted, now + 0.01) == "fresh"


@pytest.mark.skipif(not QT_AVAILABLE, reason="PySide6 QImage is unavailable in this environment")
def test_single_mosaic_reader_recovers_when_restarted_sequence_repeats(tmp_path):
    path = str(tmp_path / "mosaic-preview.bin")
    mailbox = LatestFrameMailbox()
    first_writer = PreviewFrameWriter(path, MOSAIC_WIDTH, MOSAIC_HEIGHT, MOSAIC_STRIDE)
    reader = _MosaicReaderThread(mailbox, path, poll_interval_sec=0.01)
    second_writer = None
    first_writer_open = True
    reader.start()
    try:
        first_payload = bytearray(MOSAIC_PAYLOAD_SIZE)
        first_payload[:4] = bytes((10, 20, 30, 255))
        assert first_writer.publish(first_payload) == 1
        deadline = time.monotonic() + 3.0
        first_frame = None
        while time.monotonic() < deadline:
            first_frame, sequence, _replacements = mailbox.snapshot()
            if first_frame is not None and sequence == 1:
                break
            time.sleep(0.01)
        assert first_frame is not None and first_frame.image is not None
        assert first_frame.producer_published_monotonic_ns > 0
        assert first_frame.ipc_read_completed_monotonic_ns >= first_frame.producer_published_monotonic_ns
        assert first_frame.owned_image_ready_monotonic_ns >= first_frame.ipc_read_completed_monotonic_ns

        first_writer.close(unlink=False)
        first_writer_open = False
        second_writer = PreviewFrameWriter(path, MOSAIC_WIDTH, MOSAIC_HEIGHT, MOSAIC_STRIDE)
        second_payload = bytearray(MOSAIC_PAYLOAD_SIZE)
        second_payload[:4] = bytes((180, 90, 40, 255))
        # The new producer starts at sequence one, equal to the previous
        # producer's last sequence; inode change must make it visible anyway.
        assert second_writer.publish(second_payload) == 1
        deadline = time.monotonic() + 3.0
        second_frame = first_frame
        while time.monotonic() < deadline:
            candidate, sequence, _replacements = mailbox.snapshot()
            if candidate is not None and candidate is not first_frame and sequence == 1:
                second_frame = candidate
                break
            time.sleep(0.01)
        assert second_frame is not first_frame
        assert second_frame.image.pixelColor(0, 0) != first_frame.image.pixelColor(0, 0)
    finally:
        reader.stop()
        reader.join(timeout=2.0)
        if second_writer is not None:
            second_writer.close()
        elif first_writer_open:
            first_writer.close()
    assert not reader.is_alive()


@pytest.mark.skipif(not QT_AVAILABLE, reason="PySide6 QImage is unavailable in this environment")
def test_mosaic_qt_latency_evidence_is_composite_scoped_and_rate_limited(
        tmp_path, app, monkeypatch, wait_for_qt_paint_ack):
    import services.frontend.app.camera_wall as camera_wall
    from services.frontend.app.camera_wall import CameraTile, _flush_timing_handles

    output = tmp_path / "qt-latency.jsonl"
    monkeypatch.setenv("CAMERA_WALL_PREVIEW_LATENCY_LOG", str(output))
    clock_ns = {"value": 1_000_000_000}
    monkeypatch.setattr(camera_wall.time, "monotonic_ns", lambda: clock_ns["value"])
    tile = CameraTile("CAM-05", mosaic_backed_preview=True)
    tile.resize(640, 420)
    tile.show()
    app.processEvents()
    image = QImage(640, 360, QImage.Format.Format_RGB32)
    image.fill(QColor("darkCyan"))

    def publish_tile(sequence: int, timestamp_ns: int) -> None:
        clock_ns["value"] = timestamp_ns
        now = clock_ns["value"]
        tile.set_mosaic_frame(
            image.copy(), sequence, time.monotonic(),
            producer_published_monotonic_ns=now - 40_000_000,
            ipc_read_completed_monotonic_ns=now - 30_000_000,
            owned_image_ready_monotonic_ns=now - 20_000_000,
        )
        assert wait_for_qt_paint_ack(
            tile.video, lambda: tile.video.preview_last_logged_sequence == sequence
        )

    try:
        publish_tile(1, 1_000_000_000)
        _flush_timing_handles()
        rows = [json.loads(line) for line in output.read_text().splitlines()]
        assert len(rows) == 1
        first = rows[0]
        assert first["measurement_scope"] == "mosaic_publication_to_qt_tile_paint"
        assert first["camera_id"] == "CAM-05" and first["source_id"] == 4
        assert first["mosaic_sequence"] == 1
        assert first["source_frame_identity"] == "NOT_OBSERVED_MOSAIC_V4"
        assert first["clock_order_valid"] is True
        assert first["mosaic_publish_to_qt_paint_ms"] >= 40.0
        assert first["t8_qt_paint_complete_monotonic_ns"] >= first["t7b_owned_image_ready_monotonic_ns"]

        publish_tile(2, 1_100_000_000)
        rows_after_fast_update = output.read_text().splitlines()
        assert len(rows_after_fast_update) == 1  # bounded to 2 Hz per tile
        publish_tile(3, 1_600_000_000)
        _flush_timing_handles()
        rows_after_interval = output.read_text().splitlines()
        assert len(rows_after_interval) == 2
        assert json.loads(rows_after_interval[-1])["mosaic_sequence"] == 3
    finally:
        tile.close_reader()
        tile.close()
        app.processEvents()


@pytest.mark.skipif(not QT_AVAILABLE, reason="PySide6 QImage is unavailable in this environment")
def test_qt_latency_capture_is_bounded_and_records_actual_painted_composite_rate(
        tmp_path, app, monkeypatch, wait_for_qt_paint_ack):
    import services.frontend.app.camera_wall as camera_wall
    from services.frontend.app.camera_wall import CameraTile, _flush_timing_handles

    output = tmp_path / "qt-latency.jsonl"
    monkeypatch.setenv("CAMERA_WALL_PREVIEW_LATENCY_LOG", str(output))
    clock_ns = {"value": 1_000_000_000}
    monkeypatch.setattr(camera_wall.time, "monotonic_ns", lambda: clock_ns["value"])
    tile = CameraTile("CAM-05", mosaic_backed_preview=True)
    tile.resize(640, 420)
    tile.show()
    app.processEvents()
    image = QImage(640, 360, QImage.Format.Format_RGB32)
    image.fill(QColor("darkCyan"))
    tile.video.preview_timing_sample_interval_ns = 0
    tile.video.preview_timing_sample_limit = 3

    try:
        for sequence in range(1, 16):
            clock_ns["value"] = 1_000_000_000 + sequence * 100_000_000
            now = clock_ns["value"]
            tile.set_mosaic_frame(
                image.copy(), sequence, time.monotonic(),
                producer_published_monotonic_ns=now - 3_000_000,
                ipc_read_completed_monotonic_ns=now - 2_000_000,
                owned_image_ready_monotonic_ns=now - 1_000_000,
            )
            assert wait_for_qt_paint_ack(
                tile.video,
                lambda sequence=sequence: tile.video.preview_last_logged_sequence == sequence,
            )
        _flush_timing_handles()
        rows = [json.loads(line) for line in output.read_text().splitlines()]
        paint_rows = [row for row in rows
                      if row.get("measurement_scope") == "mosaic_publication_to_qt_tile_paint"]
        rate_rows = [row for row in rows
                     if row.get("measurement_scope") == "qt_painted_composite_rate"]
        assert len(paint_rows) == 3
        assert tile.video.preview_timing_logged_samples == 3
        assert tile.video.preview_timing_dropped_samples >= 1
        assert rate_rows
        assert rate_rows[-1]["camera_id"] == "CAM-05"
        assert rate_rows[-1]["source_id"] == 4
        assert rate_rows[-1]["distinct_composites_painted"] >= 2
        assert rate_rows[-1]["qt_paint_fps"] > 0
        assert all(row["clock_domain"] == "CLOCK_MONOTONIC" for row in rows)
        assert output.stat().st_mode & 0o777 == 0o600
    finally:
        tile.close_reader()
        tile.close()
        app.processEvents()
        _flush_timing_handles()


@pytest.mark.skipif(not QT_AVAILABLE, reason="PySide6 QImage is unavailable in this environment")
def test_mosaic_latency_evidence_remains_disabled_without_output_opt_in(app, monkeypatch):
    from services.frontend.app.camera_wall import CameraTile

    monkeypatch.delenv("CAMERA_WALL_PREVIEW_LATENCY_LOG", raising=False)
    tile = CameraTile("CAM-05", mosaic_backed_preview=True)
    image = QImage(640, 360, QImage.Format.Format_RGB32)
    image.fill(QColor("black"))
    try:
        tile.set_mosaic_frame(
            image, 1, time.monotonic(),
            producer_published_monotonic_ns=time.monotonic_ns(),
        )
        assert tile.video.preview_timing_log is None
        assert tile.video.preview_timing_context is None
    finally:
        tile.close_reader()
        tile.close()
        app.processEvents()


@pytest.mark.skipif(not QT_AVAILABLE, reason="PySide6 QImage is unavailable in this environment")
def test_mosaic_fullscreen_reads_fresh_selected_1080p_frames_and_releases_request(
        app, monkeypatch, tmp_path):
    from types import SimpleNamespace

    from services.frontend.app import camera_wall
    from services.frontend.app.camera_wall import CameraTile

    preview_path = tmp_path / "fullscreen-v1.bin"
    request_path = tmp_path / "fullscreen-request-v1"
    monkeypatch.setattr(camera_wall, "MOSAIC_FULLSCREEN_PREVIEW_PATH", str(preview_path))
    monkeypatch.setattr(camera_wall, "MOSAIC_FULLSCREEN_REQUEST_PATH", request_path)

    payloads = [bytes(MOSAIC_FULLSCREEN_WIDTH * MOSAIC_FULLSCREEN_HEIGHT * 4)
                for _ in range(2)]
    payloads[1] = bytes((1,)) + payloads[1][1:]
    read_options = []

    def frame(sequence: int, payload: bytes):
        pts = 10_000 + sequence
        snapshot = {
            "camera_id": "CAM-02", "source_id": 1, "pts_ns": pts,
            "frame_num": sequence, "source_frame_num": sequence,
            "source_frame_sequence": sequence,
                "selection_generation": 1,
            "source_frame_num_valid": True, "source_pts_valid": True,
            "source_identity_stage": "post_tracker_pre_tiler",
            "identity_correlation": "gst_buffer_pts_exact",
            "source_frame_width": 1920, "source_frame_height": 1080,
            "bbox_coordinate_space": "source", "objects": [],
        }
        return SimpleNamespace(
            sequence=sequence, width=1920, height=1080, stride=1920 * 4,
            payload=payload, tracker_snapshot=snapshot, source_frame_num=sequence,
                tracker_frame_num=sequence, pts_ns=pts, timestamp_ns=time.monotonic_ns(),
                fps=20.0,
            decoder_reference_ns=0, decoder_out_ns=0,
            preview_prepare_start_ns=0, preview_prepare_complete_ns=0,
            tracker_ready_ns=0,
        )

    class FullscreenReader:
        def __init__(self, path):
            assert path == str(preview_path)
            self.closed = False

        def read_latest(self, *, after_sequence=None, **_kwargs):
            read_options.append(_kwargs)
            if after_sequence == 0:
                return frame(1, payloads[0])
            if after_sequence == 1:
                return frame(2, payloads[1])
            return None

        def close(self):
            self.closed = True

    monkeypatch.setattr(camera_wall, "PreviewFrameReader", FullscreenReader)
    tile = CameraTile("CAM-02", mosaic_backed_preview=True)
    tile.current_image = QImage(640, 360, QImage.Format.Format_RGB32)
    tile.current_image.fill(QColor("navy"))
    tile.show()
    app.processEvents()
    tile._open_fullscreen()
    app.processEvents()

    assert read_options and read_options[-1]["nonblocking_lock"] is True
    assert request_path.read_text(encoding="ascii") == "CAM-02\n"
    assert request_path.stat().st_mode & 0o777 == 0o600
    assert tile.fullscreen_current_image.size().width() == 1920
    assert tile.fullscreen_current_image.size().height() == 1080
    assert tile.current_image.size().width() == 640  # grid keeps its original tile
    first_image = tile.fullscreen_current_image
    tile._refresh_fullscreen_preview()
    app.processEvents()
    assert tile.fullscreen_current_image is not first_image
    assert tile.fullscreen_current_payload == payloads[1]
    assert tile.fullscreen_current_image.size().height() == 1080
    assert tile.tracker_osd_baked_into_preview is True

    reader = tile.fullscreen_reader
    tile.fullscreen_dialog.close()
    app.processEvents()
    assert request_path.read_text(encoding="ascii") == "\n"
    assert reader.closed
    tile.close_reader()
    tile.deleteLater()


def test_wall_mode_is_opt_in_and_existing_per_camera_mode_remains_default(monkeypatch):
    monkeypatch.delenv("V11_UI_MOSAIC_WALL_ENABLED", raising=False)
    assert wall_feature_enabled() is False
    assert wall_feature_enabled("1") is True
    assert wall_feature_enabled("true") is False

    source = (ROOT / "services/frontend/app/camera_wall.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    wall = next(node for node in tree.body if isinstance(node, ast.ClassDef)
                and node.name == "CameraWall")
    init = next(node for node in wall.body if isinstance(node, ast.FunctionDef)
                 and node.name == "__init__")
    assert any(isinstance(node, ast.arg) and node.arg == "mosaic_backed_preview"
               for node in ast.walk(init))
    assert "else" in ast.unparse(init) and "PreviewFrameNotifyReceiver" in ast.unparse(init)
    tile = next(node for node in tree.body if isinstance(node, ast.ClassDef)
                and node.name == "CameraTile")
    tile_init = next(node for node in tile.body if isinstance(node, ast.FunctionDef)
                     and node.name == "__init__")
    assert "None if self.mosaic_backed_preview else PreviewFrameReader" in ast.unparse(tile_init)
    assert "_MosaicReaderThread" in ast.unparse(init)
    main_source = (ROOT / "services/frontend/app/main.py").read_text(encoding="utf-8")
    assert "mosaic_backed_preview=self.mosaic_wall_enabled" in main_source
    assert 'mosaic_preview_path=os.getenv("V11_UI_MOSAIC_PREVIEW_PATH", MOSAIC_PREVIEW_PATH)' in main_source
    assert "feature_enabled() and not self.mosaic_wall_enabled" in main_source
