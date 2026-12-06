"""Optional PySide6 viewer for the single DeepStream mosaic IPC slot."""
from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass

from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QDialog, QLabel, QVBoxLayout

from services.camera_v11.mosaic_preview_ipc_v1 import (
    LatestFrameMailbox, MOSAIC_HEIGHT, MOSAIC_PREVIEW_PATH,
    MOSAIC_SOURCE_TO_CAMERA, MOSAIC_STALE_AFTER_SEC, MOSAIC_STRIDE,
    MOSAIC_WIDTH, aspect_fit_size, mosaic_label_layout, tile_rect,
)
from services.camera_v11.ui_preview_ipc_v1 import PreviewFrameReader


@dataclass(frozen=True)
class MosaicPreviewFrame:
    """One detached, complete mosaic frame in the bounded UI mailbox."""

    image: QImage | None
    received_monotonic: float
    error: str | None = None
    fps: float = 0.0
    producer_published_monotonic_ns: int = 0
    ipc_read_completed_monotonic_ns: int = 0
    owned_image_ready_monotonic_ns: int = 0


def mosaic_frame_state(frame: MosaicPreviewFrame | None, now: float,
                       stale_after_sec: float = MOSAIC_STALE_AFTER_SEC) -> str:
    """Classify producer freshness only; this is not per-camera health."""
    if frame is not None and frame.error:
        return "invalid"
    if frame is None or frame.image is None:
        return "offline"
    if now - frame.received_monotonic > stale_after_sec:
        return "stale"
    return "fresh"


class MosaicTileAdapter:
    """Copy the six row-major regions on the thread that owns the CameraWall."""

    def __init__(self, source_mapping: dict[int, str] | None = None) -> None:
        self._owner_thread_id = threading.get_ident()
        self.source_mapping = dict(
            MOSAIC_SOURCE_TO_CAMERA if source_mapping is None else source_mapping
        )
        # The wall has no source metadata in the pixels themselves. Accept only
        # the mapping verified by the six-source producer manifest.
        mosaic_label_layout(self.source_mapping)

    def split(self, image: QImage) -> dict[str, QImage]:
        if threading.get_ident() != self._owner_thread_id:
            raise RuntimeError("mosaic tiles must be copied on the CameraWall thread")
        if (image.isNull() or (image.width(), image.height()) != (MOSAIC_WIDTH, MOSAIC_HEIGHT)
                or image.format() != QImage.Format.Format_RGB32
                or image.bytesPerLine() < MOSAIC_STRIDE):
            raise ValueError("mosaic frame dimensions do not match the 1920x720 contract")
        tiles: dict[str, QImage] = {}
        for source_id, camera_id in self.source_mapping.items():
            x, y, width, height = tile_rect(source_id)
            tile = image.copy(x, y, width, height)
            if tile.isNull() or (tile.width(), tile.height()) != (width, height):
                raise ValueError("mosaic tile copy failed validation")
            tiles[camera_id] = tile
        return tiles


def owned_mosaic_image(width: int, height: int, stride: int,
                       payload: bytes | bytearray | memoryview) -> QImage:
    """Validate BGRx IPC geometry and detach pixels from producer-owned memory."""
    width, height, stride = int(width), int(height), int(stride)
    if ((width, height) != (MOSAIC_WIDTH, MOSAIC_HEIGHT)
            or stride < MOSAIC_STRIDE or memoryview(payload).nbytes != stride * height):
        raise ValueError("mosaic IPC frame has invalid dimensions, stride, or payload size")
    borrowed = QImage(payload, width, height, stride, QImage.Format.Format_RGB32)
    if borrowed.isNull():
        raise ValueError("mosaic IPC frame could not be wrapped as BGRx/RGB32")
    owned = borrowed.copy()
    if owned.isNull() or (owned.width(), owned.height()) != (MOSAIC_WIDTH, MOSAIC_HEIGHT):
        raise ValueError("mosaic IPC frame could not be detached from producer memory")
    return owned


class _MosaicReaderThread(threading.Thread):
    def __init__(self, mailbox: LatestFrameMailbox, path: str = MOSAIC_PREVIEW_PATH,
                 poll_interval_sec: float = 0.04) -> None:
        super().__init__(name="deepstream-mosaic-ipc-reader", daemon=True)
        self.mailbox = mailbox
        self.path = path
        self.poll_interval_sec = max(0.01, float(poll_interval_sec))
        self.stop_event = threading.Event()

    def stop(self) -> None:
        self.stop_event.set()

    def run(self) -> None:
        reader = PreviewFrameReader(self.path)
        sequence = 0
        reader_identity: tuple[int, int] | None = None
        try:
            while not self.stop_event.is_set():
                try:
                    frame = reader.read_latest(
                        max_age_sec=MOSAIC_STALE_AFTER_SEC, after_sequence=sequence,
                        nonblocking_lock=True
                    )
                    read_completed_ns = time.monotonic_ns()
                except OSError:
                    reader.close()
                    reader = PreviewFrameReader(self.path)
                    frame = None
                    read_completed_ns = 0
                current_identity = None
                if reader.fd is not None:
                    try:
                        info = os.fstat(reader.fd)
                        current_identity = (info.st_dev, info.st_ino)
                    except OSError:
                        current_identity = None
                if (current_identity is not None and reader_identity is not None
                        and current_identity != reader_identity and frame is None):
                    # A restarted producer may reset to the same sequence the
                    # previous process had reached. The generic reader quite
                    # correctly suppresses unchanged sequences, so reset this
                    # consumer cursor after detecting the new slot inode.
                    sequence = 0
                    frame = reader.read_latest(
                        max_age_sec=MOSAIC_STALE_AFTER_SEC, after_sequence=None,
                        nonblocking_lock=True
                    )
                if current_identity is not None:
                    reader_identity = current_identity
                if frame is not None:
                    sequence = frame.sequence
                    if (frame.width != MOSAIC_WIDTH or frame.height != MOSAIC_HEIGHT
                            or frame.stride < MOSAIC_STRIDE
                            or len(frame.payload) < frame.stride * frame.height):
                        self.mailbox.replace(MosaicPreviewFrame(
                            None, time.monotonic(), "MOSAIC PREVIEW INVALID FRAME"), sequence)
                    else:
                        try:
                            image = owned_mosaic_image(
                                frame.width, frame.height, frame.stride, frame.payload
                            )
                        except (TypeError, ValueError, OverflowError):
                            self.mailbox.replace(MosaicPreviewFrame(
                                None, time.monotonic(), "MOSAIC PREVIEW IMAGE CONVERSION FAILED"), sequence)
                        else:
                            image_ready_ns = time.monotonic_ns()
                            self.mailbox.replace(MosaicPreviewFrame(
                                image, time.monotonic(), None, frame.fps,
                                producer_published_monotonic_ns=frame.timestamp_ns,
                                ipc_read_completed_monotonic_ns=read_completed_ns,
                                owned_image_ready_monotonic_ns=image_ready_ns), sequence)
                self.stop_event.wait(self.poll_interval_sec)
        finally:
            reader.close()


class MosaicPreviewDialog(QDialog):
    """Nonblocking, latest-frame viewer with a visible stale/offline state."""

    STALE_AFTER_SEC = MOSAIC_STALE_AFTER_SEC

    def __init__(self, parent=None, path: str = MOSAIC_PREVIEW_PATH) -> None:
        super().__init__(parent)
        self.setWindowTitle("DeepStream 6-Camera Mosaic Preview")
        self.resize(1280, 500)
        self._mailbox = LatestFrameMailbox()
        self._reader = _MosaicReaderThread(self._mailbox, path)
        self._last_painted_sequence = 0
        self._stale_shown = False

        self._image_label = QLabel("MOSAIC PREVIEW OFFLINE · waiting for DeepStream")
        self._image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._image_label.setMinimumSize(640, 360)
        self._image_label.setStyleSheet("background:#111;color:#ddd;font-size:18px")
        layout = QVBoxLayout(self)
        layout.addWidget(self._image_label)

        self._timer = QTimer(self)
        self._timer.setInterval(50)
        self._timer.timeout.connect(self._refresh)
        self._reader.start()
        self._timer.start()

    def _refresh(self) -> None:
        state, sequence, _replacements = self._mailbox.snapshot()
        frame = state
        if frame is not None and frame.error:
            self._image_label.clear()
            self._image_label.setText(frame.error)
            self._stale_shown = True
            return
        if (mosaic_frame_state(frame, time.monotonic(), self.STALE_AFTER_SEC) == "fresh"
                and frame is not None and frame.image is not None):
            image = frame.image
            if sequence != self._last_painted_sequence:
                pixmap = QPixmap.fromImage(image)
                display_size = aspect_fit_size(
                    image.width(), image.height(),
                    self._image_label.width(), self._image_label.height(),
                )
                self._image_label.setPixmap(pixmap.scaled(
                    QSize(*display_size), Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                ))
                self._last_painted_sequence = sequence
            self._stale_shown = False
            return
        if not self._stale_shown:
            self._image_label.clear()
            self._image_label.setText(
                "MOSAIC PREVIEW STALE · no complete frame received in 1.5 seconds"
                if frame is not None and frame.image is not None
                else "MOSAIC PREVIEW OFFLINE · waiting for DeepStream"
            )
            self._stale_shown = True

    def closeEvent(self, event) -> None:  # noqa: N802
        self._timer.stop()
        self._reader.stop()
        self._reader.join(timeout=1.0)
        super().closeEvent(event)
