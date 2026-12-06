"""Six-camera DeepStream mosaic helpers for the existing V11 preview IPC.

The on-disk protocol remains ``ui_preview_ipc_v1`` (version 4). This module
only defines the six-camera mosaic's private slot, fixed output geometry and
frame validation helpers; it does not open cameras or create a video source.
"""
from __future__ import annotations

import fcntl
import os
import stat
import threading
from pathlib import Path

from services.camera_v11.ui_preview_ipc_v1 import (
    HEADER_SIZE, HEADER_SIZE_V5, HEADER_V4, HEADER_V5_EXT, MAGIC, VERSION,
)


MOSAIC_CAMERA_IDS = tuple(f"CAM-{index:02d}" for index in range(1, 7))
MOSAIC_SOURCE_TO_CAMERA = {source_id: camera_id for source_id, camera_id in enumerate(MOSAIC_CAMERA_IDS)}
MOSAIC_WIDTH = 1920
MOSAIC_HEIGHT = 720
MOSAIC_COLUMNS = 3
MOSAIC_ROWS = 2
MOSAIC_CHANNELS = 4  # BGRx, consumed by Qt as RGB32 on the supported little-endian host.
MOSAIC_STRIDE = MOSAIC_WIDTH * MOSAIC_CHANNELS
MOSAIC_PAYLOAD_SIZE = MOSAIC_STRIDE * MOSAIC_HEIGHT
MOSAIC_PREVIEW_PATH = "/dev/shm/ai-surveillance-mosaic-preview/preview-v1.bin"
MOSAIC_FULLSCREEN_PREVIEW_PATH = "/dev/shm/ai-surveillance-mosaic-preview/fullscreen-v1.bin"
MOSAIC_FULLSCREEN_REQUEST_PATH = "/dev/shm/ai-surveillance-mosaic-preview/fullscreen-request-v1"
CONTAINER_MOSAIC_PREVIEW_DIR = "/run/mosaic-preview"
CONTAINER_MOSAIC_PREVIEW_PATH = f"{CONTAINER_MOSAIC_PREVIEW_DIR}/preview-v1.bin"
CONTAINER_MOSAIC_FULLSCREEN_PREVIEW_PATH = f"{CONTAINER_MOSAIC_PREVIEW_DIR}/fullscreen-v1.bin"
CONTAINER_MOSAIC_FULLSCREEN_REQUEST_PATH = f"{CONTAINER_MOSAIC_PREVIEW_DIR}/fullscreen-request-v1"
MOSAIC_FULLSCREEN_WIDTH = 1920
MOSAIC_FULLSCREEN_HEIGHT = 1080
DEFAULT_PUBLISH_RATE_FPS = 10
MAX_PUBLISH_RATE_FPS = 20
MOSAIC_STALE_AFTER_SEC = 1.5
MOSAIC_WALL_FEATURE_ENV = "V11_UI_MOSAIC_WALL_ENABLED"


def camera_label(source_id: int) -> str:
    """Map the six-source DeepStream index to its operator-facing label."""
    index = int(source_id)
    if index not in MOSAIC_SOURCE_TO_CAMERA:
        raise ValueError("mosaic source_id must be in the fixed six-camera range 0..5")
    return MOSAIC_SOURCE_TO_CAMERA[index]


def tile_rect(source_id: int, width: int = MOSAIC_WIDTH, height: int = MOSAIC_HEIGHT,
              columns: int = MOSAIC_COLUMNS, rows: int = MOSAIC_ROWS) -> tuple[int, int, int, int]:
    """Return a source-order tile rectangle using integer edge partitioning."""
    index = int(source_id)
    width, height, columns, rows = map(int, (width, height, columns, rows))
    if index < 0 or index >= 6 or width <= 0 or height <= 0 or columns != 3 or rows != 2:
        raise ValueError("expected a valid six-source 3x2 mosaic")
    column, row = index % columns, index // columns
    left, right = column * width // columns, (column + 1) * width // columns
    top, bottom = row * height // rows, (row + 1) * height // rows
    return left, top, right - left, bottom - top


def mosaic_label_layout(source_mapping: dict[int, str]) -> tuple[tuple[int, str, int, int], ...]:
    """Return one validated camera label position per row-major mosaic tile.

    The mapping is supplied by the six-source manifest (source index paired
    with camera ID); it is validated rather than inferred from list length.
    Returned entries are ``(source_id, camera_id, x, y)`` in canvas pixels.
    """
    if (set(source_mapping) != set(MOSAIC_SOURCE_TO_CAMERA)
            or any(type(source_id) is not int for source_id in source_mapping)
            or source_mapping != MOSAIC_SOURCE_TO_CAMERA):
        raise ValueError("source mapping must match the verified six-camera manifest")
    positions = []
    for source_id, camera_id in MOSAIC_SOURCE_TO_CAMERA.items():
        left, top, _width, _height = tile_rect(source_id)
        positions.append((source_id, camera_id, left + 12, top + 10))
    return tuple(positions)


def aspect_fit_size(source_width: int, source_height: int,
                    target_width: int, target_height: int) -> tuple[int, int]:
    """Fit an image inside a UI box without changing its aspect ratio."""
    source_width, source_height, target_width, target_height = map(
        int, (source_width, source_height, target_width, target_height)
    )
    if min(source_width, source_height, target_width, target_height) <= 0:
        raise ValueError("image and target dimensions must be positive")
    scale = min(target_width / source_width, target_height / source_height)
    return max(1, int(source_width * scale)), max(1, int(source_height * scale))


def pack_bgrx_rows(payload: bytes | bytearray | memoryview, *, width: int, height: int,
                   source_stride: int, expected_width: int = MOSAIC_WIDTH,
                   expected_height: int = MOSAIC_HEIGHT) -> bytes:
    """Validate BGRx geometry and remove row padding for the v1 IPC slot."""
    width, height, source_stride = int(width), int(height), int(source_stride)
    if (width != expected_width or height != expected_height or width <= 0 or height <= 0
            or source_stride < width * MOSAIC_CHANNELS):
        raise ValueError("unsupported mosaic dimensions or BGRx stride")
    view = memoryview(payload)
    if view.format != "B" or view.ndim != 1:
        view = view.cast("B")
    required = source_stride * height
    if required <= 0 or view.nbytes < required:
        raise ValueError("mosaic buffer is shorter than its declared stride and height")
    packed_stride = width * MOSAIC_CHANNELS
    if source_stride == packed_stride:
        return bytes(view[:packed_stride * height])
    packed = bytearray(packed_stride * height)
    for row in range(height):
        source_start = row * source_stride
        target_start = row * packed_stride
        packed[target_start:target_start + packed_stride] = view[source_start:source_start + packed_stride]
    return bytes(packed)


def feature_enabled(value: str | None = None) -> bool:
    """The UI feature stays off unless explicitly enabled with value ``1``."""
    if value is None:
        value = os.environ.get("V11_UI_MOSAIC_PREVIEW_ENABLED", "")
    return str(value).strip() == "1"


def wall_feature_enabled(value: str | None = None) -> bool:
    """Opt in to splitting the shared DeepStream mosaic into CameraWall tiles."""
    if value is None:
        value = os.environ.get(MOSAIC_WALL_FEATURE_ENV, "")
    return str(value).strip() == "1"


class LatestFrameMailbox:
    """Thread-safe one-frame handoff; publishing replaces stale queued work."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._value = None
        self._sequence = 0
        self._replacements = 0

    def replace(self, value, sequence: int) -> None:
        with self._lock:
            if self._value is not None:
                self._replacements += 1
            self._value = value
            self._sequence = int(sequence)

    def snapshot(self):
        with self._lock:
            return self._value, self._sequence, self._replacements


class MosaicPreviewSlot:
    """Exclusive, private host-side slot used as a Docker bind-mount target."""

    def __init__(self, path: str | Path = MOSAIC_PREVIEW_PATH, *,
                 width: int = MOSAIC_WIDTH, height: int = MOSAIC_HEIGHT,
                 version: int = VERSION) -> None:
        self.path = Path(path)
        self.width = int(width)
        self.height = int(height)
        self.stride = self.width * MOSAIC_CHANNELS
        self.version = int(version)
        if (self.width <= 0 or self.height <= 0 or self.version not in (4, 5)
                or (self.version == 5 and (self.width, self.height) !=
                    (MOSAIC_FULLSCREEN_WIDTH, MOSAIC_FULLSCREEN_HEIGHT))):
            raise ValueError("unsupported private preview slot geometry or IPC version")
        self.header_size = HEADER_SIZE_V5 if self.version == 5 else HEADER_SIZE
        self.payload_size = self.stride * self.height
        self.lock_path = self.path.with_name(f"{self.path.stem}.producer-lock")
        self.fd: int | None = None
        self._identity: tuple[int, int] | None = None
        self._created_parent = False

    def create(self) -> "MosaicPreviewSlot":
        try:
            self.path.parent.mkdir(mode=0o700)
            self._created_parent = True
        except FileExistsError:
            pass
        parent_info = self.path.parent.lstat()
        if (not stat.S_ISDIR(parent_info.st_mode) or parent_info.st_uid != os.getuid()
                or stat.S_IMODE(parent_info.st_mode) != 0o700):
            raise PermissionError("mosaic preview directory must be owned by this user with mode 0700")
        flags = os.O_CREAT | os.O_EXCL | os.O_RDWR | os.O_CLOEXEC
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        try:
            fd = os.open(self.path, flags, 0o600)
        except Exception:
            if self._created_parent:
                try:
                    self.path.parent.rmdir()
                except OSError:
                    pass
                self._created_parent = False
            raise
        try:
            os.fchmod(fd, 0o600)
            os.ftruncate(fd, self.header_size + self.payload_size)
            header = HEADER_V4.pack(
                MAGIC, self.version, 0, 0, self.width, self.height, self.stride,
                self.payload_size, 0, 0, 0, 0, 0, 0, 0, 0,
            )
            if self.version == 5:
                header += HEADER_V5_EXT.pack(0, 0, 0, 0, 0)
            packed_header = header + bytes(self.header_size - len(header))
            if os.pwrite(fd, packed_header, 0) != len(packed_header):
                raise OSError("short write while initializing mosaic preview slot")
            info = os.fstat(fd)
            if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                    or stat.S_IMODE(info.st_mode) != 0o600
                    or info.st_size != self.header_size + self.payload_size):
                raise OSError("mosaic preview slot failed private-file validation")
            self.fd = fd
            self._identity = (info.st_dev, info.st_ino)
            return self
        except Exception:
            os.close(fd)
            try:
                self.path.unlink()
            except OSError:
                pass
            if self._created_parent:
                try:
                    self.path.parent.rmdir()
                except OSError:
                    pass
                self._created_parent = False
            raise

    def close(self, *, unlink: bool = True) -> None:
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None
        if unlink and self._identity is not None:
            try:
                info = self.path.lstat()
                if (info.st_dev, info.st_ino) == self._identity and stat.S_ISREG(info.st_mode):
                    self.path.unlink()
            except OSError:
                pass
        if unlink:
            lock_path = self.lock_path
            lock_fd = None
            lock_acquired = False
            try:
                lock_fd = os.open(
                    lock_path, os.O_RDWR | os.O_CLOEXEC | getattr(os, "O_NOFOLLOW", 0)
                )
                lock_info = os.fstat(lock_fd)
                if (stat.S_ISREG(lock_info.st_mode) and lock_info.st_uid == os.getuid()
                        and stat.S_IMODE(lock_info.st_mode) == 0o600):
                    fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    lock_acquired = True
                    path_info = lock_path.lstat()
                    if (path_info.st_dev, path_info.st_ino) == (lock_info.st_dev, lock_info.st_ino):
                        # Keep the exclusive lock until after unlink so a released,
                        # test-owned lock cannot be mistaken for a live producer.
                        lock_path.unlink()
            except (FileNotFoundError, BlockingIOError, OSError):
                pass
            finally:
                if lock_fd is not None:
                    if lock_acquired:
                        try:
                            fcntl.flock(lock_fd, fcntl.LOCK_UN)
                        except OSError:
                            pass
                    os.close(lock_fd)
            if self._created_parent:
                try:
                    self.path.parent.rmdir()
                    self._created_parent = False
                except FileNotFoundError:
                    self._created_parent = False
                except OSError:
                    pass
        self._identity = None

    def __enter__(self) -> "MosaicPreviewSlot":
        return self.create()

    def __exit__(self, *_exc) -> None:
        self.close()


class FullscreenPreviewSlot(MosaicPreviewSlot):
    """Private single-source 1920×1080 v5 slot for selected-source fullscreen."""

    def __init__(self, path: str | Path = MOSAIC_FULLSCREEN_PREVIEW_PATH) -> None:
        super().__init__(path, width=MOSAIC_FULLSCREEN_WIDTH,
                         height=MOSAIC_FULLSCREEN_HEIGHT, version=5)
