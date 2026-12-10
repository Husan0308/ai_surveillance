from __future__ import annotations

import fcntl
import json
import os
import stat
import threading
import time

import pytest

from services.camera_v11.mosaic_preview_ipc_v1 import (
    DEFAULT_PUBLISH_RATE_FPS,
    MOSAIC_HEIGHT,
    MOSAIC_PAYLOAD_SIZE,
    MOSAIC_PREVIEW_PATH,
    MOSAIC_SOURCE_TO_CAMERA,
    MOSAIC_STRIDE,
    MOSAIC_WIDTH,
    aspect_fit_size,
    LatestFrameMailbox,
    MosaicPreviewSlot,
    camera_label,
    feature_enabled,
    mosaic_label_layout,
    pack_bgrx_rows,
    tile_rect,
)
from services.camera_v11.ui_preview_ipc_v1 import (
    HEADER_SIZE,
    HEADER_V4,
    HEADER_V5_EXT,
    HEADER_SIZE_V5,
    MAGIC,
    PreviewFrameReader,
    PreviewFrameWriter,
    VERSION,
)


def _write_fullscreen_v5(path, snapshot, *, sequence=1, pts_ns=123456,
                         source_frame_num=12, timestamp_ns=None):
    width = height = 2
    stride = width * 4
    payload_size = stride * height
    timestamp_ns = timestamp_ns or time.monotonic_ns()
    metadata = json.dumps(snapshot, separators=(",", ":")).encode("utf-8")
    raw = bytearray(HEADER_SIZE_V5 + payload_size)
    header = HEADER_V4.pack(
        MAGIC, 5, sequence, timestamp_ns, width, height, stride, payload_size,
        0, 0, 0, 0, pts_ns, 0, source_frame_num, 0,
    )
    raw[:len(header)] = header
    raw[92:92 + HEADER_V5_EXT.size] = HEADER_V5_EXT.pack(
        0, 0, 0, source_frame_num, len(metadata),
    )
    raw[128:128 + len(metadata)] = metadata
    raw[HEADER_SIZE_V5:] = bytes(payload_size)
    path.write_bytes(raw)
    os.chmod(path, 0o600)


def _v2_fullscreen_snapshot(source_generation=0, *, source_id=0,
                            source_frame_num=12, pts_ns=123456):
    generation_valid = source_generation is not None
    source_generation_value = source_generation if generation_valid else None
    row = {
        "camera_id": f"CAM-{source_id + 1:02d}", "source_id": source_id,
        "frame_num": source_frame_num, "source_frame_num": source_frame_num,
        "pts_ns": pts_ns, "source_generation_valid": generation_valid,
        "source_generation": source_generation_value,
    }
    return {
        "snapshot_schema_version": 2,
        "camera_id": f"CAM-{source_id + 1:02d}", "source_id": source_id,
        "pts_ns": pts_ns, "source_pts_valid": True,
        "frame_num": source_frame_num, "source_frame_num": source_frame_num,
        "source_frame_num_valid": True, "source_frame_sequence": 9,
        "selection_generation": 3,
        "source_generation_valid": generation_valid,
        "source_generation": source_generation_value,
        "source_identity_stage": "post_tracker_pre_tiler",
        "identity_correlation": "gst_buffer_pts_exact",
        "objects": [dict(row)], "fullscreen_objects": [dict(row)],
    }


@pytest.mark.parametrize("source_id,expected", list(enumerate(
    ("CAM-01", "CAM-02", "CAM-03", "CAM-04", "CAM-05", "CAM-06")
)))
def test_zero_based_source_id_maps_to_human_camera_label(source_id, expected):
    assert camera_label(source_id) == expected


@pytest.mark.parametrize("source_id", (-1, 6, 99))
def test_camera_label_rejects_non_six_source_indices(source_id):
    with pytest.raises(ValueError):
        camera_label(source_id)


def test_source_order_maps_to_three_by_two_tile_rectangles():
    assert [tile_rect(i) for i in range(6)] == [
        (0, 0, 640, 360), (640, 0, 640, 360), (1280, 0, 640, 360),
        (0, 360, 640, 360), (640, 360, 640, 360), (1280, 360, 640, 360),
    ]
    assert tile_rect(5, 1919, 719) == (1279, 359, 640, 360)
    assert MOSAIC_WIDTH == 1920 and MOSAIC_HEIGHT == 720
    assert all(width / height == 16 / 9 for _x, _y, width, height in map(tile_rect, range(6)))


def test_six_labels_have_one_valid_source_mapping_and_unique_tile_positions():
    manifest_mapping = {source_id: camera_id for source_id, camera_id in MOSAIC_SOURCE_TO_CAMERA.items()}
    labels = mosaic_label_layout(manifest_mapping)
    assert labels == (
        (0, "CAM-01", 12, 10), (1, "CAM-02", 652, 10), (2, "CAM-03", 1292, 10),
        (3, "CAM-04", 12, 370), (4, "CAM-05", 652, 370), (5, "CAM-06", 1292, 370),
    )
    assert len({camera_id for _source_id, camera_id, _x, _y in labels}) == 6
    assert len({(x, y) for _source_id, _camera_id, x, y in labels}) == 6


@pytest.mark.parametrize("source_mapping", [
    {0: "CAM-01", 1: "CAM-02", 2: "CAM-03", 3: "CAM-04", 4: "CAM-05"},
    {0: "CAM-01", 1: "CAM-02", 2: "CAM-03", 3: "CAM-04", 4: "CAM-05", 7: "CAM-06"},
    {0: "CAM-02", 1: "CAM-01", 2: "CAM-03", 3: "CAM-04", 4: "CAM-05", 5: "CAM-06"},
])
def test_label_layout_rejects_unverified_or_swapped_source_mapping(source_mapping):
    with pytest.raises(ValueError, match="verified six-camera manifest"):
        mosaic_label_layout(source_mapping)


def test_mosaic_ui_aspect_fit_preserves_1920_by_720_ratio():
    assert aspect_fit_size(1920, 720, 1280, 720) == (1280, 480)
    assert aspect_fit_size(1920, 720, 640, 360) == (640, 240)
    assert aspect_fit_size(1920, 720, 1280, 500) == (1280, 480)
    with pytest.raises(ValueError):
        aspect_fit_size(1920, 720, 0, 500)


def test_padded_bgrx_rows_are_packed_without_padding():
    # Two 8-byte pixels per row, with four padding bytes after each row.
    source = bytes(range(8)) + b"PAD!" + bytes(range(10, 18)) + b"TAIL"
    packed = pack_bgrx_rows(source, width=2, height=2, source_stride=12,
                            expected_width=2, expected_height=2)
    assert packed == bytes(range(8)) + bytes(range(10, 18))
    assert len(packed) == 16


@pytest.mark.parametrize("args", [
    (3, 2, 12, 24),  # wrong width for requested mosaic contract
    (2, 2, 7, 16),   # short row stride
    (2, 2, 8, 15),   # truncated backing buffer
])
def test_invalid_bgrx_layouts_fail_closed(args):
    width, height, stride, size = args
    with pytest.raises(ValueError):
        pack_bgrx_rows(bytes(size), width=width, height=height, source_stride=stride,
                       expected_width=2, expected_height=2)


def test_slot_uses_private_existing_v4_protocol_and_cleans_only_its_inode(tmp_path):
    path = tmp_path / "mosaic.bin"
    slot = MosaicPreviewSlot(path).create()
    try:
        metadata = path.stat()
        assert stat.S_IMODE(metadata.st_mode) == 0o600
        assert metadata.st_size == HEADER_SIZE + MOSAIC_PAYLOAD_SIZE
        with path.open("rb") as stream:
            raw = stream.read(HEADER_SIZE)
        fields = HEADER_V4.unpack(raw[:HEADER_V4.size])
        assert fields[0] == MAGIC and fields[1] == VERSION == 4
        assert fields[4:8] == (MOSAIC_WIDTH, MOSAIC_HEIGHT, MOSAIC_STRIDE, MOSAIC_PAYLOAD_SIZE)
        reader = PreviewFrameReader(str(path))
        try:
            assert reader.read_latest() is None  # sequence zero is not a frame
        finally:
            reader.close()
    finally:
        slot.close()
    assert not path.exists()


def test_slot_cleanup_removes_only_a_released_owned_producer_lock(tmp_path):
    directory = tmp_path / "private-slot"
    path = directory / "preview-v1.bin"
    slot = MosaicPreviewSlot(path).create()
    lock_path = directory / "preview-v1.producer-lock"
    lock_fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
    os.close(lock_fd)
    slot.close()
    assert not path.exists()
    assert not directory.exists()


def test_slot_cleanup_preserves_a_lock_held_by_a_live_producer(tmp_path):
    directory = tmp_path / "private-slot"
    path = directory / "preview-v1.bin"
    slot = MosaicPreviewSlot(path).create()
    lock_path = directory / "preview-v1.producer-lock"
    lock_fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
    fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        slot.close()
        assert not path.exists()
        assert lock_path.exists()
        assert directory.exists()
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)
        slot.close()
    assert not lock_path.exists()
    assert not directory.exists()


def test_reader_accepts_atomic_published_frame_and_v4_dimensions(tmp_path):
    path = str(tmp_path / "mosaic-preview.bin")
    width, height = 4, 2
    writer = PreviewFrameWriter(path, width, height)
    reader = PreviewFrameReader(path)
    try:
        payload = bytes(range(width * height * 4))
        assert writer.publish(payload) == 1
        frame = reader.read_latest()
        assert frame is not None
        assert (frame.width, frame.height, frame.stride) == (width, height, width * 4)
        assert frame.payload == payload
        assert frame.sequence == 1
    finally:
        reader.close()
        writer.close()


def test_v4_reader_accepts_new_1920x720_mosaic_geometry(tmp_path):
    path = str(tmp_path / "preview-1920x720.bin")
    writer = PreviewFrameWriter(path, MOSAIC_WIDTH, MOSAIC_HEIGHT, MOSAIC_STRIDE)
    reader = PreviewFrameReader(path)
    try:
        writer.publish(bytes(MOSAIC_PAYLOAD_SIZE))
        frame = reader.read_latest()
        assert frame is not None
        assert (frame.width, frame.height, frame.stride) == (
            MOSAIC_WIDTH, MOSAIC_HEIGHT, MOSAIC_STRIDE
        )
        assert len(frame.payload) == MOSAIC_PAYLOAD_SIZE
    finally:
        reader.close()
        writer.close()


def test_reader_nonblocking_lock_skips_busy_publication_without_closing(tmp_path):
    path = str(tmp_path / "preview.bin")
    writer = PreviewFrameWriter(path, 2, 2)
    reader = PreviewFrameReader(path)
    try:
        writer.publish(bytes(16))
        fcntl.flock(writer.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        start = time.monotonic()
        assert reader.read_latest(nonblocking_lock=True) is None
        assert time.monotonic() - start < 0.2
        fcntl.flock(writer.fd, fcntl.LOCK_UN)
        assert reader.read_latest().payload == bytes(16)
    finally:
        reader.close()
        writer.close()


def test_atomic_publication_never_exposes_a_torn_frame(tmp_path):
    path = str(tmp_path / "preview.bin")
    writer = PreviewFrameWriter(path, 16, 16)
    reader = PreviewFrameReader(path)
    errors: list[bytes] = []
    done = threading.Event()

    def produce():
        for index in range(160):
            writer.publish(bytes([0xA5 if index & 1 else 0x5A]) * (16 * 16 * 4))
        done.set()

    thread = threading.Thread(target=produce)
    try:
        thread.start()
        while not done.is_set():
            frame = reader.read_latest()
            if frame is not None and len(set(frame.payload)) != 1:
                errors.append(frame.payload)
        thread.join(timeout=2)
        assert not thread.is_alive()
        assert not errors
    finally:
        done.set()
        reader.close()
        writer.close()


def test_reader_detects_stale_and_restarted_producer(tmp_path):
    path = str(tmp_path / "preview.bin")
    first = PreviewFrameWriter(path, 2, 2)
    reader = PreviewFrameReader(path)
    first.publish(bytes([1]) * 16, timestamp_ns=time.monotonic_ns() - 2_000_000_000)
    assert reader.read_latest(max_age_sec=0.5) is None
    first.publish(bytes([1]) * 16)
    assert reader.read_latest().payload == bytes([1]) * 16
    first.close(unlink=False)
    second = PreviewFrameWriter(path, 2, 2)
    try:
        second.publish(bytes([2]) * 16)
        frame = reader.read_latest(after_sequence=2)
        assert frame is not None and frame.sequence == 1 and frame.payload == bytes([2]) * 16
    finally:
        reader.close()
        second.close()


@pytest.mark.parametrize("source_generation", (0, 1, 2))
@pytest.mark.parametrize("source_id", range(6))
def test_fullscreen_v5_reader_preserves_exact_frame_source_generation(
        tmp_path, source_id, source_generation):
    path = tmp_path / f"fullscreen-{source_id}-{source_generation}.bin"
    _write_fullscreen_v5(
        path, _v2_fullscreen_snapshot(source_generation, source_id=source_id)
    )
    reader = PreviewFrameReader(str(path))
    try:
        frame = reader.read_latest()
        assert frame is not None
        assert frame.source_generation_valid is True
        assert frame.source_generation == source_generation
        assert frame.tracker_snapshot["source_generation"] == source_generation
        assert frame.tracker_snapshot["source_id"] == source_id
        assert frame.tracker_snapshot["camera_id"] == f"CAM-{source_id + 1:02d}"
        assert frame.tracker_snapshot["selection_generation"] == 3
    finally:
        reader.close()


def test_legacy_fullscreen_snapshot_remains_readable_without_invented_generation(tmp_path):
    snapshot = _v2_fullscreen_snapshot(0)
    snapshot.pop("snapshot_schema_version")
    snapshot.pop("source_generation_valid")
    snapshot.pop("source_generation")
    for key in ("objects", "fullscreen_objects"):
        snapshot[key] = []
    path = tmp_path / "fullscreen-legacy.bin"
    _write_fullscreen_v5(path, snapshot)
    reader = PreviewFrameReader(str(path))
    try:
        frame = reader.read_latest()
        assert frame is not None
        assert frame.source_generation_valid is False
        assert frame.source_generation is None
    finally:
        reader.close()


@pytest.mark.parametrize("mutate", [
    lambda row: row.update(source_generation=True),
    lambda row: row.update(source_generation=(1 << 64)),
    lambda row: row.update(source_generation_valid=1),
    lambda row: row.pop("source_generation"),
    lambda row: row.update(source_generation_valid=False, source_generation=0),
    lambda row: row.update(snapshot_schema_version=3),
    lambda row: row.update(snapshot_schema_version=None),
    lambda row: row.update(source_id=True),
    lambda row: row.update(camera_id="CAM-02"),
    lambda row: row.update(pts_ns=123457),
    lambda row: row["objects"][0].update(source_generation=1),
])
def test_fullscreen_v5_rejects_malformed_or_mismatched_generation_provenance(
        tmp_path, mutate):
    snapshot = _v2_fullscreen_snapshot(0)
    mutate(snapshot)
    path = tmp_path / "fullscreen-invalid.bin"
    _write_fullscreen_v5(path, snapshot)
    reader = PreviewFrameReader(str(path))
    try:
        assert reader.read_latest() is None
    finally:
        reader.close()


def test_latest_mailbox_replaces_stale_frames_and_stays_bounded():
    mailbox = LatestFrameMailbox()
    assert mailbox.snapshot() == (None, 0, 0)
    mailbox.replace("frame-1", 1)
    mailbox.replace("frame-2", 2)
    mailbox.replace("frame-3", 3)
    assert mailbox.snapshot() == ("frame-3", 3, 2)


def test_mosaic_feature_is_disabled_by_default_and_rate_is_ten_fps(monkeypatch):
    monkeypatch.delenv("V11_UI_MOSAIC_PREVIEW_ENABLED", raising=False)
    assert not feature_enabled()
    assert not feature_enabled("true")
    assert feature_enabled("1")
    assert DEFAULT_PUBLISH_RATE_FPS == 10
    assert MOSAIC_PREVIEW_PATH.endswith("/ai-surveillance-mosaic-preview/preview-v1.bin")
