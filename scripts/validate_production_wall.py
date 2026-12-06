"""Opt-in evidence runner for the actual production MainWindow on a real display."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import sys
import time

from PySide6.QtCore import QBuffer, QIODevice, QPoint, QRect, QThread, QTimer
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QApplication
from services.frontend.app.main import MainWindow
from services.camera_v11.mosaic_preview_ipc_v1 import MOSAIC_CAMERA_IDS, MOSAIC_STALE_AFTER_SEC
from services.camera_v11.mosaic_preview_ipc_v1 import tile_rect
from services.frontend.app.mosaic_preview import mosaic_frame_state


EXPECTED_FULLSCREEN_CAMERA_IDS = tuple(f"CAM-{index:02d}" for index in range(1, 7))
PIXEL_PROVENANCE_CAMERA_ID = "CAM-05"
PIXEL_PROVENANCE_SEQUENCE_INTERVAL = 100
PIXEL_PROVENANCE_MAX_SAMPLES = 12
PIXEL_PROVENANCE_POINTS = tuple(
    ((column + 0.5) * 0.70 / 8 + 0.25,
     (row + 0.5) * 0.62 / 8 + 0.27)
    for row in range(8) for column in range(8)
)


def _pixel_sample_evidence(image, *, camera_id: str, stage: str,
                           publication_sequence: int, observed_monotonic_ns: int,
                           sample_rect: QRect | None = None,
                           tile_rect_value: tuple[int, int, int, int] | None = None) -> dict:
    """Return bounded point samples and statistics without saving frame pixels."""
    if image is None or image.isNull():
        return {"status": "UNAVAILABLE", "reason": "IMAGE_MISSING"}
    if stage == "qt_painted_widget" and sample_rect is None:
        return {"status": "UNAVAILABLE", "reason": "DISPLAYED_RECT_UNAVAILABLE"}
    rect = sample_rect or QRect(0, 0, image.width(), image.height())
    rect = rect.intersected(QRect(0, 0, image.width(), image.height()))
    if rect.isEmpty():
        return {"status": "UNAVAILABLE", "reason": "SAMPLE_RECT_EMPTY"}
    # The stable interior grid avoids the OSD camera label at the top-left.
    # Person-box masking is supplied by native per-frame metadata when present;
    # IPC v4 alone does not carry that mask, so this UI record stays UNMATCHED.
    samples = []
    rgb_bytes = bytearray()
    luma = []
    for point_index, (x_ratio, y_ratio) in enumerate(PIXEL_PROVENANCE_POINTS):
        x = rect.x() + min(rect.width() - 1, round(x_ratio * (rect.width() - 1)))
        y = rect.y() + min(rect.height() - 1, round(y_ratio * (rect.height() - 1)))
        color = image.pixelColor(x, y)
        rgb = [color.red(), color.green(), color.blue()]
        samples.append({
            "index": point_index, "x": x, "y": y,
            "tile_normalized_xy": [round(x_ratio, 6), round(y_ratio, 6)],
            "rgb": rgb,
        })
        rgb_bytes.extend(rgb)
        luma.append(0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2])
    mean = sum(luma) / len(luma)
    variance = sum((value - mean) ** 2 for value in luma) / len(luma)
    return {
        "status": "SAMPLED",
        "stage": stage,
        "camera_id": camera_id,
        "source_id": MOSAIC_CAMERA_IDS.index(camera_id),
        "publication_sequence": int(publication_sequence),
        "observed_monotonic_ns": int(observed_monotonic_ns),
        "dimensions": [image.width(), image.height()],
        "format": str(image.format().name),
        "sample_rect": [rect.x(), rect.y(), rect.width(), rect.height()],
        "tile_rect": list(tile_rect_value) if tile_rect_value is not None else None,
        "sample_points": samples,
        "sample_count": len(samples),
        "unmasked_mean_luma": round(mean, 4),
        "unmasked_luma_stddev": round(variance ** 0.5, 4),
        "unmasked_minimum_luma": round(min(luma), 4),
        "unmasked_maximum_luma": round(max(luma), 4),
        "unmasked_fraction_luma_above_8": round(
            sum(value > 8 for value in luma) / len(luma), 6
        ),
        "sample_fingerprint_sha256": hashlib.sha256(rgb_bytes).hexdigest(),
        "source_frame_identity": "JOIN_NATIVE_BY_PUBLICATION_SEQUENCE",
        "overlay_mask": "NATIVE_RECTANGLE_MASK_JOIN_REQUIRED",
    }


def _open_private_sequence_log(path: Path):
    """Create a fresh verifier log without following links and force mode 0600."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags, 0o600)
    try:
        os.fchmod(fd, 0o600)
        return os.fdopen(fd, "w", encoding="utf-8", buffering=1)
    except BaseException:
        os.close(fd)
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def pixel_provenance_sequence_state(current_sequence: int, target_sequence: int) -> str:
    """Classify exact IPC sequence availability; never substitute a nearby frame."""
    current_sequence, target_sequence = int(current_sequence), int(target_sequence)
    if target_sequence <= 0 or current_sequence < 0:
        return "INVALID"
    if current_sequence < target_sequence:
        return "WAIT"
    if current_sequence == target_sequence:
        return "MATCH"
    return "SKIPPED"


def fullscreen_preflight_error(window, output_value: str | None) -> str | None:
    """Return a stable error code unless the six-camera verifier UI is ready."""
    wall = getattr(window, "camera_wall", None)
    if wall is None or not getattr(wall, "mosaic_backed_preview", False):
        return "MOSAIC_WALL_DISABLED"
    if tuple(MOSAIC_CAMERA_IDS) != EXPECTED_FULLSCREEN_CAMERA_IDS:
        return "SOURCE_ID_MAPPING_INVALID"
    if tuple(getattr(wall, "tiles", {})) != EXPECTED_FULLSCREEN_CAMERA_IDS:
        return "CAMERA_IDS_INVALID"
    raw = (output_value or "").strip()
    if not raw:
        return "OUTPUT_PATH_MISSING"
    output = Path(raw)
    if not output.is_absolute() or not output.parent.is_dir() or os.path.lexists(output):
        return "OUTPUT_PATH_INVALID"
    try:
        parent = output.parent.stat()
    except OSError:
        return "OUTPUT_PATH_INVALID"
    if parent.st_uid != os.getuid() or parent.st_mode & 0o077:
        return "OUTPUT_PATH_NOT_PRIVATE"
    if not window.isVisible():
        return "CAMERA_WALL_NOT_VISIBLE"
    return None


def fresh_grid_frames(window, now: float) -> dict | None:
    """Check displayed card data; composite freshness is not RTSP source health."""
    wall = window.camera_wall
    if tuple(wall.tiles) != MOSAIC_CAMERA_IDS or wall.grid.count() != 6:
        return None
    if wall.mosaic_backed_preview:
        if (wall.mosaic_frame_state != "fresh" or wall.mosaic_last_sequence <= 0
                or mosaic_frame_state(wall.mosaic_last_frame, now) != "fresh"):
            return None
    rows = {}
    for index, (camera_id, tile) in enumerate(wall.tiles.items()):
        row, column = divmod(index, 3)
        if wall.grid.getItemPosition(wall.grid.indexOf(tile)) != (row, column, 1, 1):
            return None
        image = tile.current_image
        if image is None or image.isNull() or tile.last_version <= 0:
            return None
        if wall.mosaic_backed_preview:
            age = now - tile.last_frame_mono
            if (tile.mosaic_state != "fresh" or not 0 <= age <= MOSAIC_STALE_AFTER_SEC
                    or tile.last_version != wall.mosaic_last_sequence
                    or (image.width(), image.height()) != (640, 360)):
                return None
        elif not tile.is_connected():
            return None
        rows[camera_id] = {"sequence": tile.last_version,
                           "frame_age_seconds": now - tile.last_frame_mono}
    return rows


def _capture_widget(widget, *, capture_mode: str = "qt-widget", screen=None) -> tuple[QPixmap, dict]:
    """Capture a specific Qt widget; reject X11 pixels that do not match it."""
    if capture_mode not in {"qt-widget", "x11-window"}:
        raise ValueError("capture mode must be qt-widget or x11-window")
    reference = widget.grab()
    if reference.isNull():
        raise RuntimeError("target Qt widget capture failed")
    if capture_mode == "qt-widget":
        return reference, {"capture_kind": "qt_widget", "target_title": widget.window().windowTitle()}

    native_window = widget.window().windowHandle()
    target_screen = widget.window().screen() if screen is None else screen
    if native_window is None or target_screen is None:
        raise RuntimeError("target X11 window or screen unavailable")
    window_id = int(native_window.winId())
    captured = target_screen.grabWindow(window_id)
    if captured.isNull():
        raise RuntimeError("target X11 window capture failed")
    expected, actual = reference.toImage(), captured.toImage()
    if expected.size() != actual.size():
        raise RuntimeError("X11 capture size does not match target Qt widget")
    # Compare multiple client-area pixels so a wrong foreground window cannot
    # be accepted as Camera Wall evidence. The Qt-widget capture remains the
    # reference; X11 evidence is retained only when the targeted window agrees.
    points = ((0.10, 0.10), (0.50, 0.10), (0.90, 0.10),
              (0.10, 0.50), (0.50, 0.50), (0.90, 0.50),
              (0.10, 0.90), (0.50, 0.90), (0.90, 0.90))
    for x_ratio, y_ratio in points:
        x = min(expected.width() - 1, int(expected.width() * x_ratio))
        y = min(expected.height() - 1, int(expected.height() * y_ratio))
        if expected.pixelColor(x, y) != actual.pixelColor(x, y):
            raise RuntimeError("X11 capture pixels do not match the target Camera Wall widget")
    return captured, {"capture_kind": "x11_window", "target_title": widget.window().windowTitle(),
                      "target_window_id": window_id}


def _save_png_exclusive(pixmap: QPixmap, path: Path) -> None:
    encoded = QBuffer()
    encoded.open(QIODevice.OpenModeFlag.WriteOnly)
    if not pixmap.save(encoded, "PNG"):
        raise RuntimeError("target widget PNG encoding failed")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as output:
        output.write(bytes(encoded.data()))


def _tile_capture_pixel_evidence(window, capture_pixmap: QPixmap,
                                camera_id: str, tile) -> dict:
    """Sample the actual captured Qt video rectangle without classifying darkness.

    This is diagnostic evidence only. A dark/black scene can be valid camera
    content, so the result deliberately contains measurements rather than a
    pass/fail threshold.
    """
    image = tile.current_image
    display_size = tile.displayed_pixmap_size
    if (image is None or image.isNull() or display_size is None
            or display_size.isEmpty() or not tile.video.isVisibleTo(window)):
        return {"status": "unavailable", "error_code": "VIDEO_RECT_NOT_PAINTED"}

    left = max(0, (tile.video.width() - display_size.width()) // 2)
    top = max(0, (tile.video.height() - display_size.height()) // 2)
    visible_draw_rect = QRect(left, top, display_size.width(), display_size.height()).intersected(
        tile.video.visibleRegion().boundingRect()
    )
    if visible_draw_rect.isEmpty():
        return {"status": "unavailable", "error_code": "VIDEO_RECT_CLIPPED"}
    origin = tile.video.mapTo(window, visible_draw_rect.topLeft())
    dpr = max(0.1, float(capture_pixmap.devicePixelRatio()))
    rect = QRect(round(origin.x() * dpr), round(origin.y() * dpr),
                 round(visible_draw_rect.width() * dpr),
                 round(visible_draw_rect.height() * dpr))
    captured = capture_pixmap.toImage()
    rect = rect.intersected(QRect(0, 0, captured.width(), captured.height()))
    if rect.isEmpty():
        return {"status": "unavailable", "error_code": "VIDEO_RECT_OUTSIDE_CAPTURE"}

    # A fixed sparse grid bounds work to at most 2,304 samples per card.
    step_x = max(1, rect.width() // 64)
    step_y = max(1, rect.height() // 36)
    luma_values = []
    sampled_rgb = bytearray()
    unique_colors = set()
    for y in range(rect.top(), rect.bottom() + 1, step_y):
        for x in range(rect.left(), rect.right() + 1, step_x):
            color = captured.pixelColor(x, y)
            red, green, blue = color.red(), color.green(), color.blue()
            sampled_rgb.extend((red, green, blue))
            unique_colors.add((red, green, blue))
            luma_values.append(0.2126 * red + 0.7152 * green + 0.0722 * blue)
    if not luma_values:
        return {"status": "unavailable", "error_code": "NO_CAPTURE_PIXELS"}
    mean = sum(luma_values) / len(luma_values)
    variance = sum((value - mean) ** 2 for value in luma_values) / len(luma_values)
    return {
        "status": "sampled",
        "camera_id": camera_id,
        "mapped_source_id": MOSAIC_CAMERA_IDS.index(camera_id),
        "capture_rect_physical": [rect.x(), rect.y(), rect.width(), rect.height()],
        "video_widget_origin_logical": [origin.x(), origin.y()],
        "video_widget_size_logical": [tile.video.width(), tile.video.height()],
        "display_size_logical": [display_size.width(), display_size.height()],
        "window_size_logical": [window.width(), window.height()],
        "capture_size_physical": [captured.width(), captured.height()],
        "capture_device_pixel_ratio": dpr,
        "source_image_dimensions": [image.width(), image.height()],
        "sample_count": len(luma_values),
        "mean_luma_0_255": round(mean, 3),
        "luma_stddev": round(variance ** 0.5, 3),
        "fraction_luma_above_8": round(
            sum(value > 8 for value in luma_values) / len(luma_values), 6
        ),
        "distinct_sampled_rgb_values": len(unique_colors),
        "sample_fingerprint_sha256": hashlib.sha256(sampled_rgb).hexdigest(),
        "interpretation": "pixel measurements only; darkness is not a video-failure verdict",
    }


def capture_grid_screenshot(window, path: Path, *, screen=None,
                            capture_mode: str | None = None) -> dict | None:
    """Capture the six-card Camera Wall, never the currently active desktop app.

    The default is a direct Qt-widget image. ``x11-window`` retains genuine
    display capture while checking its pixels against the requested widget.
    A visible fullscreen dialog is left alone; its owner must close it and
    confirm grid restoration before asking for a grid screenshot.
    """
    if QThread.currentThread() != window.thread():
        raise RuntimeError("grid capture must run on the GUI thread")
    if fresh_grid_frames(window, time.monotonic()) is None:
        return None
    wall = window.camera_wall
    if any(tile.fullscreen_dialog is not None and tile.fullscreen_dialog.isVisible()
           for tile in wall.tiles.values()):
        return None
    if wall.mosaic_preview_window is not None and wall.mosaic_preview_window.isVisible():
        return None
    if not window.isMaximized() or not window.isVisible():
        window.showMaximized()
        return None
    for tile in wall.tiles.values():
        if not tile.video.isVisibleTo(window) or tile.video.visibleRegion().isEmpty():
            return None
        tile.video.repaint()  # Synchronous paint of its current owned QImage.
        if tile.displayed_pixmap_size is None or tile.displayed_pixmap_size.isEmpty():
            return None
    rows = fresh_grid_frames(window, time.monotonic())
    if rows is None:
        return None
    mode = capture_mode or ("x11-window" if screen is not None else "qt-widget")
    pixmap, capture_info = _capture_widget(window, capture_mode=mode, screen=screen)
    rows = fresh_grid_frames(window, time.monotonic())
    if rows is None or any(tile.fullscreen_dialog is not None and tile.fullscreen_dialog.isVisible()
                           for tile in wall.tiles.values()):
        return None
    for camera_id, tile in wall.tiles.items():
        rows[camera_id]["repainted_sequence"] = tile.last_version
        rows[camera_id]["qt_video_pixel_evidence"] = _tile_capture_pixel_evidence(
            window, pixmap, camera_id, tile
        )
    _save_png_exclusive(pixmap, path)
    return {"screenshot": str(path), "cameras": rows,
            "view": "main_3x2_grid", "source_health": "verify separately from pipeline telemetry",
            **capture_info}


def fullscreen_frame_pair(tile, camera_id: str, after_presentation_count: int = 0) -> tuple[dict, dict] | None:
    """Return two presented frames proving selected-source motion and metadata."""
    if (tile.camera_id != camera_id or tile.fullscreen_video is None
            or tile.fullscreen_dialog is None or not tile.fullscreen_dialog.isVisible()
            or tile.fullscreen_request_error is not None):
        return None
    expected_source_id = MOSAIC_CAMERA_IDS.index(camera_id)
    current = tile.fullscreen_current_frame or {}
    expected_generation = current.get("selection_generation")
    if (tile.mosaic_backed_preview
            and (type(expected_generation) is not int or expected_generation <= 0)):
        return None
    records = tile.fullscreen_video.presented_history[after_presentation_count:]
    valid = [record for record in records
             if record.get("camera_id") == camera_id
             and record.get("source_id") == expected_source_id
             and (record.get("width"), record.get("height")) == (1920, 1080)
             and isinstance(record.get("source_frame_sequence"), int)
             and record.get("source_frame_sequence", 0) > 0
             and record.get("source_identity_stage") == "post_tracker_pre_tiler"
             and record.get("identity_correlation") == "gst_buffer_pts_exact"
             and (not tile.mosaic_backed_preview
                  or record.get("selection_generation") == expected_generation)
             and record.get("visual_fingerprint")]
    candidate = None
    for left, right in zip(valid, valid[1:]):
        if (int(right["sequence"]) > int(left["sequence"])
                and int(right["source_frame_sequence"]) > int(left["source_frame_sequence"])
                and right["visual_fingerprint"] != left["visual_fingerprint"]):
            candidate = (left, right)
    return candidate


_FULLSCREEN_IDENTITY_FIELDS = (
    "sequence", "camera_id", "source_id", "pts_ns", "source_frame_num",
    "source_frame_sequence", "selection_generation", "source_identity_stage",
    "identity_correlation",
)


def _fullscreen_video_identity_is_correlated(tile, camera_id: str,
                                             presented: dict | None = None) -> bool:
    """Validate the selected video frame independently of object metadata."""
    current = tile.fullscreen_current_frame
    label = tile.fullscreen_video
    if not isinstance(current, dict) or label is None:
        return False
    if presented is None:
        if not label.presented_history:
            return False
        presented = label.presented_history[-1]
    if not isinstance(presented, dict) or any(
            presented.get(key) != current.get(key)
            for key in _FULLSCREEN_IDENTITY_FIELDS):
        return False
    try:
        expected_source_id = MOSAIC_CAMERA_IDS.index(camera_id)
        image = tile.fullscreen_current_image
        return bool(
            current.get("camera_id") == camera_id
            and type(current.get("source_id")) is int
            and current["source_id"] == expected_source_id
            and type(current.get("sequence")) is int and current["sequence"] > 0
            and type(current.get("pts_ns")) is int and current["pts_ns"] >= 0
            and type(current.get("source_frame_num")) is int
            and current["source_frame_num"] >= 0
            and type(current.get("source_frame_sequence")) is int
            and current["source_frame_sequence"] > 0
            and type(current.get("selection_generation")) is int
            and current["selection_generation"] > 0
            and current.get("source_identity_stage") == "post_tracker_pre_tiler"
            and current.get("identity_correlation") == "gst_buffer_pts_exact"
            and (presented.get("width"), presented.get("height")) == (1920, 1080)
            and bool(presented.get("visual_fingerprint"))
            and image is not None and not image.isNull()
            and (image.width(), image.height()) == (1920, 1080)
        )
    except (TypeError, ValueError, OverflowError, KeyError):
        return False


def _evidence_status(rows: list[dict], field: str) -> str:
    """Summarize one evidence dimension without merging video and overlays."""
    statuses = [row.get(field) for row in rows if isinstance(row, dict)]
    if not statuses or any(status == "FAIL" for status in statuses):
        return "FAIL" if any(status == "FAIL" for status in statuses) else "NOT_OBSERVED"
    if all(status == "PASS" for status in statuses):
        return "PASS"
    if any(status == "NOT_OBSERVED" for status in statuses):
        return "NOT_OBSERVED"
    return "UNVERIFIED"


def _same_source_frame(row: dict, identity: dict) -> bool:
    """Match metadata rows to the exact pre-tiler source frame in the IPC header."""
    try:
        source_id = int(identity["source_id"])
        frame_num = int(identity["source_frame_num"])
        pts_ns = int(identity["pts_ns"])
        if int(row.get("source_id", -1)) != source_id:
            return False
        if int(row.get("source_frame_num", row.get("frame_num", -1))) != frame_num:
            return False
        if "frame_num" in row and int(row["frame_num"]) != frame_num:
            return False
        return int(row.get("pts_ns", -1)) == pts_ns
    except (KeyError, TypeError, ValueError, OverflowError):
        return False


def _fullscreen_metadata_is_correlated(tile, camera_id: str,
                                       presented: dict | None = None) -> bool:
    """Trust native exact-match status; never compare PTS from different branches."""
    current = tile.fullscreen_current_frame
    if not isinstance(current, dict):
        return False
    label = tile.fullscreen_video
    if presented is None:
        if label is None or not label.presented_history:
            return False
        presented = label.presented_history[-1]
    if any(presented.get(key) != current.get(key)
           for key in _FULLSCREEN_IDENTITY_FIELDS):
        return False
    try:
        expected_source_id = MOSAIC_CAMERA_IDS.index(camera_id)
        generation = current["selection_generation"]
        metadata = tile.fullscreen_tiler_metadata
        if (current.get("camera_id") != camera_id
                or type(current.get("source_id")) is not int
                or current["source_id"] != expected_source_id
                or type(generation) is not int or generation <= 0
                or type(current.get("source_frame_sequence")) is not int
                or current["source_frame_sequence"] <= 0
                or current.get("source_identity_stage") != "post_tracker_pre_tiler"
                or current.get("identity_correlation") != "gst_buffer_pts_exact"
                or not isinstance(metadata, dict)
                or metadata.get("matched") is not True
                or metadata.get("selection_generation") != generation
                or metadata.get("branch_pts_valid") is not True
                or type(metadata.get("branch_pts_ns")) is not int
                or metadata["branch_pts_ns"] < 0):
            return False
    except (TypeError, ValueError, OverflowError):
        return False
    return True


def _fullscreen_rows_for_frame(rows: list[dict], identity: dict,
                               *, person_only: bool) -> list[dict]:
    result = []
    for row in rows:
        if not isinstance(row, dict) or not _same_source_frame(row, identity):
            continue
        try:
            if person_only and int(row.get("class_id", -1)) != 0:
                continue
        except (TypeError, ValueError, OverflowError):
            continue
        result.append(row)
    return result


def _fullscreen_object_evidence(row: dict) -> dict:
    return {key: row.get(key) for key in (
        "camera_id", "source_id", "frame_num", "source_frame_num", "pts_ns",
        "object_id", "native_track_id", "tracked", "class_id", "obj_label",
        "detector_confidence", "tracker_confidence", "bbox", "bbox_source",
        "bbox_coordinate_space", "bbox_coordinate_width", "bbox_coordinate_height",
        "detector_bbox_info", "tracker_bbox_info", "rect_params", "osd_text",
        "metadata_stage",
    )}


_TRACK_FRAME_IDENTITY_FIELDS = (
    "camera_id", "source_id", "frame_num", "source_frame_num", "pts_ns",
    "source_frame_sequence", "selection_generation", "source_generation_valid",
    "source_generation",
    "source_identity_stage", "identity_correlation",
)


def _track_box_xyxy(row: dict) -> tuple[float, float, float, float] | None:
    bbox = row.get("bbox")
    if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        values = bbox
    elif isinstance(bbox, dict):
        try:
            left, top = float(bbox["left"]), float(bbox["top"])
            values = (left, top, left + float(bbox["width"]), top + float(bbox["height"]))
        except (KeyError, TypeError, ValueError, OverflowError):
            return None
    else:
        rect = row.get("rect_params")
        if not isinstance(rect, dict):
            return None
        try:
            left, top = float(rect["left"]), float(rect["top"])
            values = (left, top, left + float(rect["width"]), top + float(rect["height"]))
        except (KeyError, TypeError, ValueError, OverflowError):
            return None
    try:
        left, top, right, bottom = (float(value) for value in values)
    except (TypeError, ValueError, OverflowError):
        return None
    if (not all(math.isfinite(value) for value in (left, top, right, bottom))
            or right <= left or bottom <= top):
        return None
    return left, top, right, bottom


def _box_iou(left: tuple[float, float, float, float],
             right: tuple[float, float, float, float]) -> float:
    x1, y1 = max(left[0], right[0]), max(left[1], right[1])
    x2, y2 = min(left[2], right[2]), min(left[3], right[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_left = (left[2] - left[0]) * (left[3] - left[1])
    area_right = (right[2] - right[0]) * (right[3] - right[1])
    union = area_left + area_right - intersection
    return 0.0 if union <= 0 else intersection / union


def assess_temporal_tracking(frames: list[dict], *, camera_id: str, source_id: int,
                             expected_selection_generation: int | None = None,
                             min_person_frames: int = 3) -> dict:
    """Assess NvDCF IDs only across exact native metadata attached to painted frames.

    ``source_generation`` is required for a full PASS. Schema-v2 native
    fullscreen snapshots export the immutable per-frame token; legacy
    snapshots without it remain unavailable and cannot be joined to periodic
    telemetry.
    """
    if min_person_frames < 3:
        raise ValueError("temporal tracking requires at least three Person frames")
    result = {
        "status": "NOT_OBSERVED", "camera_id": camera_id, "source_id": source_id,
        "painted_frame_count": len(frames), "person_frame_count": 0,
        "person_detection_frame_count": 0,
        "source_generation_available": False, "generation_transitions": 0,
        "stable_track_id": None, "stable_presented_sequences": [],
        "validated_generation_segments": [], "spatial_checks": [], "reason_codes": [],
    }
    if not frames:
        result["reason_codes"] = ["no_painted_frames"]
        return result

    reasons: list[str] = []
    parsed: list[dict] = []
    previous_presented = previous_presented_mono = None
    previous_sequence = previous_source_frame_sequence = None
    previous_pts = previous_generation = None
    inferred_selection_generation = expected_selection_generation
    generation_available = True

    def fail(code: str) -> dict:
        result["status"] = "FAIL"
        result["reason_codes"] = [code]
        return result

    def inconclusive(code: str) -> dict:
        result["status"] = "INCONCLUSIVE"
        result["reason_codes"] = [code]
        return result

    for frame in frames:
        if not isinstance(frame, dict):
            return inconclusive("malformed_painted_frame_record")
        if frame.get("paint_ack") is not True:
            return inconclusive("frame_without_qt_paint_ack")
        presented = frame.get("presented_sequence")
        presented_mono = frame.get("presented_monotonic_ns")
        if (not isinstance(frame.get("qt_painted_visual_fingerprint"), str)
                or not frame.get("qt_painted_visual_fingerprint")
                or type(presented_mono) is not int or presented_mono <= 0):
            return inconclusive("painted_pixel_ack_identity_missing")
        sequence = frame.get("ipc_sequence")
        frame_sequence = frame.get("source_frame_sequence")
        pts = frame.get("pts_ns")
        frame_num = frame.get("frame_num")
        source_frame_num = frame.get("source_frame_num")
        selection_generation = frame.get("selection_generation")
        if (type(presented) is not int or presented <= 0
                or (previous_presented is not None and presented <= previous_presented)):
            return fail("presented_sequence_not_strictly_increasing")
        if (previous_presented_mono is not None
                and presented_mono <= previous_presented_mono):
            return fail("qt_paint_ack_time_not_strictly_increasing")
        if (frame.get("camera_id") != camera_id
                or type(frame.get("source_id")) is not int
                or frame.get("source_id") != source_id):
            return fail("cross_source_or_camera_contamination")
        if (type(sequence) is not int or sequence <= 0
                or type(frame_sequence) is not int or frame_sequence <= 0
                or type(pts) is not int or pts < 0
                or type(frame_num) is not int or type(source_frame_num) is not int):
            return inconclusive("missing_or_invalid_frame_identity")
        if (frame.get("source_identity_stage") != "post_tracker_pre_tiler"
                or frame.get("identity_correlation") != "gst_buffer_pts_exact"):
            return fail("unsupported_or_unverified_frame_identity_boundary")
        if type(selection_generation) is not int or selection_generation <= 0:
            return inconclusive("missing_selection_generation")
        if inferred_selection_generation is None:
            inferred_selection_generation = selection_generation
        if selection_generation != inferred_selection_generation:
            return fail("stale_or_changed_selection_generation")

        generation_status = frame.get("source_generation_status")
        generation = frame.get("source_generation")
        if generation_status == "AVAILABLE":
            if (frame.get("source_generation_valid") is not True
                    or type(generation) is not int or not 0 <= generation < (1 << 64)):
                return fail("invalid_source_generation")
        else:
            if (generation_status not in (None, "NOT_AVAILABLE")
                    or (frame.get("source_generation_valid") is not None
                        and frame.get("source_generation_valid") is not False)):
                return fail("invalid_source_generation_validity")
            if generation is not None:
                return fail("source_generation_value_without_validity")
            generation_available = False
            generation = None
        if previous_generation is not None and generation is not None:
            if generation < previous_generation:
                return fail("source_generation_regressed")
            if generation > previous_generation:
                result["generation_transitions"] += 1
                previous_sequence = previous_source_frame_sequence = previous_pts = None
        native_identity = frame.get("native_metadata_identity")
        if not isinstance(native_identity, dict):
            return inconclusive("native_frame_identity_missing")
        if type(native_identity.get("source_id")) is not int:
            return inconclusive("native_source_id_missing_or_invalid")
        if any(native_identity.get(key) != frame.get(key)
               for key in _TRACK_FRAME_IDENTITY_FIELDS):
            return fail("native_frame_identity_mismatch")
        if "source_generation" in native_identity and native_identity.get("source_generation") != generation:
            return fail("native_source_generation_mismatch")
        painted_identity = frame.get("painted_frame_identity")
        if not isinstance(painted_identity, dict):
            return inconclusive("painted_frame_identity_missing")
        if (painted_identity.get("ipc_sequence") != sequence
                or any(painted_identity.get(key) != frame.get(key) for key in (
                    "camera_id", "source_id", "frame_num", "source_frame_num", "pts_ns",
                    "source_frame_sequence", "selection_generation", "source_generation_valid",
                    "source_generation",
                    "source_identity_stage", "identity_correlation"))):
            return fail("painted_video_and_native_metadata_identity_mismatch")
        if ((previous_sequence is not None and sequence <= previous_sequence)
                or (previous_source_frame_sequence is not None
                    and frame_sequence <= previous_source_frame_sequence)):
            return fail("out_of_order_or_reused_source_frame")
        if previous_pts is not None and pts <= previous_pts:
            if generation is None or previous_generation is None:
                return inconclusive("pts_regression_without_exact_source_generation")
            return fail("out_of_order_or_reused_source_frame")

        metadata_status = frame.get("native_metadata_status")
        if metadata_status == "UNMATCHED":
            return fail("native_metadata_not_correlated")
        if metadata_status not in ("EXACT", "MISSING"):
            return fail("invalid_native_metadata_status")
        if frame.get("metadata_truncated") is True:
            reasons.append("native_object_metadata_truncated")

        pre_rows = frame.get("person_tracks_pre_tiler", [])
        post_rows = frame.get("person_tracks_post_tiler", [])
        if not isinstance(pre_rows, list) or not isinstance(post_rows, list):
            return fail("malformed_person_metadata_rows")
        if metadata_status == "MISSING" and (pre_rows or post_rows):
            return fail("person_metadata_without_native_frame_correlation")
        for rows in (pre_rows, post_rows):
            seen_ids: set[int] = set()
            for obj in rows:
                if not isinstance(obj, dict):
                    return fail("malformed_person_object")
                if obj.get("exact_frame_identity") is not True:
                    return fail("person_object_frame_identity_mismatch")
                if type(obj.get("source_id")) is not int:
                    return fail("person_object_source_id_invalid")
                if any(obj.get(key) != frame.get(key) for key in
                       ("camera_id", "source_id", "frame_num", "source_frame_num", "pts_ns")):
                    return fail("stale_or_cross_frame_person_metadata")
                if generation is not None and (
                        obj.get("source_generation_valid") is not True
                        or obj.get("source_generation") != generation):
                    return fail("stale_person_object_generation")
                if generation is None and (
                        obj.get("source_generation_valid") is True
                        or obj.get("source_generation") is not None):
                    return fail("stale_person_object_generation")
                track_id = obj.get("native_track_id")
                if obj.get("tracked") is True and type(track_id) is int and track_id >= 0:
                    if track_id in seen_ids:
                        return fail("duplicate_person_track_id_in_frame")
                    seen_ids.add(track_id)
                if _track_box_xyxy(obj) is None:
                    return fail("invalid_person_bbox")

        if metadata_status == "EXACT" and frame.get("pre_post_person_ids_match") is not True:
            return fail("pre_and_post_tiler_person_ids_mismatch")
        if metadata_status == "MISSING":
            reasons.append("native_metadata_missing_for_painted_frame")

        display_rows = post_rows if metadata_status == "EXACT" else []
        if display_rows:
            result["person_detection_frame_count"] += 1
        valid_tracks: dict[int, tuple[float, float, float, float]] = {}
        for obj in display_rows:
            track_id = obj.get("native_track_id")
            if obj.get("tracked") is True and type(track_id) is int and track_id >= 0:
                valid_tracks[track_id] = _track_box_xyxy(obj)  # type: ignore[assignment]
        if valid_tracks:
            result["person_frame_count"] += 1
        parsed.append({"frame": frame, "generation": generation, "tracks": valid_tracks})
        previous_presented = presented
        previous_presented_mono = presented_mono
        previous_sequence = sequence
        previous_source_frame_sequence = frame_sequence
        previous_pts = pts
        previous_generation = generation

    result["source_generation_available"] = generation_available
    if result["person_detection_frame_count"] == 0 and any(
            code in reasons for code in ("native_metadata_missing_for_painted_frame",
                                         "native_object_metadata_truncated")):
        result["status"] = "INCONCLUSIVE"
        result["reason_codes"] = sorted(set(reasons + ["Person_absence_not_proven_by_complete_metadata"]))
        return result
    if result["person_detection_frame_count"] == 0:
        result["status"] = "NOT_OBSERVED"
        result["reason_codes"] = sorted(set(reasons + ["no_tracked_person_observed"]))
        return result
    if result["person_frame_count"] == 0:
        result["status"] = "INCONCLUSIVE"
        result["reason_codes"] = sorted(set(reasons + ["person_track_ids_not_observed"]))
        return result
    if result["person_frame_count"] < min_person_frames:
        result["status"] = "INCONCLUSIVE"
        result["reason_codes"] = sorted(set(reasons + ["fewer_than_three_person_frames"]))
        return result

    # Compare adjacent painted frames only. A disappearance, including an
    # occlusion or exit, is not a tracking failure by itself.
    stable_candidate = None
    for left, right in zip(parsed, parsed[1:]):
        if left["generation"] != right["generation"]:
            continue
        left_tracks, right_tracks = left["tracks"], right["tracks"]
        left_frame = left["frame"]
        right_frame = right["frame"]
        common = set(left_tracks) & set(right_tracks)
        for track_id in common:
            box_a, box_b = left_tracks[track_id], right_tracks[track_id]
            width = max(float(left_frame.get("bbox_coordinate_width") or 1920), 1.0)
            height = max(float(left_frame.get("bbox_coordinate_height") or 1080), 1.0)
            dx = ((box_a[0] + box_a[2]) - (box_b[0] + box_b[2])) / 2.0
            dy = ((box_a[1] + box_a[3]) - (box_b[1] + box_b[3])) / 2.0
            box_a_diag = math.hypot(box_a[2] - box_a[0], box_a[3] - box_a[1])
            box_b_diag = math.hypot(box_b[2] - box_b[0], box_b[3] - box_b[1])
            center_delta = math.hypot(dx, dy)
            # This is a coarse same-frame association gate, not a physical
            # speed model. Ambiguous jumps become INCONCLUSIVE, never PASS.
            max_motion = max(0.10 * math.hypot(width, height),
                             2.0 * max(box_a_diag, box_b_diag))
            plausible = center_delta <= max_motion
            result["spatial_checks"].append({
                "source_generation": left["generation"],
                "track_id": track_id,
                "presented_sequences": [left_frame["presented_sequence"],
                                        right_frame["presented_sequence"]],
                "center_delta_px": round(center_delta, 3),
                "maximum_association_delta_px": round(max_motion, 3),
                "bbox_iou": round(_box_iou(box_a, box_b), 6),
                "plausible": plausible,
            })
            if not plausible:
                reasons.append("retained_track_motion_not_spatially_plausible")

        # A single high-overlap box changing ID on adjacent frames is strong
        # evidence of an identity switch. Multiple candidates remain ambiguous.
        switches = [(old_id, new_id) for old_id, old_box in left_tracks.items()
                    for new_id, new_box in right_tracks.items()
                    if old_id != new_id and old_id not in right_tracks
                    and new_id not in left_tracks and _box_iou(old_box, new_box) >= 0.70]
        if len(switches) == 1:
            return fail("track_id_changed_for_same_spatial_object")
        if len(switches) > 1:
            reasons.append("ambiguous_spatial_track_association")

    segments: list[list[dict]] = []
    for item in parsed:
        if not segments or segments[-1][-1]["generation"] != item["generation"]:
            segments.append([item])
        else:
            segments[-1].append(item)
    observed_segments = []
    for segment in segments:
        if not any(item["tracks"] for item in segment):
            continue
        observed_segments.append(segment)
        segment_candidate = None
        segment_sequences = []
        for index in range(len(segment) - 2):
            first, second, third = segment[index:index + 3]
            common = set(first["tracks"]) & set(second["tracks"]) & set(third["tracks"])
            if common:
                segment_candidate = min(common)
                segment_sequences = [
                    first["frame"]["presented_sequence"],
                    second["frame"]["presented_sequence"],
                    third["frame"]["presented_sequence"],
                ]
                break
        if segment_candidate is None:
            reasons.append("generation_segment_lacks_three_frame_track_continuity")
        else:
            result["validated_generation_segments"].append({
                "source_generation": segment[0]["generation"],
                "track_id": segment_candidate,
                "presented_sequences": segment_sequences,
            })
    if result["validated_generation_segments"]:
        stable = result["validated_generation_segments"][-1]
        stable_candidate = stable["track_id"]
        result["stable_presented_sequences"] = stable["presented_sequences"]
        result["stable_track_id"] = stable_candidate

    if reasons:
        result["status"] = "INCONCLUSIVE"
        result["reason_codes"] = sorted(set(reasons))
        return result
    if stable_candidate is None or len(result["validated_generation_segments"]) != len(observed_segments):
        result["status"] = "INCONCLUSIVE"
        result["reason_codes"] = ["no_track_id_persisted_across_three_successive_painted_frames"]
        return result
    if not generation_available:
        result["status"] = "INCONCLUSIVE"
        result["reason_codes"] = ["source_generation_unavailable_in_exact_frame_metadata"]
        return result
    result["status"] = "PASS"
    result["reason_codes"] = []
    return result


def capture_fullscreen_screenshot(tile, camera_id: str, path: Path, *,
                                  after_presentation_count: int = 0,
                                  capture_mode: str = "qt-widget", screen=None) -> dict | None:
    """Capture a correlated fullscreen video frame; overlays are reported separately."""
    if QThread.currentThread() != tile.thread():
        raise RuntimeError("fullscreen capture must run on the GUI thread")
    pair = fullscreen_frame_pair(tile, camera_id, after_presentation_count)
    label = tile.fullscreen_video
    dialog = tile.fullscreen_dialog
    if pair is None or label is None or dialog is None:
        return None
    latest = label.presented_history[-1]
    metadata_correlated = _fullscreen_metadata_is_correlated(tile, camera_id, latest)
    if (tile.fullscreen_current_image is None
            or tile.fullscreen_current_frame is None
            or (tile.fullscreen_current_image.width(), tile.fullscreen_current_image.height()) != (1920, 1080)
            or not _fullscreen_video_identity_is_correlated(tile, camera_id, latest)):
        return None

    current = tile.fullscreen_current_frame
    source_person_rows = _fullscreen_rows_for_frame(
        tile.fullscreen_tracked_objects, current, person_only=True)
    post_tiler_person_rows = (
        _fullscreen_rows_for_frame(tile.fullscreen_tiler_objects, current, person_only=True)
        if metadata_correlated else []
    )

    # Confirm the widget still contains the exact Qt-painted frame, including
    # the existing UI overlay pass, immediately before saving any evidence.
    presented_pixmap = label.grab()
    if (presented_pixmap.isNull()
            or tile.fullscreen_video._visual_fingerprint(presented_pixmap)
            != latest.get("visual_fingerprint")):
        raise RuntimeError("Qt widget pixels no longer match the selected metadata frame")
    capture_target = dialog if capture_mode == "x11-window" else label
    pixmap, capture_info = _capture_widget(
        capture_target, capture_mode=capture_mode, screen=screen
    )
    if capture_mode == "qt-widget" and (
            tile.fullscreen_video._visual_fingerprint(pixmap)
            != latest.get("visual_fingerprint")):
        raise RuntimeError("captured fullscreen widget pixels do not match the presented source frame")
    _save_png_exclusive(pixmap, path)
    tracked_for_frame = [_fullscreen_object_evidence(row) for row in source_person_rows]
    tiler_objects_for_frame = [_fullscreen_object_evidence(row) for row in post_tiler_person_rows]
    source_ids = {row.get("object_id") for row in source_person_rows}
    post_tiler_ids = {row.get("object_id") for row in post_tiler_person_rows}
    if not source_person_rows:
        person_box_status = "NOT_OBSERVED"
        tracking_id_status = "NOT_OBSERVED"
    elif not metadata_correlated:
        person_box_status = "UNVERIFIED"
        tracking_id_status = "UNVERIFIED"
    else:
        # Correlated metadata and pixels are evidence for human review, not an
        # automatic claim that the rendered rectangle surrounds a real person.
        person_box_status = "REQUIRES_PIXEL_REVIEW"
        tracking_id_status = "REQUIRES_PIXEL_REVIEW"
    return {
        "screenshot": str(path), "camera_id": camera_id,
        "source_id": latest["source_id"], "resolution": [1920, 1080],
        "published_sequence": latest["sequence"],
        "source_frame_num": latest["source_frame_num"], "pts_ns": latest["pts_ns"],
        "source_frame_sequence": latest["source_frame_sequence"],
        "selection_generation": latest["selection_generation"],
        "source_identity_stage": latest["source_identity_stage"],
        "identity_correlation": latest["identity_correlation"],
        "received_frames": tile.fullscreen_valid_frame_count,
        "presented_frames": label.presented_frame_count,
        "fullscreen_ipc_fps": tile.fullscreen_publisher_fps,
        "ui_presentation_fps": label.presentation_fps(after_count=after_presentation_count),
        "tracked_objects_for_presented_pts": tracked_for_frame,
        "post_tiler_objects_for_presented_pts": tiler_objects_for_frame,
        "fullscreen_metadata": tile.fullscreen_tiler_metadata,
        "post_tiler_metadata_correlated": metadata_correlated,
        "post_tiler_correlation_basis": "native_exact_branch_pts_source_id_and_selection_generation",
        "object_metadata_frame_identity": {
            key: latest.get(key) for key in _FULLSCREEN_IDENTITY_FIELDS
        },
        "person_object_count_pre_tiler": len(tracked_for_frame),
        "person_object_count_post_tiler": len(tiler_objects_for_frame),
        "person_object_ids_pre_tiler": sorted(source_ids, key=str),
        "person_object_ids_post_tiler": sorted(post_tiler_ids, key=str),
        "matching_person_object_ids": sorted(source_ids & post_tiler_ids, key=str),
        "fullscreen_video_status": "PASS",
        "frame_identity_status": "PASS",
        "person_detection_status": "OBSERVED" if source_person_rows else "NOT_OBSERVED",
        "person_box_alignment_status": person_box_status,
        "tracking_id_alignment_status": tracking_id_status,
        "overlay_alignment_status": person_box_status,
        "motion_frames": [{key: frame.get(key) for key in
                           ("sequence", "pts_ns", "source_frame_num",
                            "source_frame_sequence", "presented_monotonic_ns",
                            "visual_fingerprint")}
                          for frame in pair],
        **capture_info,
    }


class FullscreenSequenceController:
    """Verify one fullscreen camera completely before requesting the next."""

    GRID_TIMEOUT_SEC = 20.0
    GRID_RESTORE_TIMEOUT_SEC = 5.0
    TRACKING_COLLECTION_MAX_FRAMES = 30

    def __init__(self, window, camera_ids, output_dir: Path, *, frame_timeout_sec: float,
                 capture_mode: str, log_event,
                 tracking_collection_timeout_sec: float = 1.0) -> None:
        if frame_timeout_sec <= 0:
            raise ValueError("fullscreen frame timeout must be positive")
        if tracking_collection_timeout_sec < 0:
            raise ValueError("tracking collection timeout must be nonnegative")
        self.window = window
        self.camera_ids = tuple(camera_ids)
        if not self.camera_ids or any(camera_id not in MOSAIC_CAMERA_IDS for camera_id in self.camera_ids):
            raise ValueError("fullscreen sequence must contain valid ordered camera IDs")
        self.output_dir = Path(output_dir)
        self.frame_timeout_sec = float(frame_timeout_sec)
        self.capture_mode = capture_mode
        self.tracking_collection_timeout_sec = float(tracking_collection_timeout_sec)
        self.log_event = log_event
        self.index = 0
        self.state = "waiting_grid"
        self.state_started = time.monotonic()
        self.grid_baseline: int | dict[str, int] | None = None
        self.presentation_baseline = 0
        self.results: list[dict] = []
        self.aborted = False
        self.last_observed_fullscreen_sequence = 0
        self.observed_fullscreen_frames = 0
        self.person_metadata_frames = 0
        self.native_correlated_person_frames = 0
        self.tracking_frame_records: list[dict] = []
        self.tracking_history_cursor = 0
        self.tracking_pair_seen_monotonic: float | None = None
        self.tracking_record_overflow = False
        self.tracking_record_missing_count = 0

    def _grid_sequence(self, rows: dict) -> int | dict[str, int]:
        wall = self.window.camera_wall
        if wall.mosaic_backed_preview:
            return int(wall.mosaic_last_sequence)
        return {camera_id: int(row["sequence"]) for camera_id, row in rows.items()}

    def _grid_advanced(self, rows: dict) -> bool:
        if self.grid_baseline is None:
            return False
        if isinstance(self.grid_baseline, int):
            return int(self.window.camera_wall.mosaic_last_sequence) > self.grid_baseline
        return any(int(rows.get(camera_id, {}).get("sequence", 0)) > baseline
                   for camera_id, baseline in self.grid_baseline.items())

    def _current_camera(self) -> str:
        return self.camera_ids[self.index]

    def _collect_painted_tracking_frames(self, tile, camera_id: str) -> None:
        label = tile.fullscreen_video
        if label is None:
            return
        history = label.presented_history
        if self.tracking_history_cursor > len(history):
            self.tracking_record_overflow = True
            self.tracking_history_cursor = 0
        new_records = history[self.tracking_history_cursor:]
        self.tracking_history_cursor = len(history)
        for painted in new_records:
            tracking_frame = painted.get("tracking_frame")
            if not isinstance(tracking_frame, dict):
                self.tracking_record_missing_count += 1
                tracking_frame = {
                    key: painted.get(key) for key in (
                        "camera_id", "source_id", "sequence", "source_frame_sequence",
                        "selection_generation", "source_generation_valid", "source_generation",
                        "source_generation_status",
                        "frame_num", "source_frame_num", "pts_ns", "source_identity_stage",
                        "identity_correlation",
                    )
                }
                tracking_frame.update({
                    "ipc_sequence": painted.get("sequence"),
                    "native_metadata_identity": None,
                    "native_metadata_status": "MISSING",
                    "metadata_truncated": False,
                    "person_tracks_pre_tiler": [],
                    "person_tracks_post_tiler": [],
                    "pre_post_person_ids_match": False,
                })
            tracking_frame = dict(tracking_frame)
            tracking_frame.update({
                "paint_ack": painted.get("paint_ack") is True,
                "presented_sequence": painted.get("presented_sequence"),
                "presented_monotonic_ns": painted.get("presented_monotonic_ns"),
            })
            if len(self.tracking_frame_records) >= self.TRACKING_COLLECTION_MAX_FRAMES:
                self.tracking_record_overflow = True
                continue
            self.tracking_frame_records.append(tracking_frame)
            self.log_event({"event": "fullscreen_tracking_frame", **tracking_frame})

    def _temporal_tracking_result(self, camera_id: str, tile) -> dict:
        current = tile.fullscreen_current_frame or {}
        expected_generation = current.get("selection_generation")
        result = assess_temporal_tracking(
            self.tracking_frame_records,
            camera_id=camera_id,
            source_id=MOSAIC_CAMERA_IDS.index(camera_id),
            expected_selection_generation=(expected_generation
                                           if type(expected_generation) is int else None),
        )
        if (self.tracking_record_overflow or self.tracking_record_missing_count) and result["status"] != "FAIL":
            result["status"] = "INCONCLUSIVE"
            codes = set(result.get("reason_codes", []))
            if self.tracking_record_overflow:
                codes.add("bounded_painted_frame_record_overflow")
            if self.tracking_record_missing_count:
                codes.add("painted_frame_lacked_tracking_bundle")
            result["reason_codes"] = sorted(codes)
        return result

    def _finish_current(self, status: str, step: str, reason: str) -> None:
        camera_id = self._current_camera()
        tile = self.window.camera_wall.tiles[camera_id]
        temporal = self._temporal_tracking_result(camera_id, tile)
        tile.fullscreen_tracking_diagnostics_enabled = False
        self.results.append({"camera_id": camera_id, "status": status,
                             "failure_step": step, "failure_code": reason,
                             "request_sent_monotonic_ns": tile.fullscreen_request_sent_monotonic_ns,
                             "request_received_monotonic_ns": tile.fullscreen_request_received_monotonic_ns,
                             "valid_frame_count": tile.fullscreen_valid_frame_count,
                             "invalid_frame_count": tile.fullscreen_invalid_frame_count,
                             "observed_fullscreen_frames": self.observed_fullscreen_frames,
                             "person_metadata_frames": self.person_metadata_frames,
                             "native_correlated_person_frames": self.native_correlated_person_frames,
                             "presented_frame_count": (tile.fullscreen_video.presented_frame_count
                                                        if tile.fullscreen_video is not None else 0),
                             "temporal_tracking_status": temporal["status"],
                             "temporal_tracking": temporal,
                             "tracking_record_overflow": self.tracking_record_overflow,
                             "tracking_record_missing_count": self.tracking_record_missing_count})
        self.log_event({"event": "fullscreen_camera_result", **self.results[-1]})
        if tile.fullscreen_dialog is not None and tile.fullscreen_dialog.isVisible():
            tile.fullscreen_dialog.close()
        self.grid_baseline = self._grid_sequence(fresh_grid_frames(
            self.window, time.monotonic()) or {}
        )
        self.state = "waiting_grid_restore"
        self.state_started = time.monotonic()

    def _fail_current(self, step: str, reason: str) -> None:
        self._finish_current("FAIL", step, reason)

    def _inconclusive_current(self, step: str, reason: str) -> None:
        self._finish_current("INCONCLUSIVE", step, reason)

    def _start_current(self) -> None:
        camera_id = self._current_camera()
        tile = self.window.camera_wall.tiles[camera_id]
        tile.fullscreen_tracking_diagnostics_enabled = True
        self.grid_baseline = self._grid_sequence(
            fresh_grid_frames(self.window, time.monotonic()) or {}
        )
        self.presentation_baseline = (
            tile.fullscreen_video.presented_frame_count
            if tile.fullscreen_video is not None else 0
        )
        if not tile._open_fullscreen():
            self._fail_current("fullscreen_request", tile.fullscreen_request_error or "request_rejected")
            return
        self.state = "waiting_fullscreen_frames"
        self.state_started = time.monotonic()
        self.last_observed_fullscreen_sequence = 0
        self.observed_fullscreen_frames = 0
        self.person_metadata_frames = 0
        self.native_correlated_person_frames = 0
        self.tracking_frame_records = []
        self.tracking_history_cursor = 0
        self.tracking_pair_seen_monotonic = None
        self.tracking_record_overflow = False
        self.tracking_record_missing_count = 0
        self.log_event({"event": "fullscreen_request_sent", "camera_id": camera_id,
                        "request_sent_monotonic_ns": tile.fullscreen_request_sent_monotonic_ns,
                        "source_id_expected": MOSAIC_CAMERA_IDS.index(camera_id)})

    def tick(self) -> None:
        if self.aborted or self.state == "complete":
            return
        now = time.monotonic()
        rows = fresh_grid_frames(self.window, now)
        if self.state == "waiting_grid":
            if rows is not None:
                self.state = "starting_camera"
            elif now - self.state_started > self.GRID_TIMEOUT_SEC:
                self.aborted = True
                self.log_event({"event": "fullscreen_sequence_aborted",
                                "failure_step": "initial_grid_readiness",
                                "failure_code": "six_card_grid_not_fresh"})
            else:
                return
        if self.state == "starting_camera":
            self._start_current()
            return
        if self.state == "waiting_fullscreen_frames":
            camera_id = self._current_camera()
            tile = self.window.camera_wall.tiles[camera_id]
            self._collect_painted_tracking_frames(tile, camera_id)
            current = tile.fullscreen_current_frame or {}
            sequence = current.get("sequence")
            if type(sequence) is int and sequence > self.last_observed_fullscreen_sequence:
                self.last_observed_fullscreen_sequence = sequence
                self.observed_fullscreen_frames += 1
                source_person_rows = _fullscreen_rows_for_frame(
                    tile.fullscreen_tracked_objects, current, person_only=True)
                if source_person_rows:
                    self.person_metadata_frames += 1
                    if _fullscreen_metadata_is_correlated(tile, camera_id, current):
                        self.native_correlated_person_frames += 1
            pair = fullscreen_frame_pair(tile, camera_id, self.presentation_baseline)
            if pair is not None:
                if self.tracking_pair_seen_monotonic is None:
                    self.tracking_pair_seen_monotonic = now
                temporal = self._temporal_tracking_result(camera_id, tile)
                person_frame_count = int(temporal.get("person_frame_count", 0))
                total_elapsed = now - self.state_started
                remaining_frame_budget = max(0.0, self.frame_timeout_sec - total_elapsed)
                collection_window = min(self.tracking_collection_timeout_sec,
                                        remaining_frame_budget)
                collection_elapsed = now - self.tracking_pair_seen_monotonic
                enough_person_frames = person_frame_count >= 3
                collection_complete = (
                    enough_person_frames
                    or temporal.get("status") == "FAIL"
                    or collection_elapsed >= collection_window
                    or len(self.tracking_frame_records) >= self.TRACKING_COLLECTION_MAX_FRAMES
                )
                if not collection_complete:
                    return
                screenshot_path = self.output_dir / f"fullscreen-{camera_id}.png"
                try:
                    capture = capture_fullscreen_screenshot(
                        tile, camera_id, screenshot_path,
                        after_presentation_count=self.presentation_baseline,
                        capture_mode=self.capture_mode,
                    )
                except (OSError, RuntimeError, ValueError) as exc:
                    self._fail_current("fullscreen_screenshot", type(exc).__name__)
                    return
                if capture is not None:
                    current = tile.fullscreen_current_frame or {}
                    row = {
                        "camera_id": camera_id, "source_id": current.get("source_id"),
                        "status": "PASS", "request_sent_monotonic_ns": tile.fullscreen_request_sent_monotonic_ns,
                        "request_received_monotonic_ns": tile.fullscreen_request_received_monotonic_ns,
                        "request_received": tile.fullscreen_request_received_monotonic_ns >
                        tile.fullscreen_request_sent_monotonic_ns,
                        "first_valid_frame_monotonic_ns": tile.fullscreen_request_received_monotonic_ns,
                        "source_selection_confirmed_by_pre_tiler_identity_and_pts": True,
                        "tiler_primed_and_selected": True,
                        "preview_dimensions": [1920, 1080],
                        "valid_fullscreen_frames_received": tile.fullscreen_valid_frame_count,
                        "fullscreen_video_status": "PASS",
                        "frame_identity_status": "PASS",
                        "temporal_tracking_status": temporal["status"],
                        "temporal_tracking": temporal,
                        "tracking_record_overflow": self.tracking_record_overflow,
                        "tracking_record_missing_count": self.tracking_record_missing_count,
                        **capture,
                    }
                    self.results.append(row)
                    self.log_event({"event": "fullscreen_camera_result", **row})
                    self.grid_baseline = self._grid_sequence(rows or {})
                    tile.fullscreen_tracking_diagnostics_enabled = False
                    tile.fullscreen_dialog.close()
                    self.state = "waiting_grid_restore"
                    self.state_started = now
                    self.log_event({"event": "fullscreen_closed", "camera_id": camera_id})
                    return
            if now - self.state_started > self.frame_timeout_sec:
                if tile.fullscreen_request_error:
                    code, step = tile.fullscreen_request_error, "fullscreen_request"
                elif tile.fullscreen_valid_frame_count == 0:
                    if tile.fullscreen_invalid_frame_count:
                        code, step = "fullscreen_frame_identity_geometry_or_request_time_mismatch", "fullscreen_ipc_validation"
                    else:
                        code, step = "no_matching_1920x1080_frame", "fullscreen_ipc_receive"
                elif tile.fullscreen_video is None or (
                        tile.fullscreen_video.presented_frame_count - self.presentation_baseline < 2):
                    code, step = "two_distinct_qt_presentations_not_confirmed", "qt_presentation"
                else:
                    if pair is not None:
                        self._fail_current(
                            "fullscreen_screenshot", "exact_qt_frame_capture_unavailable")
                    else:
                        history = tile.fullscreen_video.presented_history[self.presentation_baseline:]
                        ordered = any(
                            right.get("sequence", 0) > left.get("sequence", 0)
                            and isinstance(right.get("source_frame_sequence"), int)
                            and isinstance(left.get("source_frame_sequence"), int)
                            and int(right["source_frame_sequence"])
                            > int(left["source_frame_sequence"])
                            for left, right in zip(history, history[1:])
                        )
                        code = ("no_visual_change_between_presented_frames" if ordered
                                else "presented_frames_lacked_increasing_frame_identity")
                        self._fail_current("motion_confirmation", code)
            return
        if self.state == "waiting_grid_restore":
            if rows is not None and self._grid_advanced(rows):
                camera_id = self._current_camera()
                restore = {"camera_id": camera_id, "grid_restored": True,
                           "grid_sequence": self.window.camera_wall.mosaic_last_sequence
                           if self.window.camera_wall.mosaic_backed_preview else
                           {cam: row["sequence"] for cam, row in rows.items()}}
                self.log_event({"event": "fullscreen_grid_restored", **restore})
                self.index += 1
                if self.index >= len(self.camera_ids):
                    self.state = "complete"
                    all_video_passed = all(
                        r.get("fullscreen_video_status", r.get("status")) == "PASS"
                        for r in self.results
                    )
                    person_box_status = _evidence_status(
                        self.results, "person_box_alignment_status")
                    tracking_id_status = _evidence_status(
                        self.results, "tracking_id_alignment_status")
                    temporal_tracking_statuses = [
                        row.get("temporal_tracking_status", "NOT_OBSERVED")
                        for row in self.results
                    ]
                    temporal_tracking_status = (
                        "FAIL" if "FAIL" in temporal_tracking_statuses else
                        "INCONCLUSIVE" if "INCONCLUSIVE" in temporal_tracking_statuses else
                        "NOT_OBSERVED" if "NOT_OBSERVED" in temporal_tracking_statuses else
                        "PASS" if temporal_tracking_statuses
                        and all(value == "PASS" for value in temporal_tracking_statuses)
                        else "NOT_OBSERVED"
                    )
                    all_temporal_tracking_passed = bool(temporal_tracking_statuses) and all(
                        value == "PASS" for value in temporal_tracking_statuses
                    )
                    self.log_event({"event": "fullscreen_sequence_complete",
                                    "all_fullscreen_video_passed": all_video_passed,
                                    "all_person_box_alignment_verified": bool(self.results) and all(
                                        r.get("person_box_alignment_status") == "PASS"
                                        for r in self.results),
                                    "all_tracking_id_alignment_verified": bool(self.results) and all(
                                        r.get("tracking_id_alignment_status") == "PASS"
                                        for r in self.results),
                                    "person_detection_status": _evidence_status(
                                        self.results, "person_detection_status"),
                                    "person_box_alignment_status": person_box_status,
                                    "tracking_id_alignment_status": tracking_id_status,
                                    "temporal_tracking_status": temporal_tracking_status,
                                    "all_temporal_tracking_verified": all_temporal_tracking_passed,
                                    "overall_acceptance_status": (
                                        "FAIL" if not all_video_passed
                                        or temporal_tracking_status == "FAIL" else
                                        "PASS" if person_box_status == "PASS"
                                        and tracking_id_status == "PASS"
                                        and temporal_tracking_status == "PASS" else "PARTIAL"),
                                    "results": self.results})
                else:
                    self.state = "starting_camera"
                return
            if now - self.state_started > self.GRID_RESTORE_TIMEOUT_SEC:
                self.aborted = True
                self.log_event({"event": "fullscreen_sequence_aborted",
                                "camera_id": self._current_camera(),
                                "failure_step": "grid_restore",
                                "failure_code": "main_grid_did_not_advance_after_fullscreen"})



def _preflight_only(app: QApplication) -> int:
    window = None
    error_code = "PREFLIGHT_FAILED"
    try:
        window = MainWindow()
        window.showMaximized()
        app.processEvents()
        error_code = fullscreen_preflight_error(
            window, os.environ.get("V11_UI_FULLSCREEN_SEQUENCE_OUTPUT")
        ) or ""
    except Exception:
        error_code = "UI_STARTUP_FAILED"
    finally:
        if window is not None:
            window.close()
            app.processEvents()
            if (not error_code and
                    getattr(window.camera_wall, "mosaic_reader_thread", None) is not None):
                error_code = "MOSAIC_READER_SHUTDOWN_FAILED"
    if error_code:
        print(f"FULLSCREEN_VERIFIER_PREFLIGHT_FAIL code={error_code}", flush=True)
        return 2
    mapping = ",".join(f"{camera_id}:{source_id}"
                       for source_id, camera_id in enumerate(MOSAIC_CAMERA_IDS))
    print(f"FULLSCREEN_VERIFIER_PREFLIGHT_PASS camera_source_ids={mapping}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--preflight-only", action="store_true",
                       help="start the actual Camera Wall and verify six source IDs without a producer")
    modes.add_argument("--grid-only", action="store_true",
                       help="capture the normal six-tile wall without fullscreen checks")
    modes.add_argument("--fullscreen-sequence", action="store_true",
                       help="verify CAM-01 through CAM-06 sequentially using the existing UI")
    parser.add_argument("--fullscreen-camera", dest="fullscreen_camera_ids", action="append",
                        choices=MOSAIC_CAMERA_IDS,
                        help="camera to include in the fullscreen sequence; repeat to select a subset")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--fullscreen-timeout-sec", type=float, default=8.0)
    parser.add_argument("--capture-mode", choices=("qt-widget", "x11-window"), default="qt-widget")
    args = parser.parse_args(argv)
    if args.fullscreen_timeout_sec <= 0:
        parser.error("--fullscreen-timeout-sec must be positive")
    if args.fullscreen_camera_ids and not (args.fullscreen_sequence or args.preflight_only):
        parser.error("--fullscreen-camera requires --fullscreen-sequence")
    if args.fullscreen_camera_ids and len(set(args.fullscreen_camera_ids)) != len(args.fullscreen_camera_ids):
        parser.error("--fullscreen-camera values must be unique")
    app = QApplication(sys.argv[:1])
    if args.preflight_only:
        return _preflight_only(app)
    if args.output is None:
        parser.error("--output is required outside --preflight-only")
    window = MainWindow()
    window.showMaximized()
    verify_camera_ids = ((args.fullscreen_camera_ids or list(MOSAIC_CAMERA_IDS))
                         if args.fullscreen_sequence else
                         ([] if args.grid_only else ["CAM-06"]))
    output_dir = args.output.parent
    grid_captured = False
    capture_error = None
    pixel_provenance_enabled = os.environ.get("V11_UI_MOSAIC_PIXEL_PROVENANCE") == "1"
    pixel_provenance_samples = 0
    pixel_provenance_next_sequence = PIXEL_PROVENANCE_SEQUENCE_INTERVAL
    with _open_private_sequence_log(args.output) as log:
        def log_event(event: dict) -> None:
            log.write(json.dumps({"mono_ns": time.monotonic_ns(), **event}) + "\n")

        verifier = (FullscreenSequenceController(
            window, verify_camera_ids, output_dir,
            frame_timeout_sec=args.fullscreen_timeout_sec,
            capture_mode=args.capture_mode, log_event=log_event,
        ) if verify_camera_ids else None)

        def sample():
            nonlocal grid_captured, capture_error
            fullscreen_video_checked = bool(
                verifier is not None and verifier.state == "complete"
                and len(verifier.results) == len(verify_camera_ids)
                and all(row.get("fullscreen_video_status", row.get("status")) == "PASS"
                        for row in verifier.results)
            )
            person_box_alignment_status = _evidence_status(
                verifier.results if verifier is not None else [],
                "person_box_alignment_status",
            )
            person_detection_status = _evidence_status(
                verifier.results if verifier is not None else [],
                "person_detection_status",
            )
            tracking_id_alignment_status = _evidence_status(
                verifier.results if verifier is not None else [],
                "tracking_id_alignment_status",
            )
            rows = {c: {"sequence": tile.last_version, "connected": tile.is_connected(),
                        "status": tile.status.text(), "fps": tile.measured_fps,
                        "painted_sequence": tile.video.preview_last_logged_sequence,
                        "current_frame_num": tile.current_source_frame_num,
                        "current_pts_ns": tile.current_pts_ns,
                        "current_image_size": ([tile.current_image.width(), tile.current_image.height()]
                                                if tile.current_image is not None else None),
                        "fullscreen_request_sent_monotonic_ns": tile.fullscreen_request_sent_monotonic_ns,
                        "fullscreen_request_received_monotonic_ns": tile.fullscreen_request_received_monotonic_ns,
                        "fullscreen_request_error": tile.fullscreen_request_error,
                        "fullscreen_valid_frame_count": tile.fullscreen_valid_frame_count,
                        "fullscreen_invalid_frame_count": tile.fullscreen_invalid_frame_count,
                        "fullscreen_selection_generation": (
                            (tile.fullscreen_current_frame or {}).get("selection_generation")
                        ),
                        "fullscreen_publisher_fps": tile.fullscreen_publisher_fps,
                        "fullscreen_presented_frame_count": (
                            tile.fullscreen_video.presented_frame_count
                            if tile.fullscreen_video is not None else 0),
                        "fullscreen_last_presented": (
                            tile.fullscreen_video.presented_history[-1]
                            if tile.fullscreen_video is not None
                            and tile.fullscreen_video.presented_history else None),
                        "tracked_objects_for_current_pts": [
                            {"native_track_id": row.get("native_track_id"),
                             "pts_ns": row.get("pts_ns"), "bbox": row.get("bbox"),
                             "bbox_source": row.get("bbox_source"),
                             "tracker_confidence": row.get("tracker_confidence"),
                             "detector_confidence": row.get("detector_confidence")}
                            for row in tile.tracked_objects
                            if tile.current_pts_ns is not None
                            and int(row.get("pts_ns", -1)) == int(tile.current_pts_ns)
                        ],
                        "network_reader": tile.reader is not None}
                    for c, tile in window.camera_wall.tiles.items()}
            log.write(json.dumps({"mono_ns": time.monotonic_ns(), "cameras": rows,
                "api": window.api_status.text(), "ml": window.ml_status.text(),
                "wall": window.camera_count.text(), "tracking": window.tracking_status.text(),
                "grid_only": args.grid_only,
                "fullscreen_sequence": args.fullscreen_sequence,
                "fullscreen_sequence_state": verifier.state if verifier is not None else "disabled",
                "grid_captured": grid_captured,
                "fullscreen_video_checked": fullscreen_video_checked,
                "person_detection_status": person_detection_status,
                "person_box_alignment_status": person_box_alignment_status,
                "tracking_id_alignment_status": tracking_id_alignment_status,
                "capture_error": capture_error}) + "\n")
            if not grid_captured and capture_error is None:
                try:
                    capture = capture_grid_screenshot(
                        window, args.output.with_name("wall.png"), capture_mode=args.capture_mode
                    )
                except (OSError, RuntimeError) as exc:
                    capture_error = type(exc).__name__
                    log.write(json.dumps({"event": "grid_capture_failed",
                                          "error_code": capture_error}) + "\n")
                    return
                if capture is None:
                    return
                grid_captured = True
                log.write(json.dumps({"event": "grid_captured", **capture}) + "\n")
        timer = QTimer()
        timer.timeout.connect(sample)
        timer.start(500)
        pixel_provenance_timer = None
        if pixel_provenance_enabled:
            # Native sampling is keyed to each 100th committed IPC sequence.
            # Poll cheaply on the GUI thread so Qt evidence can join that exact
            # sequence instead of a nearby/cached tile frame.
            def pixel_provenance_tick():
                nonlocal pixel_provenance_samples, pixel_provenance_next_sequence
                if (not grid_captured or capture_error is not None
                        or pixel_provenance_samples >= PIXEL_PROVENANCE_MAX_SAMPLES):
                    return
                wall = window.camera_wall
                current_sequence = int(wall.mosaic_last_sequence)
                sequence_state = pixel_provenance_sequence_state(
                    current_sequence, pixel_provenance_next_sequence
                )
                if sequence_state in {"WAIT", "INVALID"}:
                    return
                target_sequence = pixel_provenance_next_sequence
                source_id = MOSAIC_CAMERA_IDS.index(PIXEL_PROVENANCE_CAMERA_ID)
                tile = wall.tiles.get(PIXEL_PROVENANCE_CAMERA_ID)
                now = time.monotonic()
                rows_now = fresh_grid_frames(window, now)
                fullscreen_open = any(
                    item.fullscreen_dialog is not None and item.fullscreen_dialog.isVisible()
                    for item in wall.tiles.values()
                )
                if sequence_state == "SKIPPED":
                    log_event({
                        "event": "cam05_pixel_provenance_observation",
                        "status": "UNMATCHED",
                        "reason": "QT_READER_SKIPPED_NATIVE_TARGET_SEQUENCE",
                        "camera_id": PIXEL_PROVENANCE_CAMERA_ID,
                        "source_id": source_id,
                        "publication_sequence": target_sequence,
                        "qt_sequence_observed": current_sequence,
                    })
                elif (tile is None or rows_now is None or fullscreen_open
                      or wall.mosaic_last_frame is None
                      or wall.mosaic_last_frame.image is None
                      or tile.last_version != target_sequence
                      or any(row["sequence"] != target_sequence for row in rows_now.values())):
                    return
                else:
                    rect_values = tile_rect(source_id)
                    rect = QRect(*rect_values)
                    mosaic_image = wall.mosaic_last_frame.image
                    ipc_tile = mosaic_image.copy(rect.x(), rect.y(), rect.width(), rect.height())
                    tile_image = tile.current_image
                    tile.video.repaint()
                    painted_image = tile.video.grab().toImage()
                    display_size = tile.displayed_pixmap_size
                    display_rect = None
                    if display_size is not None and not display_size.isEmpty():
                        display_rect = QRect(
                            (tile.video.width() - display_size.width()) // 2,
                            (tile.video.height() - display_size.height()) // 2,
                            display_size.width(), display_size.height(),
                        )
                    qt_widget_rect = [0, 0, tile.video.width(), tile.video.height()]
                    log_event({
                        "event": "cam05_pixel_provenance_observation",
                        "status": "SAMPLED",
                        "observation_index": pixel_provenance_samples + 1,
                        "camera_id": PIXEL_PROVENANCE_CAMERA_ID,
                        "source_id": source_id,
                        "publication_sequence": target_sequence,
                        "frame_age_seconds": rows_now[PIXEL_PROVENANCE_CAMERA_ID]["frame_age_seconds"],
                        "ipc_mosaic_dimensions": [mosaic_image.width(), mosaic_image.height()],
                        "tile_rect": list(rect_values),
                        "qt_widget_rect": qt_widget_rect,
                        "qt_display_rect": (list(display_rect.getRect())
                                            if display_rect is not None else None),
                        "source_frame_identity": "JOIN_NATIVE_BY_PUBLICATION_SEQUENCE",
                        "overlay_mask": "NATIVE_RECTANGLE_MASK_JOIN_REQUIRED",
                        "host_ipc_tile": _pixel_sample_evidence(
                            ipc_tile, camera_id=PIXEL_PROVENANCE_CAMERA_ID,
                            stage="host_ipc_tile_crop", publication_sequence=target_sequence,
                            observed_monotonic_ns=time.monotonic_ns(),
                            tile_rect_value=rect_values,
                        ),
                        "qt_tile_image": _pixel_sample_evidence(
                            tile_image, camera_id=PIXEL_PROVENANCE_CAMERA_ID,
                            stage="qt_owned_tile_image", publication_sequence=target_sequence,
                            observed_monotonic_ns=time.monotonic_ns(),
                            tile_rect_value=rect_values,
                        ),
                        "qt_painted_widget": _pixel_sample_evidence(
                            painted_image, camera_id=PIXEL_PROVENANCE_CAMERA_ID,
                            stage="qt_painted_widget", publication_sequence=target_sequence,
                            observed_monotonic_ns=time.monotonic_ns(),
                            sample_rect=display_rect,
                            tile_rect_value=rect_values,
                        ),
                    })
                pixel_provenance_samples += 1
                pixel_provenance_next_sequence += PIXEL_PROVENANCE_SEQUENCE_INTERVAL

            pixel_provenance_timer = QTimer()
            pixel_provenance_timer.timeout.connect(pixel_provenance_tick)
            pixel_provenance_timer.start(20)
        verifier_timer = None
        if verifier is not None:
            # Fullscreen metadata can be frame-local. Poll the verifier often
            # enough to capture a positive frame while keeping routine status
            # logging at the existing 500 ms cadence.
            def verifier_sample():
                if not grid_captured or capture_error is not None:
                    return
                verifier.tick()
                if verifier.state == "complete" or verifier.aborted:
                    verifier_timer.stop()

            verifier_timer = QTimer()
            verifier_timer.timeout.connect(verifier_sample)
            verifier_timer.start(25)
        signal.signal(signal.SIGTERM, lambda *_: window.close())
        signal.signal(signal.SIGINT, lambda *_: window.close())
        result = app.exec()
        log.write(json.dumps({"event": "grid_capture_summary", "captured": grid_captured,
                              "capture_error": capture_error,
                              "fullscreen_sequence_state": verifier.state if verifier is not None else "disabled",
                              "fullscreen_results": verifier.results if verifier is not None else []}) + "\n")
    if result:
        return result
    if not grid_captured:
        return 2
    if verifier is not None and (verifier.state != "complete"
                                 or len(verifier.results) != len(verify_camera_ids)
                                 or not all(row.get("status") == "PASS" for row in verifier.results)):
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
