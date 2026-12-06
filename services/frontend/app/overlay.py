"""Coordinate-space validation and scaling, independent of Qt rendering."""
from __future__ import annotations

import os


VERIFIED_LIVE_SOURCE_DIMENSIONS = {
    "CAM01": (2560, 1440),
    "CAM04": (3200, 1800),
}


def source_overlay_dimensions(camera_id: str, source_mode: str = "live",
                             frame_snapshot: dict | None = None) -> tuple[int, int]:
    """Return the pixel coordinate space used by native tracker boxes for this source.

    Offline files use a 1920x1080 coordinate canvas by default. Live cameras
    may negotiate different native dimensions. Prefer dimensions carried with
    the exact image/tracker snapshot; the static per-camera map is only a
    fallback for older feeds that lack source geometry.
    """
    if source_mode == "live" and isinstance(frame_snapshot, dict):
        try:
            if frame_snapshot.get("camera_id") == camera_id:
                width = int(frame_snapshot.get("source_frame_width", 0))
                height = int(frame_snapshot.get("source_frame_height", 0))
                if width > 0 and height > 0:
                    return width, height
        except (TypeError, ValueError):
            pass
    key = camera_id.upper().replace("-", "")
    default_width = os.getenv("CAMERA_OVERLAY_WIDTH", "1920")
    default_height = os.getenv("CAMERA_OVERLAY_HEIGHT", "1080")
    if source_mode != "live":
        return max(1, int(default_width)), max(1, int(default_height))
    verified_width, verified_height = VERIFIED_LIVE_SOURCE_DIMENSIONS.get(key, (int(default_width), int(default_height)))
    width = os.getenv(f"CAMERA_OVERLAY_WIDTH_{key}", verified_width)
    height = os.getenv(f"CAMERA_OVERLAY_HEIGHT_{key}", verified_height)
    return max(1, int(width)), max(1, int(height))


def scale_overlay_bbox(
    bbox: list[float] | tuple[float, ...],
    image_width: int,
    image_height: int,
    source_width: int,
    source_height: int,
) -> tuple[int, int, int, int]:
    """Scale a source-space bbox into the displayed frame's pixel space."""
    left, top, right, bottom = (float(value) for value in bbox[:4])
    sx = image_width / max(1, source_width)
    sy = image_height / max(1, source_height)
    return int(left * sx), int(top * sy), int(right * sx), int(bottom * sy)


def bbox_coordinate_dimensions(
    row: dict, fallback: tuple[int, int] | None = None,
) -> tuple[int, int] | None:
    """Return the bbox's declared pixel space, never guessing pipeline space.

    A DeepStream pipeline-space rectangle is measured on the nvstreammux
    canvas. Its decoded source dimensions are descriptive metadata only and
    must never be used to scale that rectangle. If a pipeline-space record is
    incomplete or internally inconsistent, return None so the caller can
    fail closed instead of painting a displaced box.
    """
    try:
        coordinate_space = row.get("bbox_coordinate_space")
        bbox_width = int(row.get("bbox_coordinate_width") or 0)
        bbox_height = int(row.get("bbox_coordinate_height") or 0)
        pipeline_width = int(row.get("pipeline_width") or 0)
        pipeline_height = int(row.get("pipeline_height") or 0)
        if coordinate_space == "pipeline":
            width = bbox_width or pipeline_width
            height = bbox_height or pipeline_height
            if width <= 0 or height <= 0:
                return None
            if ((pipeline_width > 0 and width != pipeline_width)
                    or (pipeline_height > 0 and height != pipeline_height)):
                return None
            return width, height

        if coordinate_space == "source":
            width = bbox_width or int(row.get("source_frame_width") or 0)
            height = bbox_height or int(row.get("source_frame_height") or 0)
        else:
            width = bbox_width or pipeline_width or int(row.get("source_frame_width") or 0)
            height = bbox_height or pipeline_height or int(row.get("source_frame_height") or 0)
    except (TypeError, ValueError):
        return None
    if width > 0 and height > 0:
        return width, height
    if fallback is not None and fallback[0] > 0 and fallback[1] > 0:
        return fallback
    return None


def snapshot_bbox_coordinate_dimensions(
    snapshot: dict, fallback: tuple[int, int] | None = None,
) -> tuple[int, int] | None:
    """Validate the frame-level bbox contract before joining UI objects."""
    dimensions = bbox_coordinate_dimensions(snapshot, fallback)
    if snapshot.get("bbox_coordinate_space") == "pipeline":
        try:
            pipeline_dimensions = (int(snapshot["pipeline_width"]),
                                  int(snapshot["pipeline_height"]))
        except (KeyError, TypeError, ValueError):
            return None
        if dimensions is None or dimensions != pipeline_dimensions:
            return None
    return dimensions


def snapshot_bbox_rows(
    snapshot: dict, key: str, dimensions: tuple[int, int] | None,
) -> list[dict]:
    """Return only rows whose bbox space agrees with the frame contract."""
    if dimensions is None:
        return []
    rows = snapshot.get(key, [])
    if not isinstance(rows, list):
        return []
    clean: list[dict] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        row_dimensions = bbox_coordinate_dimensions(row, dimensions)
        if row_dimensions != dimensions:
            continue
        clean.append(row | {"bbox_coordinate_width": dimensions[0],
                            "bbox_coordinate_height": dimensions[1]})
    return clean
