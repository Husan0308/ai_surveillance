"""Verify actual deepstream-app KITTI tracker output after a local GPU smoke test."""

import math
import re
from collections import defaultdict
from pathlib import Path

from .camera import IDS


def verify_tracks(directory: Path) -> None:
    tracks = defaultdict(set)
    for path in directory.glob("*.txt"):
        name = re.fullmatch(r"0+_(\d+)_(\d+)", path.stem)
        if not name:
            raise ValueError("unexpected KITTI filename")
        stream, frame = map(int, name.groups())
        if stream >= len(IDS):
            raise ValueError("unknown source in tracker output")
        for line in path.read_text().splitlines():
            fields = line.split()
            if len(fields) < 9 or fields[0].lower() != "person":
                raise ValueError("invalid or non-person tracker row")
            track = int(fields[1])
            if not 0 <= track < (1 << 64) - 1:
                raise ValueError("invalid native track ID")
            left, top, right, bottom = box = tuple(map(float, fields[5:9]))
            if not all(map(math.isfinite, box)) or right <= left or bottom <= top:
                raise ValueError("invalid person bounding box")
            tracks[stream, track].add(frame)

    for index, name in enumerate(IDS):
        if not any(source == index and len(frames) >= 3 for (source, _), frames in tracks.items()):
            raise RuntimeError(f"{name}: no Person ID observed in three distinct frames")
