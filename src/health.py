"""Monitor native per-source DeepStream FPS without a second video reader."""

import math
import re

from .camera import IDS

PAIR = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*\(\s*[0-9]+(?:\.[0-9]+)?\s*\)")


class FpsGuard:
    def __init__(self, start: float, timeout: float = 120):
        self.timeout = timeout
        self.start = start
        self.last_good = None
        self.ready = False

    def feed(self, line: str, now: float) -> None:
        line = line.strip()
        if not line.startswith("**PERF:"):
            return
        data = line.removeprefix("**PERF:")
        pairs = PAIR.findall(data)
        if len(pairs) != len(IDS) or PAIR.sub("", data).strip():
            return
        fps = list(map(float, pairs))
        if not all(math.isfinite(value) and value >= 5 for value in fps):
            if self.ready:
                raise RuntimeError("camera below 5 FPS")
            self.last_good = None
            return
        if self.last_good is not None and now - self.last_good <= 15 and not self.ready:
            self.ready = True
            print("Six camera streams ready", flush=True)
        self.last_good = now

    def check(self, now: float) -> None:
        if not self.ready and now - self.start >= self.timeout:
            raise RuntimeError("six-camera startup timed out")
        if self.ready and now - self.last_good > 15:
            raise RuntimeError("no fresh six-source FPS report")
