"""Host-side latest-only publisher for the existing ML IPC contracts.

The adapter accepts copied native observations. It never receives borrowed
DeepStream metadata and never performs file I/O from a GStreamer probe. Tests
use a private temporary directory; the launcher opts into the shared contract
directory only after its normal live-run preflight succeeds.
"""
from __future__ import annotations

import json
import fcntl
import math
import os
import stat
import tempfile
import threading
import time
import uuid
from pathlib import Path

from src.ipc.monitoring_telemetry_ipc_v1 import (
    DEFAULT_CAMERA_IDS, MAX_SNAPSHOT_BYTES, _nullable_camera, validate_snapshot,
)


class StagedTelemetry:
    """Keep bounded latest observations and publish only to an empty private directory."""

    OWNER = "deepstream_ml_telemetry_v1"
    LOCK_NAME = ".v11_deepstream_ml_telemetry_v1.lock"

    def __init__(self, directory: Path, *, stale_ns: int = 2_000_000_000,
                 frame_stale_ns: int = 500_000_000,
                 allow_shared_directory: bool = False) -> None:
        self.directory = Path(directory)
        info = self.directory.lstat()
        private = (stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid()
                   and stat.S_IMODE(info.st_mode) & 0o077 == 0)
        shared = (allow_shared_directory and self.directory == Path("/dev/shm")
                  and stat.S_ISDIR(info.st_mode) and info.st_mode & stat.S_ISVTX
                  and info.st_mode & 0o002)
        if not (private or shared):
            raise PermissionError("IPC directory must be private, or explicitly approved sticky /dev/shm")
        self.paths = [self.directory / "v11_monitoring_telemetry_v1.json"] + [
            self.directory / f"v11_tracked_objects_cam{i:02d}_v1.json" for i in range(1, 7)
        ]
        self.stale_ns = stale_ns
        self.frame_stale_ns = frame_stale_ns
        self.session_id = uuid.uuid4().hex
        self.generations = [f"{self.session_id}:0" for _ in DEFAULT_CAMERA_IDS]
        self.source_epochs: list[int | None] = [None] * len(DEFAULT_CAMERA_IDS)
        self.source_states: list[tuple[str, int] | None] = [None] * len(DEFAULT_CAMERA_IDS)
        self.reconnects = [0] * len(DEFAULT_CAMERA_IDS)
        self.lock = threading.Lock()
        self.publish_lock = threading.Lock()
        self.stages = [{stage: None for stage in ("decode", "mux", "pgie", "tracker", "preview")}
                       for _ in DEFAULT_CAMERA_IDS]
        self.frames: list[dict | None] = [None] * len(DEFAULT_CAMERA_IDS)
        self.pipeline_status: tuple[str, int] | None = None
        self.detector_status: tuple[bool, int] | None = None
        self.tracker_status: tuple[bool, int] | None = None
        self.native_counts = [{"decode": None, "pgie": None, "tracker": None,
                              "pgie_objects": None}
                              for _ in DEFAULT_CAMERA_IDS]
        self.last_fps_counts: list[tuple[int, int, int, int, int] | None] = [None] * 6
        self.last_fps_ns: int | None = None
        self.rate_baselines: list[dict[str, tuple[int, int]]] = [{} for _ in DEFAULT_CAMERA_IDS]
        self.measured_rates: list[dict[str, float]] = [{} for _ in DEFAULT_CAMERA_IDS]
        self.owned: dict[Path, tuple[int, int]] = {}
        self.sequence = 0
        self.lock_path = self.directory / self.LOCK_NAME
        self.lock_fd = -1
        self.lock_identity: tuple[int, int] | None = None
        self._claim_contracts()

    @classmethod
    def host_contracts(cls) -> "StagedTelemetry":
        """Claim the exact shared-memory paths consumed by the existing ML readers."""
        return cls(Path("/dev/shm"), allow_shared_directory=True)

    def _claim_contracts(self) -> None:
        flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
        try:
            self.lock_fd = os.open(self.lock_path, flags, 0o600)
            info = os.fstat(self.lock_fd)
            if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                    or stat.S_IMODE(info.st_mode) != 0o600):
                raise PermissionError("telemetry ownership lock is not private and user-owned")
            fcntl.flock(self.lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.lock_identity = (info.st_dev, info.st_ino)
            old = os.read(self.lock_fd, 4096)
            previous_session = None
            if old:
                try:
                    record = json.loads(old.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    raise RuntimeError("unrecognized telemetry ownership lock") from None
                if record.get("owner") != self.OWNER or not isinstance(record.get("session_id"), str):
                    raise RuntimeError("unrecognized telemetry ownership lock")
                previous_session = record["session_id"]
            for path in self.paths:
                try:
                    target_info = path.lstat()
                except FileNotFoundError:
                    continue
                if not self._is_previous_owned_file(path, previous_session):
                    raise FileExistsError("refusing to overwrite pre-existing ML IPC contract")
                current = path.lstat()
                if (current.st_dev, current.st_ino) != (target_info.st_dev, target_info.st_ino):
                    raise RuntimeError("stale IPC ownership changed during cleanup")
                path.unlink()
            os.ftruncate(self.lock_fd, 0)
            os.lseek(self.lock_fd, 0, os.SEEK_SET)
            os.write(self.lock_fd, json.dumps({"owner": self.OWNER,
                      "session_id": self.session_id}, separators=(",", ":")).encode())
            os.fsync(self.lock_fd)
        except Exception:
            self._release_lock(remove=False)
            raise

    def _is_previous_owned_file(self, path: Path, session_id: str | None) -> bool:
        if not session_id:
            return False
        try:
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid():
                return False
            payload = json.loads(path.read_text(encoding="utf-8"))
            if path == self.paths[0]:
                runtime = payload.get("runtime", {})
                return (runtime.get("telemetry_producer") == self.OWNER
                        and runtime.get("telemetry_session_id") == session_id)
            return (payload.get("telemetry_producer") == self.OWNER
                    and payload.get("telemetry_session_id") == session_id)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, AttributeError):
            return False

    @staticmethod
    def _source(source_id: int) -> int:
        if type(source_id) is not int or not 0 <= source_id < len(DEFAULT_CAMERA_IDS):
            raise ValueError("invalid source ID")
        return source_id

    def observe_stage(self, source_id: int, stage: str, *, count: int, timestamp_ns: int,
                      source_epoch: int | None = None) -> bool:
        index = self._source(source_id)
        if stage not in self.stages[index] or type(count) is not int or count <= 0 or type(timestamp_ns) is not int or timestamp_ns <= 0:
            raise ValueError("invalid stage observation")
        if not self.lock.acquire(blocking=False):
            return False
        try:
            if source_epoch is not None:
                if type(source_epoch) is not int or source_epoch < 0:
                    raise ValueError("invalid observed source generation")
                if self.source_epochs[index] is not None and source_epoch < self.source_epochs[index]:
                    return False
                if source_epoch != self.source_epochs[index]:
                    self._reset_source_locked(index, source_epoch)
            previous = self.stages[index][stage]
            if previous and (count <= previous[0] or timestamp_ns <= previous[1]):
                return False
            self.stages[index][stage] = (count, timestamp_ns)
            if stage == "decode":
                state = self.source_states[index]
                if state and state[0] == "reconnecting" and timestamp_ns > state[1]:
                    self.source_states[index] = ("online", timestamp_ns)
            return True
        finally:
            self.lock.release()

    def observe_progress(self, source_id: int, *, stages: list[tuple[str, int, int]],
                         pgie_objects: int, source_epoch: int) -> bool:
        index = self._source(source_id)
        if (type(pgie_objects) is not int or pgie_objects < 0
                or type(source_epoch) is not int or source_epoch < 0
                or len(stages) != 5):
            raise ValueError("invalid native progress record")
        for name, count, timestamp_ns in stages:
            if (name not in self.stages[index] or type(count) is not int or count < 0
                    or type(timestamp_ns) is not int or timestamp_ns < 0
                    or (count > 0 and timestamp_ns == 0)):
                raise ValueError("invalid native stage fields")
        if not self.lock.acquire(blocking=False):
            return False
        try:
            if self.source_epochs[index] is not None and source_epoch < self.source_epochs[index]:
                return False
            if source_epoch != self.source_epochs[index]:
                self._reset_source_locked(index, source_epoch)
            current = self.stages[index]
            for name, count, timestamp_ns in stages:
                previous = current[name]
                if previous and (count < previous[0]
                                 or (count == previous[0] and timestamp_ns > previous[1])
                                 or (count > previous[0] and timestamp_ns <= previous[1])):
                    return False
            native = self.native_counts[index]
            tracker_count = stages[3][1]
            decode_count = stages[0][1]
            pgie_count = stages[2][1]
            if (native["decode"] is not None and decode_count < native["decode"]
                    or native["pgie"] is not None and pgie_count < native["pgie"]
                    or native["tracker"] is not None and tracker_count < native["tracker"]
                    or native["pgie_objects"] is not None and pgie_objects < native["pgie_objects"]):
                return False
            advanced = False
            for name, count, timestamp_ns in stages:
                previous = current[name]
                if count > 0 and (previous is None or count > previous[0]):
                    current[name] = (count, timestamp_ns)
                    advanced = True
                    if name == "decode":
                        state = self.source_states[index]
                        if state and state[0] == "reconnecting" and timestamp_ns > state[1]:
                            self.source_states[index] = ("online", timestamp_ns)
            self.native_counts[index] = {"decode": decode_count, "pgie": pgie_count,
                                         "tracker": tracker_count,
                                         "pgie_objects": pgie_objects}
            return advanced
        finally:
            self.lock.release()

    def observe_tracker_frame(self, source_id: int, *, frame_num: int, pts_ns: int,
                              timestamp_ns: int, source_size: tuple[int, int],
                             pipeline_size: tuple[int, int], objects: list[dict],
                             detector_proposals: list[dict] | None = None,
                             source_epoch: int | None = None) -> bool:
        index = self._source(source_id)
        if (type(frame_num) is not int or frame_num < 0 or type(pts_ns) is not int or pts_ns < 0
                or type(timestamp_ns) is not int or timestamp_ns <= 0
                or len(source_size) != 2 or len(pipeline_size) != 2
                or any(type(v) is not int or v <= 0 for v in (*source_size, *pipeline_size))
                or len(objects) > 256 or (detector_proposals is not None and len(detector_proposals) > 256)):
            raise ValueError("invalid frame observation")
        camera = DEFAULT_CAMERA_IDS[index]
        clean = []
        seen = set()
        for obj in objects:
            native = obj.get("native_track_id")
            bbox = obj.get("bbox")
            if (type(native) is not int or native < 0 or native >= (1 << 64) - 1 or native in seen
                    or obj.get("class_id") != 0 or not isinstance(bbox, (list, tuple)) or len(bbox) != 4
                    or not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in bbox)
                    or not (0 <= bbox[0] < bbox[2] <= pipeline_size[0] and 0 <= bbox[1] < bbox[3] <= pipeline_size[1])):
                raise ValueError("invalid tracked object")
            seen.add(native)
            row = {"camera_id": camera, "frame_num": frame_num, "pts_ns": pts_ns,
                          "class_id": 0, "native_track_id": native, "bbox": list(bbox),
                          "bbox_source": "TRACKER", "bbox_coordinate_space": "pipeline",
                          "bbox_coordinate_width": pipeline_size[0], "bbox_coordinate_height": pipeline_size[1]}
            for key in ("detector_bbox", "tracker_bbox", "rect_params",
                        "detector_confidence", "tracker_confidence"):
                if key in obj:
                    row[key] = obj[key]
            clean.append(row)
        proposals = []
        for proposal_index, proposal in enumerate(detector_proposals or []):
            bbox = proposal.get("bbox")
            confidence = proposal.get("confidence")
            if (not isinstance(bbox, (list, tuple)) or len(bbox) != 4
                    or not all(isinstance(x, (int, float)) and not isinstance(x, bool)
                               and math.isfinite(x) for x in bbox)
                    or not (0 <= bbox[0] < bbox[2] <= pipeline_size[0]
                            and 0 <= bbox[1] < bbox[3] <= pipeline_size[1])
                    or not isinstance(confidence, (int, float)) or isinstance(confidence, bool)
                    or not math.isfinite(confidence) or not 0 <= confidence <= 1):
                raise ValueError("invalid detector proposal")
            proposals.append({"camera_id": camera, "frame_num": frame_num, "pts_ns": pts_ns,
                "proposal_index": int(proposal.get("proposal_index", proposal_index)),
                "confidence": float(confidence), "bbox": list(bbox),
                "bbox_coordinate_space": "pipeline", "bbox_coordinate_width": pipeline_size[0],
                "bbox_coordinate_height": pipeline_size[1], "source_frame_width": source_size[0],
                "source_frame_height": source_size[1]})
        frame = {"schema_version": 1, "camera_id": camera, "source_id": index,
                 "frame_num": frame_num, "pts_ns": pts_ns, "timestamp_monotonic_ns": timestamp_ns,
                 "source_frame_width": source_size[0], "source_frame_height": source_size[1],
                 "pipeline_width": pipeline_size[0], "pipeline_height": pipeline_size[1],
                 "bbox_coordinate_space": "pipeline", "bbox_coordinate_width": pipeline_size[0],
                 "bbox_coordinate_height": pipeline_size[1], "objects": clean,
                 "detector_proposals": proposals}
        if not self.lock.acquire(blocking=False):
            return False
        try:
            if source_epoch is not None:
                if type(source_epoch) is not int or source_epoch < 0:
                    raise ValueError("invalid observed source generation")
                if self.source_epochs[index] is not None and source_epoch < self.source_epochs[index]:
                    return False
                if source_epoch != self.source_epochs[index]:
                    self._reset_source_locked(index, source_epoch)
            previous = self.frames[index]
            if previous and (frame_num <= previous["frame_num"] or pts_ns < previous["pts_ns"]
                             or timestamp_ns <= previous["timestamp_monotonic_ns"]):
                return False
            frame["generation"] = self.generations[index]
            frame["source_generation"] = source_epoch
            frame["telemetry_producer"] = self.OWNER
            frame["telemetry_session_id"] = self.session_id
            self.frames[index] = frame
            return True
        finally:
            self.lock.release()

    def reset_source(self, source_id: int) -> bool:
        """Clear a source only on an actual observed lifecycle/reset event."""
        index = self._source(source_id)
        if not self.lock.acquire(blocking=False):
            return False
        try:
            self._reset_source_locked(index, (self.source_epochs[index] or 0) + 1)
            return True
        finally:
            self.lock.release()

    def _reset_source_locked(self, index: int, source_epoch: int) -> None:
        self.stages[index] = {stage: None for stage in ("decode", "mux", "pgie", "tracker", "preview")}
        self.frames[index] = None
        self.source_epochs[index] = source_epoch
        self.generations[index] = f"{self.session_id}:{source_epoch}"
        self.source_states[index] = None
        self.last_fps_counts[index] = None
        self.rate_baselines[index].clear()
        self.measured_rates[index].clear()
        self.native_counts[index] = {"decode": None, "pgie": None, "tracker": None,
                                     "pgie_objects": None}

    def observe_source_state(self, source_id: int, state: str, *, timestamp_ns: int) -> bool:
        return self.observe_source_lifecycle(source_id, state, timestamp_ns=timestamp_ns)

    def observe_source_lifecycle(self, source_id: int, state: str, *, timestamp_ns: int,
                                 source_epoch: int | None = None,
                                 count_reconnect: bool = True) -> bool:
        index = self._source(source_id)
        if state not in {"online", "reconnecting", "offline"} or type(timestamp_ns) is not int or timestamp_ns <= 0:
            raise ValueError("invalid source lifecycle observation")
        if not self.lock.acquire(blocking=False):
            return False
        try:
            previous_epoch = self.source_epochs[index]
            if source_epoch is not None:
                if type(source_epoch) is not int or source_epoch < 0:
                    raise ValueError("invalid observed source generation")
                if self.source_epochs[index] is not None and source_epoch < self.source_epochs[index]:
                    return False
                if source_epoch != self.source_epochs[index]:
                    self._reset_source_locked(index, source_epoch)
            previous = self.source_states[index]
            if previous and timestamp_ns <= previous[1]:
                return False
            if count_reconnect:
                if (source_epoch is not None and previous_epoch is not None
                        and source_epoch > previous_epoch):
                    self.reconnects[index] += source_epoch - previous_epoch
                elif state == "reconnecting" and (previous is None or previous[0] != "reconnecting"):
                    self.reconnects[index] += 1
            self.source_states[index] = (state, timestamp_ns)
            if state in {"reconnecting", "offline"}:
                self.frames[index] = None
            return True
        finally:
            self.lock.release()

    def clear_tracker_frame(self, source_id: int, *, source_epoch: int | None = None) -> bool:
        index = self._source(source_id)
        if not self.lock.acquire(blocking=False):
            return False
        try:
            if source_epoch is not None:
                if type(source_epoch) is not int or source_epoch < 0:
                    raise ValueError("invalid observed source generation")
                if self.source_epochs[index] is not None and source_epoch < self.source_epochs[index]:
                    return False
                if source_epoch != self.source_epochs[index]:
                    self._reset_source_locked(index, source_epoch)
            self.frames[index] = None
            return True
        finally:
            self.lock.release()

    def observe_pipeline(self, state: str, *, timestamp_ns: int) -> bool:
        """Record an actual pipeline lifecycle observation, never inferred from FPS."""
        if state not in {"starting", "playing", "error", "stopped"} or type(timestamp_ns) is not int or timestamp_ns <= 0:
            raise ValueError("invalid pipeline observation")
        if not self.lock.acquire(blocking=False):
            return False
        try:
            if self.pipeline_status and timestamp_ns <= self.pipeline_status[1]:
                return False
            self.pipeline_status = (state, timestamp_ns)
            return True
        finally:
            self.lock.release()

    def observe_detector(self, enabled: bool, *, timestamp_ns: int) -> bool:
        if type(enabled) is not bool or type(timestamp_ns) is not int or timestamp_ns <= 0:
            raise ValueError("invalid detector observation")
        if not self.lock.acquire(blocking=False):
            return False
        try:
            if self.detector_status and timestamp_ns <= self.detector_status[1]:
                return False
            self.detector_status = (enabled, timestamp_ns)
            return True
        finally:
            self.lock.release()

    def observe_tracker(self, enabled: bool, *, timestamp_ns: int) -> bool:
        if type(enabled) is not bool or type(timestamp_ns) is not int or timestamp_ns <= 0:
            raise ValueError("invalid tracker observation")
        if not self.lock.acquire(blocking=False):
            return False
        try:
            if self.tracker_status and timestamp_ns <= self.tracker_status[1]:
                return False
            self.tracker_status = (enabled, timestamp_ns)
            return True
        finally:
            self.lock.release()

    def observe_native_counts(self, source_id: int, *, decode: int, pgie: int,
                              tracker: int, pgie_objects: int,
                              source_epoch: int | None = None) -> bool:
        index = self._source(source_id)
        values = (decode, pgie, tracker, pgie_objects)
        if any(type(value) is not int or value < 0 for value in values):
            raise ValueError("invalid native counters")
        if not self.lock.acquire(blocking=False):
            return False
        try:
            if source_epoch is not None:
                if type(source_epoch) is not int or source_epoch < 0:
                    raise ValueError("invalid observed source generation")
                if self.source_epochs[index] is not None and source_epoch < self.source_epochs[index]:
                    return False
                if source_epoch != self.source_epochs[index]:
                    self._reset_source_locked(index, source_epoch)
            previous = self.native_counts[index]
            if any(previous[name] is not None and value < previous[name]
                   for name, value in zip(("decode", "pgie", "tracker", "pgie_objects"), values)):
                return False
            self.native_counts[index] = dict(zip(("decode", "pgie", "tracker", "pgie_objects"), values))
            return True
        finally:
            self.lock.release()

    def _atomic_owned_write(self, path: Path, data: bytes) -> None:
        if len(data) > MAX_SNAPSHOT_BYTES:
            raise ValueError("IPC payload too large")
        fd, temporary = tempfile.mkstemp(prefix=".telemetry-", dir=self.directory)
        try:
            with os.fdopen(fd, "wb") as out:
                os.fchmod(out.fileno(), 0o600)
                out.write(data)
            if path not in self.owned:
                os.link(temporary, path, follow_symlinks=False)
            else:
                info = path.lstat()
                if (info.st_dev, info.st_ino) != self.owned[path]:
                    raise RuntimeError("IPC ownership changed")
                os.replace(temporary, path)
            info = path.lstat()
            self.owned[path] = (info.st_dev, info.st_ino)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    def publish_once(self, *, now_ns: int | None = None, epoch_ms: int | None = None) -> bool:
        """Run from a publisher thread; overlapping publication is dropped."""
        if not self.publish_lock.acquire(blocking=False):
            return False
        try:
            self._publish_once(now_ns=now_ns, epoch_ms=epoch_ms)
            return True
        finally:
            self.publish_lock.release()

    def _publish_once(self, *, now_ns: int | None = None, epoch_ms: int | None = None) -> None:
        now_ns = time.monotonic_ns() if now_ns is None else now_ns
        epoch_ms = time.time_ns() // 1_000_000 if epoch_ms is None else epoch_ms
        with self.lock:
            stages = [dict(row) for row in self.stages]
            frames = [dict(frame) if frame is not None else None for frame in self.frames]
            pipeline = self.pipeline_status
            detector = self.detector_status
            tracker = self.tracker_status
            source_states = list(self.source_states)
            source_epochs = list(self.source_epochs)
            reconnects = list(self.reconnects)
            counts = [dict(x) for x in self.native_counts]
        rows = []
        current_counts: list[tuple[int, int, int, int, int]] = []
        for index, camera in enumerate(DEFAULT_CAMERA_IDS):
            row = _nullable_camera(camera)
            for stage, key in (("decode", "age_since_last_decoded_frame_ms"),
                               ("pgie", "age_since_last_pgie_frame_ms"),
                               ("tracker", "age_since_last_tracker_output_ms"),
                               ("preview", "age_since_last_preview_ms")):
                observation = stages[index][stage]
                if observation and 0 <= now_ns - observation[1]:
                    row[key] = (now_ns - observation[1]) / 1_000_000
            decode = stages[index]["decode"]
            state = source_states[index]
            decode_fresh = bool(decode and 0 <= now_ns - decode[1] <= self.stale_ns)
            online = decode_fresh and not (state and state[0] in {"reconnecting", "offline"} and state[1] >= decode[1])
            source_state = state[0] if state else None
            current_state = ("ONLINE" if online else
                             "RECONNECTING" if source_state == "reconnecting" else "OFFLINE")
            row.update(online=online, current_state=current_state,
                       source_generation=source_epochs[index], reconnects=reconnects[index])
            d = stages[index]["decode"]
            m = stages[index]["mux"]
            p = stages[index]["pgie"]
            t = stages[index]["tracker"]
            v = stages[index]["preview"]
            current_counts.append((d[0] if d else 0, p[0] if p else 0,
                                   t[0] if t else 0, v[0] if v else 0,
                                   m[0] if m else 0))
            # Native progress arrives about once per second; publication runs
            # four times per second. Measure between actual counter observations
            # and retain that measurement only while the stage stays fresh.
            for name, observation in stages[index].items():
                if observation is None:
                    continue
                previous = self.rate_baselines[index].get(name)
                count, observed_ns = observation
                if previous and count > previous[0] and observed_ns > previous[1]:
                    self.measured_rates[index][name] = (
                        (count - previous[0]) * 1e9 / (observed_ns - previous[1]))
                if previous is None or count > previous[0]:
                    self.rate_baselines[index][name] = observation
            def fresh_rate(name: str) -> float | None:
                observed = stages[index][name]
                return (self.measured_rates[index].get(name)
                        if observed and 0 <= now_ns - observed[1] <= self.stale_ns else None)
            row["source_fps"] = fresh_rate("decode")
            row["mux_fps"] = fresh_rate("mux")
            row["infer_hz"] = fresh_rate("pgie")
            row["tracker_fps"] = fresh_rate("tracker")
            row["preview_fps"] = fresh_rate("preview")
            # render_fps denotes Qt presentation in the reader contract.
            # Native tracker throughput is reported separately above.
            row["tracker_active"] = bool(tracker and tracker[0] and t and 0 <= now_ns - t[1] <= self.stale_ns)
            current_frame = frames[index]
            row["current_box_count"] = (
                len(current_frame["objects"])
                if current_frame and 0 <= now_ns - current_frame["timestamp_monotonic_ns"]
                <= self.frame_stale_ns else None
            )
            row["detections_total"] = counts[index].get("pgie_objects")
            row["preview_exported"] = v[0] if v else None
            rows.append(row)
        required_ages = ("age_since_last_decoded_frame_ms", "age_since_last_pgie_frame_ms",
                         "age_since_last_tracker_output_ms", "age_since_last_preview_ms")
        source_pipeline_fresh = all(row["online"] and all(
            row[key] is not None and row[key] <= self.stale_ns / 1_000_000
            for key in required_ages[:3]) for row in rows)
        preview_fresh = all(row[required_ages[3]] is not None
                            and row[required_ages[3]] <= self.stale_ns / 1_000_000 for row in rows)
        self.sequence += 1
        pipeline_fresh = bool(pipeline and 0 <= now_ns - pipeline[1] <= self.stale_ns)
        detector_enabled = detector[0] if detector else None
        tracker_configured = bool(tracker and tracker[0])
        if detector_enabled and not all(row["age_since_last_pgie_frame_ms"] is not None
                                        and row["age_since_last_pgie_frame_ms"] <= self.stale_ns / 1_000_000
                                        for row in rows):
            detector_enabled = None
        status = pipeline[0] if pipeline_fresh and pipeline else "offline"
        shared_status = ("unhealthy" if status == "error" else
                         "healthy" if status == "playing" and source_pipeline_fresh and preview_fresh
                         and detector_enabled is True and tracker_configured else "unknown")
        # Keep the raw IPC readiness fields consistent with the ML health
        # endpoint.  A camera count alone is insufficient: every source must
        # have fresh decode, PGIE, tracker and correlated preview evidence,
        # while the observed shared pipeline and detector remain healthy.
        required_ready_ages = (
            "age_since_last_decoded_frame_ms",
            "age_since_last_pgie_frame_ms",
            "age_since_last_tracker_output_ms",
            "age_since_last_preview_ms",
        )
        camera_stages_fresh = (
            len(rows) == len(DEFAULT_CAMERA_IDS)
            and tuple(row["camera_id"] for row in rows) == DEFAULT_CAMERA_IDS
            and all(
                row["online"] is True
                and row["current_state"] == "ONLINE"
                and all(
                    isinstance(row[key], (int, float))
                    and not isinstance(row[key], bool)
                    and 0 <= row[key] <= self.stale_ns / 1_000_000
                    for key in required_ready_ages
                )
                for row in rows
            )
        )
        six_camera_ready = (
            status == "playing"
            and shared_status == "healthy"
            and detector_enabled is True
            and camera_stages_fresh
        )
        document = {"schema_version": 1, "sequence": self.sequence, "generated_monotonic_ns": now_ns,
                    "generated_epoch_ms": epoch_ms,
                    "runtime": {"status": "live" if status == "playing" else "offline", "process_status": "running" if status in {"playing", "starting"} else "stopped",
                                "analytics_status": ("unavailable" if status != "playing" else
                                                      "ready" if six_camera_ready else "degraded"),
                                "six_camera_ready": six_camera_ready,
                                "six_camera_readiness": "ready" if six_camera_ready else "not_ready",
                                "online_camera_count": sum(1 for row in rows if row["online"]),
                                "camera_count": 6, "rtsp_source_count": 6,
                                "shared_pipeline_status": shared_status,
                                "pipeline_observed_state": status if pipeline_fresh else "unknown",
                                "detector_enabled": detector_enabled,
                                "tracker_active": tracker_configured and all(row["tracker_active"] for row in rows),
                                "preview_freshness_complete": preview_fresh,
                                "telemetry_producer": self.OWNER,
                                "telemetry_session_id": self.session_id},
                    "cameras": rows}
        validate_snapshot(document, expected_camera_ids=DEFAULT_CAMERA_IDS)
        self._atomic_owned_write(self.paths[0], json.dumps(document, allow_nan=False, separators=(",", ":")).encode())
        for index, frame in enumerate(frames):
            if frame is not None and 0 <= now_ns - frame["timestamp_monotonic_ns"] <= self.frame_stale_ns:
                frame["telemetry_producer"] = self.OWNER
                frame["telemetry_session_id"] = self.session_id
                self._atomic_owned_write(self.paths[index + 1], json.dumps(frame, allow_nan=False, separators=(",", ":")).encode())
            else:
                self._remove_owned(self.paths[index + 1])
        self.last_fps_counts = current_counts
        self.last_fps_ns = now_ns

    def _remove_owned(self, path: Path) -> None:
        identity = self.owned.get(path)
        if identity is None:
            return
        try:
            info = path.lstat()
            if (info.st_dev, info.st_ino) == identity:
                path.unlink()
        except FileNotFoundError:
            pass
        self.owned.pop(path, None)

    def close(self) -> bool:
        if not self.publish_lock.acquire(timeout=1.0):
            return False
        try:
            for path in tuple(self.owned):
                self._remove_owned(path)
            self._release_lock(remove=True)
            return True
        finally:
            self.publish_lock.release()

    def _release_lock(self, *, remove: bool) -> None:
        fd = self.lock_fd
        if fd < 0:
            return
        if remove and self.lock_identity is not None:
            try:
                info = self.lock_path.lstat()
                if (info.st_dev, info.st_ino) == self.lock_identity:
                    self.lock_path.unlink()
            except FileNotFoundError:
                pass
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)
            self.lock_fd = -1
