# AI Surveillance — Six-Camera Person Detection

The daily application uses one DeepStream 9.1 pipeline for six RTSP cameras,
PeopleNet person detection, NVIDIA hardware decoding, and per-camera NvDCF
tracking. The Qt application displays the same pipeline in a 3×2 Camera Wall
with per-camera fullscreen views.

## Daily operation

Start the existing foreground launcher from the desktop session:

```bash
bash scripts/six_camera_live/monitor.sh start
```

Stop it from another terminal as the same user:

```bash
bash scripts/six_camera_live/monitor.sh stop
```

The fixed camera mapping is CAM-01→101, CAM-02→201, CAM-03→301,
CAM-04→601, CAM-05→501, and CAM-06→401. Credentials are resolved from the
existing protected local configuration and are not stored in this repository.

Daily operation has no 13-hour timeout. The launcher owns one DeepStream
container, checks source freshness and resource ownership, and performs bounded
shutdown and exact-container cleanup. It does not record video or restart
automatically. Follow [six-camera daily operation](docs/six_camera_daily_operation.md)
for the runtime inputs and shutdown contract.

## Detection and tracking

The selected live configuration runs PeopleNet and filters output to the
Person class, followed by NVIDIA NvDCF. Boxes and camera-local track IDs come
from the native DeepStream path. Track IDs are not cross-camera identities.
Mosaic IPC v4 does not prove exact source-frame-to-tile identity; Qt freshness
and native per-source progress are separate evidence.

## Supported application and validation

`scripts/six_camera_live/monitor.sh` is the only supported daily application
entry point. `scripts/six_camera_live/validate_18m.py` and
`scripts/six_camera_live/soak_13h.sh` are isolated validation tools; they are
not part of normal startup. They retain their independent duration, telemetry,
resource, and cleanup contracts.

Legacy YOLO, MV3DT, ReID, identity, mapping, calibration, and duplicate camera
processing entry points have been decommissioned from the active source tree.
Historical reports, private review data, protected configuration, model files,
and `.runtime` evidence are preserved separately and are not supported launch
paths. See [`docs/cleanup_audit_20261110.md`](docs/cleanup_audit_20261110.md)
for the retained dependency boundary and rollback record.

## Cleanup v2 and test scope

The current person-filter viewer is staged, not live-validated by this cleanup. See `config/runtime-manifest.json` and [cleanup v2](docs/PRODUCTION_CLEANUP_V2.md). Install portable offline test dependencies with `python -m pip install -r requirements-dev.txt`. Run `bash scripts/test_offline.sh` without cameras or GPU; physical acceptance is separate.
