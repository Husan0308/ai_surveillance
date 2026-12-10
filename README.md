# AI Surveillance — six-camera person detection and tracking

A single DeepStream 9.1 pipeline processes six authorized RTSP camera streams. PeopleNet detects persons, NvDCF assigns camera-local track IDs, and the PySide6 Camera Wall presents the video, bounding boxes and IDs, with fullscreen views. No face recognition, cross-camera re-identification, mapping, calibration, recording or experimental detector is part of the daily application.

## Start and stop

Run from the project directory in the authorized Ubuntu desktop session. Prepare the host Python environment explicitly:

```bash
bash scripts/setup_runtime.sh
bash scripts/start.sh
# In a separate terminal, as the same user:
bash scripts/stop.sh
```

The start and stop scripts delegate to the unchanged canonical launcher, `scripts/six_camera_live/monitor.sh`. The monitor owns one container and one camera wall; closing the wall or requesting stop performs bounded cleanup. Daily operation does not have a fixed test duration.

## Runtime architecture

```text
6 RTSP cameras -> NVIDIA decode / nvstreammux
              -> PeopleNet Person detection -> NvDCF tracking
              -> native OSD + mosaic / telemetry IPC -> Qt Camera Wall
```

- `config/`: six-camera mapping and pinned DeepStream platform.
- `services/gpu/runtime/`: native pipeline launch, configuration, source health, resource ownership and diagnostics.
- `services/camera_v11/`: video, tracking and telemetry IPC contracts.
- `services/frontend/`: Qt wall and fullscreen rendering.
- `services/shared/`: configuration, credentials, host runtime and deployment contracts.
- `services/api_service/` and `services/ml_service/`: existing health adapters. They are not separate detection pipelines and are not started by the daily launcher.
- `scripts/`: setup, native build preparation, daily entry points, opt-in validation and diagnostics.
- `requirements/`, `tests/`, `deploy/`: pinned host dependencies, regression tests and optional 24/7 deployment templates.

## Required external runtime assets

A fresh Git clone is **not yet a self-contained runnable installation**. The exact runtime inputs and supported platform are described in [daily operation](docs/six_camera_daily_operation.md) and [runtime foundation](docs/RUNTIME_FOUNDATION.md). In particular the existing launcher requires:

- `.runtime/full-stack-venv/` (created by the setup script).
- The exact SHA256-pinned native person-filter viewer under `.runtime/six-camera-person-filter-v1/`.
- `.runtime/six-source-recorded-validation-20261024-r1/` (model, labels, compatible TensorRT engine).
- `.runtime/cam-all-live-fontfix-20261026-r1/infer_config.txt`.
- Authorized site-specific camera credentials and access, a compatible NVIDIA GPU/driver, Docker, the pinned DeepStream image and a desktop X11 session.

Obtain missing project-owned native source and model assets through an authorized private backup or a reproducible build/retrieval process. Never commit credentials, private camera material or hardware-specific generated runtime files to this public repository. Do not bypass manifest, checksum, camera ownership or resource safety guards.

## Verification

Run existing regression tests without opening cameras after preparing the host environment:

```bash
QT_QPA_PLATFORM=offscreen PYTHONNOUSERSITE=1 .runtime/full-stack-venv/bin/python -m pytest -q
```

Some validation tests require compatible local native artifacts or a supported system environment; report such cases explicitly. Live GPU and camera validation requires authorization and must not interfere with an existing monitoring session.

This cleanup retains the runtime implementation and regression suite from source commit [`5587fd9b`](https://github.com/Husan0308/ai_surveillance/commit/5587fd9bfe1351b05598ea1760093f5c356237d3). Historical calibration records, ReID experiments and obsolete reports are excluded from this branch's active tree. They remain accessible in the source commit; this is not a public-history purge. No new production acceptance or successful fresh-clone/live-GPU test is claimed by this cleanup.

See [runtime boundaries](docs/MODULE_BOUNDARIES.md) for the retained execution path and opt-in validators.

Optional 24/7 deployment: the original [installation and rollback instructions](https://github.com/Husan0308/ai_surveillance/blob/3339801769193e5fd7ccddedde0bc9ab34582ab6/deploy/six-camera-24x7/README.md) and [reliability-trial procedure](https://github.com/Husan0308/ai_surveillance/blob/3339801769193e5fd7ccddedde0bc9ab34582ab6/deploy/six-camera-24x7/RELIABILITY-TRIAL.md) remain in Git history. The staged units are not installed automatically and still require separate deployment and camera authorization.
