# Six-Camera Legacy Decommission Audit — 2026-11-10

## Decision

**DECOMMISSION_PARTIAL.** The discontinued YOLO, MV3DT/ReID, room-pair identity,
map/calibration, and duplicate validation implementations were removed from the
active source tree, with deleted material and private evidence retained in
verified local snapshots. The retained-core suite has one known failing test:
`test_gpu_live_launcher_keeps_runtime_approval_checks` checks two CLI names
that are absent from the launcher and even from the original branch baseline.
The real guard paths were inspected and pass the other regressions, but that
test was not edited after automatic review rejected removing its assertions
without an equivalent replacement. Thus the full retained suite is not green.
No live detection/tracking claim follows from this offline work.

## Inventory and safety baseline

The initial inventory recorded 542 tracked paths, 16 modified tracked paths,
and 151 untracked status entries. The ignored `.runtime` tree was inventoried
at approximately 129,000 files / 260 GB; runtime artifacts were not bulk-read
or recursively removed. The current status is 37 modified tracked paths, 425
tracked deletions, and 67 untracked status entries. The branch is
`cleanup/six-camera-person-only-20261110`, based at
`787d54e004285b14a316e1467e73d677cb73eae0`.

There are 117 tracked files remaining in the working tree (542 baseline minus
425 pending deletions). Git still reports the original 542 index paths because
these changes are uncommitted. The exact 529-path decommission inventory is
[cleanup_phase3_removed_files_20261110.txt](cleanup_phase3_removed_files_20261110.txt):
425 tracked paths plus 104 local-only paths, with no duplicate entries. It
covers 110 removed feature-specific test files. Deleted tracked file contents
account for 98,108 text lines; archived local-only text files account for
10,984 more, for 109,092 text lines total. Sixty-seven local-only binary/cache
artifacts are not counted as lines. The removed path manifest includes source,
configs, launchers, tests, historical workflow docs, and orphaned bytecode.

The original pre-cleanup snapshot is private under
`.runtime/cleanup-snapshot-20261110/` (directory mode 0700; files mode 0600).
Its 166-file archive manifest was checked entry by entry; patch and archive
hashes match the recorded manifest:

- tracked worktree patch: `85238013d8825879fcd6a016e20227a366f92d5ee46d78b7b3e200ca8c9e2335`
- untracked worktree archive: `1b97c537cf3f7b6d87c486f971b92e8bc16ba116fd5eb7a5088d7b2b09b4c1fa`

The Phase 3 snapshot under `.runtime/cleanup-phase3-snapshot-20261110/` also
passes its `SHA256SUMS`; the source-tree archive and tracked patch are verified.
Private exact-original archives have per-file manifests and verified hashes,
including:

- `retired-mv3dt-configs.tar.gz`: `05af7f9c8583f95c50760eae61bdcc0927d3717e3b24f97cbc2b69217ee03145`
- `retired-mv3dt-service-residuals.tar.gz`: `04c71034b9fd91d4a9911467eea734f58e64464fcacb9e109ff78b42230ddf20`
- `retired-entrance-reid-workflow-code.tar.gz`: `89635eeac75ec4f36311b3c4c722b5ced62db883f8d8453abf7da0e6a8bf7ea8`
- `retired-historical-legacy-docs.tar.gz`: `56cfdb8491f313b9ae46e4d5785f3985a6bb70c4159f7fa8d8c69f5fce801694`
- `retired-legacy-orphan-bytecode.tar.gz`: `576caa3ccf4c4ddb9dad53b8c42b8f642aa6b64a06578070fdf7bb3331444b06`
- `retired-historical-legacy-docs.tar.gz`: `56cfdb8491f313b9ae46e4d5785f3985a6bb70c4159f7fa8d8c69f5fce801694`
- `retired-legacy-orphan-bytecode.tar.gz`: `576caa3ccf4c4ddb9dad53b8c42b8f642aa6b64a06578070fdf7bb3331444b06`

All archives are local, mode 0600, and contain their original relative paths.
Their manifests were checked against the archived member bytes before the
source copies were removed. The `.runtime` evidence, recordings, screenshots,
model weights, credentials, `.env` backups, nested `repo/`, and unrelated
service data were not deleted. Private ReID review media and experiment reports
remain intact; only the experiment's executable/configuration inputs were
archived out of the active source tree.

### Rollback

To reconstruct the exact pre-cleanup worktree without touching this branch,
create a separate worktree at the recorded HEAD, apply the snapshot patch, and
extract the worktree archive there. Validate each restored path against
`manifest.json`. The Phase 3 per-feature archives can be extracted into a
separate recovery copy to restore later-retired files. On this uncommitted
branch, tracked deletions are also individually recoverable from HEAD using
the exact paths in the removal manifest; do not use broad reset/clean commands.

## Retained execution path

```text
scripts/six_camera_live/monitor.sh start
  -> services.gpu.runtime.live_launcher
  -> exact-owned DeepStream container and six configured RTSP sources
  -> NVIDIA hardware decode -> nvstreammux -> PeopleNet Person filter -> NvDCF
  -> OSD / mosaic and native source-progress telemetry
  -> mosaic/telemetry IPC -> services.frontend.app.main -> Qt CameraWall
```

The mapping remains CAM-01→101, CAM-02→201, CAM-03→301, CAM-04→601,
CAM-05→501, CAM-06→401. `monitor.sh` is the sole supported daily application
entry point. The independent `validate_18m.py` and `soak_13h.sh start --fix7c`
paths remain as opt-in validation tools; neither changes normal startup. The
staged `deploy/six-camera-24x7` unit templates are retained because they call
the same `monitor.sh`; their README says they are not installed, enabled, or
started by this cleanup. The daily app has no 13-hour runtime limit.

The production executable remains unchanged:

- `.runtime/deepstream-rtsp-pause-suppression-reporting-20261030-r1/sources/apps/sample_apps/deepstream-app/deepstream-app`
- SHA256 `2602a28a191e3b8671e5e9e4d4fda1fc98d428b70b2d4235bfea8684c269483e`
- Build ID `e8e54a7fdbb250f38f4edba68ce4c10ffac54a49`

The separate Fix 7C candidate remains unchanged and is not selected by normal
startup:

- `.runtime/deepstream-fix7c-live-20261101/deepstream-app`
- SHA256 `4bad12623814d7f89d1c8f57bcc10d9d811b52a24660430305fa9517fcdd5199`

`scripts/six_camera_live/monitor.sh` remains SHA256
`fab0c7339ae627cd84cc6aa1b44e0b8919661767d04cfb72d5eafa2d551f0585`.
No native binary was rebuilt or replaced.

## Audit classification

| Class | Components and rationale |
|---|---|
| **KEEP** | `monitor.sh`, `live_launcher.py`, live config/health, camera source setup, credentials resolver/redaction, native DeepStream viewer, PeopleNet and person-only filter, NvDCF local IDs, source generations/frame ownership, source reconnect/freshness checks, resource limits, locks, bounded telemetry/output pump, exact-container cleanup. These are on the daily or required validation path. |
| **KEEP** | `services/camera_v11` preview, mosaic, telemetry and tracked-object IPC; native mosaic branch; Qt `CameraWall`, grid/fullscreen, source-coordinate transform and paint telemetry. These carry video, boxes, local IDs, source progress, or required acceptance evidence. GStreamer/NvBufSurface memory mapping is retained; it is not a spatial visualization. |
| **KEEP** | `services/api_service` and `services/ml_service` health endpoints and the frontend's health client. The retained API surfaces are health/readiness only; retired room-pair, tracked-object, camera-registry, and analytics-feature routes are tested as absent. `deploy/six-camera-24x7` remains a staged wrapper for the same daily launcher. |
| **SIMPLIFY** | `main.py`, `api_client.py`, and `camera_wall.py`: removed room-pair identity/enrollment UI and polling. The wall keeps six cards, fullscreen, native frame/PTS-aligned boxes, local NvDCF IDs, source geometry, FPS and health indicators. Current geometry/diagnostic environment keys were renamed from legacy MV3DT labels without changing defaults. |
| **SIMPLIFY** | `config/cameras.yaml`: removed unused top-level YOLO `detection`, ByteTrack `tracking`, and legacy `display` blocks. The `cameras` and `deepstream` subtrees were semantically hash-checked unchanged. |
| **REMOVE** | 529 exact active-tree paths listed in the removal manifest: standalone MV3DT/map and floor-plan implementations, cross-camera identity/OSNet/ReID/Kafka, face/enrollment and room-pair UI/API, YOLO/V13 detector/tracker pipelines and candidate builders, duplicate camera-validation/calibration workflows, exclusive tests/configs/dependencies, the old full-stack launcher, and orphaned bytecode. The remaining ReID review media and reports are preserved as local evidence. |
| **ARCHIVE** | Historical root/docs and RTSP request/proposal records, old ReID reports/media, pre-cleanup config, and retired source copies are retained locally in existing evidence locations or private `.runtime` archives. They are not supported entry points. The nested `repo/` and ignored `.runtime` tree were left untouched. |
| **UNCERTAIN** | No unresolved legacy runtime dependency was found in the supported source paths. Operational behavior of the staged 24×7 service templates and real camera/GPU behavior remains untested; those are validation limits, not evidence of a remaining legacy dependency. |

The only active legacy-name references in source are explanatory README text or
negative tests checking that removed endpoints stay absent. `scripts/dev_room_mv3dt`
no longer contains runnable source; its old request/proposal material is in the
private archive. `services/mv3dt_staging`, `services/mv3dt_room`, and
`services/frontend/sentinel_v1` no longer contain active source modules.

## Exact edits and retired commands

The exact removed paths are in
[cleanup_phase3_removed_files_20261110.txt](cleanup_phase3_removed_files_20261110.txt).
Important retired commands/entrypoints include:

- `scripts/start_full_live_stack.sh` and `scripts/full_stack_runtime.py`
- YOLO entry points `scripts/validate_yolo26m_person.py`,
  `scripts/validate_yolo26m_tracker.py`, and `scripts/run_secondary_yolo_context_deepstream.py`
- duplicate camera/candidate launchers under `scripts/cam_six_validation/`,
  `scripts/run_cam05_*`, `scripts/run_*candidate*`, and `scripts/run_*v13*`
- MV3DT launch/build tools including `scripts/dev_room_mv3dt/run_room_pair.py`,
  `run_startup_gate.py`, `run_nvdcf_causal_experiment.py`, and its native build
- calibration recorders and launchers including `scripts/record_entrance_calibration.sh`
  and `scripts/run_entrance_calibration_r6.py`
- room-pair enrollment/acceptance panel and the unused MJPEG preview reader

Removed runtime-lock dependencies were `kafka-python`, `torchreid`, and
`opencv-python-headless`; source/import search and the retained suite found no
remaining dependency. `services/shared/credential_redaction.py` was retained as
the shared RTSP secret-scrubbing implementation and has focused regressions.

Modified core/documentation files include `.env.example`, `README.md`,
`config/cameras.yaml`, `requirements/runtime-host.lock.txt`, `services/shared/deployment.py`,
`services/frontend/app/{main.py,api_client.py,camera_wall.py}`,
`scripts/{runtime_foundation.py,native_shutdown_diagnostics.py,validate_production_wall.py}`,
`scripts/six_camera_live/soak_13h.py`, the six-camera validation docs, and retained
core tests. Some tracked modifications predated this cleanup and are preserved;
see `git status` and the initial snapshot rather than attributing the entire diff
to this phase.

## Verification

| Batch/check | Result |
|---|---:|
| A — MV3DT/maps removal, retained-core checks | 520 passed, 3 deselected |
| B — identity/ReID removal, retained-core checks | 291 passed, 3 deselected |
| C — daily UI simplification checks | 529 passed, 3 deselected |
| Qt preview/grid/latency tests after generic geometry/diagnostic key rename | 83 passed |
| Full project test collection | 647 collected |
| Final retained suite excluding 3 real transient-systemd tests and the known stale boundary test | 643 passed, 4 deselected, 2 warnings |
| Final suite excluding only the 3 transient-systemd tests | 643 passed, 1 failed, 3 deselected, 2 warnings |
| Native CPU freshness/generation/shutdown harness tests (included in retained suite) | 18 passed |
| Python AST parse under `services/`, `scripts/`, and `tests/` | 97 files, 0 errors |
| `bash -n` for retained scripts | 5 checked, 0 failures |
| Runtime environment `pip check` | no broken requirements |
| `git diff --check` | pass |

The sole failure is
`tests/test_gpu_module_boundaries.py::test_gpu_live_launcher_keeps_runtime_approval_checks`.
It expects the source strings `args.nvr_readonly_authorized` and
`args.network_egress_verified`; neither is a current launcher argument, and
both were absent from the original baseline. The current launcher still has
physical RTSP authorization, expected-engine SHA checking, network validation,
NVR-session preflight, display checks, GPU/resource checks and ownership cleanup.
The automatic review rejected changing that test because removing stale
assertions required equivalent coverage. No production safety guard was
weakened. This unresolved regression blocks an all-green cleanup verdict.

No cameras, RTSP sessions, GPU inference, Docker workload, systemd live unit,
18-minute validation, or 13-hour soak was started. STT, RustDesk, Ollama and AMC
were not stopped or modified. The work did not change PeopleNet, NvDCF, camera
settings, production binaries, or `monitor.sh`.

Offline checks show the canonical daily path and its guards remain wired. They
do not prove live detection, tracking, overlay alignment, or 24/7 behavior.
Mosaic IPC v4 still cannot prove exact per-tile source-frame identity; temporal
tracking and per-tile overlay correctness remain separate acceptance items.

## Revalidation and cleanup addendum — 2026-12-10

The retained daily monitor now selects the hash-pinned local person-filter
candidate described in `docs/six_camera_daily_operation.md`; the accepted
baseline viewer remains preserved separately. The previous monitor lifecycle
test still expected the older viewer path and hash, and the GPU boundary test
asserted CLI flags that do not exist in the current launcher. Those tests were
updated to assert the current candidate pin and actual physical-source, engine,
display, network, and NVR preflights. No runtime guard was removed.

`pytest.ini` now confines pytest discovery to `tests/` and
`deploy/six-camera-24x7/`, while excluding the preserved `repo/` snapshot and
`.runtime/` artifacts. Without that scope, pytest recursed into the nested
snapshot and attempted to collect unrelated upstream test trees. The complete
scoped suite passes 663 tests. Python syntax, shell syntax, project runtime
preflight, launcher `--check`, and package consistency also pass. The one
FastAPI/Starlette TestClient deprecation warning comes from the installed
dependency stack; it does not fail tests.

The optional deployment health service, trial sampler, 18-minute validator,
and 13-hour soak were also found to contain stale ML port 8001 checks. They now
resolve API/ML health endpoints through `services.shared.deployment`, whose
defaults are 8100/8101. The staged systemd units and installation/trial docs
use the same contract. Regression coverage verifies configured port overrides
and the unit values. Port 8000 remains owned by the separate AutoMagicCalib
service.

The unused `.amc_sitecustomize_target.py` shim and obsolete
`ARCHITECTURE_V2.md` / `YOLO26M_DEEPSTREAM91_PERSON.md` documents were removed
from the active project tree. They depended on a separate AMC project path or
an old external YOLO/TensorRT 8.6 checkout and were not referenced by the daily
application. This does not stop, move, or reconfigure the separate AMC service.
Runtime recordings, nested source snapshots, model artifacts, environment
backups, and private cleanup evidence were preserved.
## Exact current modified tracked paths

These 37 paths are currently modified relative to HEAD; several were already
modified before the legacy decommission. The list records worktree state and
does not attribute every line to this phase.

- `.env.example`
- `README.md`
- `config/cameras.yaml`
- `docs/CAM01_CAM02_CAM03_CAM04_CAM05_CAM06_DEEPSTREAM91_VALIDATION.md`
- `docs/MODULE_BOUNDARIES.md`
- `docs/NVDCF_TRACKER_STAGE.md`
- `docs/SIX_CAMERA_FREEZE_COMPATIBILITY_GATE.md`
- `docs/SIX_CAMERA_LIVE_VIEWER.md`
- `requirements/runtime-host.lock.txt`
- `scripts/native_shutdown_diagnostics.py`
- `scripts/runtime_foundation.py`
- `scripts/six_camera_live/soak_13h.py`
- `scripts/validate_production_wall.py`
- `services/api_service/app/main.py`
- `services/api_service/app/ml_client.py`
- `services/camera_v11/ui_preview_ipc_v1.py`
- `services/frontend/app/api_client.py`
- `services/frontend/app/camera_wall.py`
- `services/frontend/app/config.py`
- `services/frontend/app/main.py`
- `services/gpu/runtime/live_config.py`
- `services/gpu/runtime/live_health.py`
- `services/gpu/runtime/live_launcher.py`
- `services/ml_service/app/main.py`
- `services/ml_service/requirements.txt`
- `services/shared/camera_config.py`
- `services/shared/deployment.py`
- `services/shared/runtime_python.py`
- `tests/conftest.py`
- `tests/test_app_contract.py`
- `tests/test_gpu_module_boundaries.py`
- `tests/test_monitoring_services_v1.py`
- `tests/test_runtime_foundation.py`
- `tests/test_six_camera_live_config.py`
- `tests/test_six_live_health.py`
- `tests/test_soak_13h.py`
- `tests/test_tracker_object_ui_contract.py`
