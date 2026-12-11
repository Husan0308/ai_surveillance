# AI Surveillance

One DeepStream 9.1 pipeline for six authorized RTSP cameras: PeopleNet person detection, per-camera NvDCF tracking, and a Qt 3×2 Camera Wall with fullscreen and bounding boxes. No recording, face recognition, cross-camera identity, calibration, or legacy detector pipeline is supported.

## Layout

```text
config/
native/deepstream/
src/
  camera/
  detection/
  tracking/
  runtime/
  ipc/
  ui/
models/
scripts/
tests/
requirements.txt
.env.example
.gitignore
README.md
```

The optional HTTP health adapters remain in `src/runtime/api` and `src/runtime/ml` because the existing UI and telemetry contracts use them. They do not run detection and are not started by the daily launcher. Historical deployment units, experiment-specific validators and frozen-source tests are available in [the previous commit](https://github.com/Husan0308/ai_surveillance/tree/a8891a7e3b76e03b2f63e9055a32c2faece9685b), not in the active tree.

## Setup and run

Supported baseline: Ubuntu 24.04, Python 3.12, RTX 3060 12 GB, NVIDIA driver ≥595.58.03, Docker with NVIDIA Container Toolkit, DeepStream 9.1 pinned image, CUDA 13.2, TensorRT 10.16.1.11, X11. See `config/deepstream-platform.json`.

```bash
cp .env.example .env
# Configure your authorized camera credentials privately.
bash scripts/setup.sh
bash scripts/start.sh
# From another terminal as the same user:
bash scripts/stop.sh
```

Restore the SHA256-pinned native viewer and the model/labels/engine/inference config before starting. The manifest in `models/manifest.json` identifies the existing required assets. The start script accepts a restored `models/infer_config.txt` and model directory, or the original ignored .runtime locations. The repository does not contain the complete custom NVIDIA source tree or model weights. A fresh clone alone cannot yet run the physical camera pipeline. Keep private assets and secrets out of public Git. Do not bypass hashes or install an unvalidated viewer.

`scripts/build.sh SOURCE_APP NEW_BUILD_DIR` prepares a native build tree from the authorized custom source backup, then compiles it with the matching DeepStream/CUDA SDK. Run it in the matching SDK build environment; the custom source backup and DeepStream SDK source are mandatory. It stages the SDK helper, applies or confirms the reviewed person-filter patch in the isolated copy, performs a clean build, and rejects retired native monitor alarm/hard-exit symbols. This creates a candidate only; it does not replace or repin the production viewer.

```bash
bash scripts/test.sh
```

The test command runs Python syntax, shell syntax and the retained regression suite with the project interpreter and Qt offscreen. Historical evidence-dependent tests explicitly skip absent assets. Remaining opt-in validation tooling is not launched during daily monitoring. A passing offline test does not establish six-camera GPU performance or native acceptance. The architecture migration still requires a real runtime test on the supported host.

Use `bash scripts/start.sh` and `bash scripts/stop.sh` as the only daily entry points. Runtime safeguards and the original detector/tracker behavior are preserved.

Daily monitoring keeps the 5 FPS per-source health gate, but a low reading marks that camera DEGRADED/RECONNECTING instead of immediately stopping all six sources. Native RTSP reconnect gets up to `SIX_LIVE_RECOVERY_GRACE_SECONDS` (default 60 seconds; allowed range 45–60). A temporary single-camera outage leaves the other sources running and marks the affected tile offline/reconnecting until a fresh frame arrives. If any source remains unhealthy for the full grace after native retries, the launcher requests a controlled full-pipeline restart; the all-six outage uses the same bounded grace. The supervisor verifies that the previous child released its container, source locks and preview/telemetry IPC before retrying with a bounded 5/10/20/40/60-second backoff. Fatal/unsafe exits are not retried. `bash scripts/stop.sh` cancels the supervisor, pending backoff and its child cleanly.

## Release integrity

Daily startup reads model and native viewer pins from `models/manifest.json`. Both the shell entry point and Python launcher check the native viewer SHA256. The Python launcher also verifies the engine hash before live execution. Check local assets without opening a camera:

```bash
python3 -m src.runtime.release_manifest --check-assets
```

Camera URI overrides (`CAM_01_URI` through `CAM_06_URI`) and `CAMERA_CONFIG` are honored. Leave the optional URI overrides blank to use the selected YAML file. Existing `.env` values take precedence; clear obsolete overrides before migrating sites. Never overwrite a working private `.env` with the example. Relative configuration paths resolve from the project root. Credentials stay separate from RTSP URIs. The six-channel mapping, TCP-only transport, and single authorized NVR contract remain in force.

The exact custom native source and model assets must still be restored privately. A fresh clone is not sufficient for live execution. Full regression, native compilation and physical-camera acceptance are not established by this change.

## Validation scope

The release/configuration regression file `tests/test_release_manifest.py` passed 16 CPU-only tests on byte-identical copies of the reviewed files (Git blob hashes verified). Separate Bash syntax and isolated shell checks covered missing/tampered native viewers, missing native source, asset preflight, manifest argument forwarding and stop dispatch. These are not a full checkout test or production acceptance. Run `bash scripts/test.sh` on the supported host; the two historical native harnesses requiring external source/header files must be compiled separately once the matching source is restored. Do not count skipped or unavailable tests as passed.
