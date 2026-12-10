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

`scripts/build.sh SOURCE_APP NEW_BUILD_DIR` prepares a native build tree from the authorized custom source backup, then compiles it with the matching DeepStream/CUDA SDK. This creates a candidate only; it does not replace or repin the production viewer.

```bash
bash scripts/test.sh
```

The test command runs Python syntax, shell syntax and the retained regression suite with the project interpreter and Qt offscreen. Historical evidence-dependent tests explicitly skip absent assets. Remaining opt-in validation tooling is not launched during daily monitoring. A passing offline test does not establish six-camera GPU performance or native acceptance. The architecture migration still requires a real runtime test on the supported host.

Use `bash scripts/start.sh` and `bash scripts/stop.sh` as the only daily entry points. Runtime safeguards and the original detector/tracker behavior are preserved.

Migration verification: the daily monitor shell script was checked with Bash syntax validation and a missing-viewer fail-closed test. Full regression, native compilation and physical-camera acceptance were not executed in this environment.
