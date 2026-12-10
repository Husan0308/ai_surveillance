# Project-local host Python runtime

The six-camera app, API/ML health adapters and Qt Camera Wall use the interpreter
inside this checkout:
`.runtime/full-stack-venv/bin/python`.

Ubuntu Python 3.12 creates the venv with `--system-site-packages` so GI and
GStreamer continue using Ubuntu's ABI-matched packages. Pinned application
dependencies are installed into the local venv from
`requirements/runtime-host.lock.txt`. The preflight rejects package symlinks
that escape this venv. It never borrows Python packages from a sibling project.

## NVIDIA boundary

GPU analytics runs in the selected DeepStream container. The host Python runtime
does not need PyTorch, TorchVision, CUDA Python packages, TensorRT bindings, or
NVIDIA drivers. Setup does not install or modify NVIDIA, CUDA, TensorRT, or GI
system packages. GStreamer plugin discovery during preflight does not open a
pipeline or a camera.

## Setup and camera-free validation

```bash
bash scripts/setup_runtime.sh
PYTHONNOUSERSITE=1 .runtime/full-stack-venv/bin/python -I scripts/runtime_foundation.py check --root "$PWD"
PYTHONNOUSERSITE=1 .runtime/full-stack-venv/bin/python -m pytest tests -q
```

Setup creates or repairs only the venv in this checkout. It is explicit; the
daily launcher never installs packages or creates an environment. When the
existing venv passes preflight, setup performs no installation. Missing pinned
packages fail setup instead of falling back to another checkout's Python.

The old external GPU-package bridge is retired. If its recorded manifest exists,
setup removes only links that still exactly match that manifest and renames the
manifest to `platform-libs.retired.json` for local provenance. The external
source environment is left untouched.

`.env` is a private, ignored regular file in this project directory. Never commit
it; `.env.example` contains only variable names and placeholders. `FULL_STACK_PYTHON`
can select an explicit alternate interpreter, but the daily deployment uses the
project-local venv and runs the same preflight.
