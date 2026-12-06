"""Interpreter ownership only; no model, camera, or identity policy lives here."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess


def runtime_python(root: Path) -> Path:
    """Resolve the one project interpreter with a fail-closed override."""
    env_name = "FULL_STACK_PYTHON"
    value = os.environ.get(env_name)
    python = Path(value) if value else root / ".runtime/full-stack-venv/bin/python"
    if not python.is_absolute():
        raise ValueError(f"{env_name} must be an absolute interpreter path")
    # Do not resolve away the venv's bin/python symlink before execution.
    if any(part.lower() == "trash" for part in (*python.parts, *python.resolve().parts)):
        raise ValueError("runtime interpreters cannot reside in Trash")
    if not python.is_file() or not os.access(python, os.X_OK):
        raise ValueError(f"runtime Python missing: {python}; run bash scripts/setup_runtime.sh")
    return python


def preflight_python(root: Path) -> Path:
    python = runtime_python(root)
    subprocess.run([str(python), "-I", "-B", str(root / "scripts/runtime_foundation.py"),
                    "check", "--root", str(root)],
                   check=True, stdout=subprocess.DEVNULL)
    return python
