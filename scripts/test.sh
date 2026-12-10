#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$root"
python="${FULL_STACK_PYTHON:-$root/.runtime/full-stack-venv/bin/python}"
if [[ ! -x "$python" ]]; then echo "BLOCKED: run bash scripts/setup.sh first" >&2; exit 2; fi
"$python" -m compileall -q src native scripts tests
while IFS= read -r -d "" script; do bash -n "$script"; done < <(find scripts -type f -name "*.sh" -print0)
QT_QPA_PLATFORM=offscreen PYTHONNOUSERSITE=1 "$python" -m pytest -q "$@"
