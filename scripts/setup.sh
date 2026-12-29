#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3,11) else "Python 3.11+ required")'
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
docker pull "$(.venv/bin/python -m src.main image)"
