#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3,11) else "Python 3.11+ required")'
if (( $# > 1 )) || [[ $# == 1 && "$1" != "--fresh" ]]; then
    echo "Usage: bash scripts/setup.sh [--fresh]" >&2
    exit 2
fi
if [[ "${1:-}" == "--fresh" ]]; then
    python3 -I -B scripts/fresh.py --setup
    hash -r
fi
mkdir -p models
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
docker pull "$(.venv/bin/python -m src.main image)"
