#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ $# != 2 ]]; then echo "Usage: bash scripts/build.sh SOURCE_APP NEW_BUILD_DIR" >&2; exit 2; fi
source_app="$(realpath -- "$1")"
output="$(realpath -m -- "$2")"
if [[ ! -f "$source_app/six_live_monitor.c" ]]; then echo "BLOCKED: restore the authorized custom native source tree first" >&2; exit 2; fi
python3 "$root/native/deepstream/prepare_mosaic_viewer_build.py" --source-app-dir "$source_app" --out "$output"
make -C "$output/sources/apps/sample_apps/deepstream-app" CUDA_VER=13.2
sha256sum "$output/sources/apps/sample_apps/deepstream-app/deepstream-app"
echo "Candidate built; not promoted. Validate and review its hash before use."
