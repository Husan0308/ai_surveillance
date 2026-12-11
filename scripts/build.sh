#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ $# != 2 ]]; then echo "Usage: bash scripts/build.sh SOURCE_APP NEW_BUILD_DIR" >&2; exit 2; fi
source_app="$(realpath -- "$1")"
output="$(realpath -m -- "$2")"
if [[ ! -f "$source_app/six_live_monitor.c" ]]; then
  echo "BLOCKED: restore the authorized custom native source tree first" >&2
  exit 2
fi
if [[ -e "$output" || -L "$output" ]]; then
  echo "BLOCKED: build directory already exists; choose a new directory" >&2
  exit 2
fi
for tool in python3 make patch nm sha256sum; do
  command -v "$tool" >/dev/null || { echo "BLOCKED: missing build tool: $tool" >&2; exit 2; }
done
sdk_utils=/opt/nvidia/deepstream/deepstream/sources/libs/nvds_msgapi_common_src/nvds_utils.cpp
if [[ ! -f "$sdk_utils" ]]; then
  echo "BLOCKED: matching DeepStream 9.1 SDK source is missing (nvds_utils.cpp)" >&2
  exit 2
fi
python3 "$root/native/deepstream/prepare_mosaic_viewer_build.py" --source-app-dir "$source_app" --out "$output"
app="$output/sources/apps/sample_apps/deepstream-app"
if [[ -f "$app/nvds_utils.cpp" ]] && ! cmp -s "$sdk_utils" "$app/nvds_utils.cpp"; then
  echo "BLOCKED: restored SDK helper does not match the installed SDK" >&2
  exit 2
fi
cp -- "$sdk_utils" "$app/nvds_utils.cpp"
# The production pin includes the reviewed site-specific person filter.
# Apply only to the isolated source copy; never silently build without it.
filter="$root/native/deepstream/patches/person_false_positive_filter.patch"
if patch --batch --forward --dry-run -p1 -d "$app" < "$filter"; then
  patch --batch --forward -p1 -d "$app" < "$filter"
elif patch --batch --reverse --dry-run -p1 -d "$app" < "$filter"; then
  echo "Person-only site patch already applied"
else
  echo "BLOCKED: restored source is incompatible with the reviewed person filter" >&2
  exit 2
fi
make -C "$app" clean CUDA_VER=13.2
make -C "$app" CUDA_VER=13.2
# Reject the retired 800-second hard-exit candidate; never auto-promote.
symbols="$(nm "$app/six_live_monitor.o")"
if grep -Eq '(^|[[:space:]])(alarm|_exit|hard_exit)(@[^[:space:]]*)?$' <<< "$symbols"; then
  echo "BLOCKED: native monitor contains a retired alarm/hard-exit symbol" >&2
  exit 2
fi
sha256sum "$app/deepstream-app"
echo "Candidate built; not promoted. Validate on the matching GPU/runtime before reviewing the manifest."
