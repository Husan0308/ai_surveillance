#!/usr/bin/env bash
# Rebuild the staged six-camera viewer from preserved source without opening cameras.
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
source_dir="$root/.runtime/six-camera-person-filter-v1"
output_dir="$root/.runtime/six-camera-person-filter-v2"
app_dir="$output_dir/sources/apps/sample_apps/deepstream-app"
manifest="$root/config/runtime-manifest.json"
image="nvcr.io/nvidia/deepstream:9.1-triton-multiarch"

if [[ ! -f "$manifest" ]]; then
  echo "BUILD BLOCKED: missing staged runtime manifest: $manifest" >&2
  exit 2
fi
expected_current="$(python3 - "$manifest" <<'PY'
import json, sys
print(json.load(open(sys.argv[1], encoding="utf-8")).get("viewer_sha256", ""))
PY
)"

if [[ -x "$app_dir/deepstream-app" ]]; then
  actual="$(sha256sum "$app_dir/deepstream-app" | awk '{print $1}')"
  if [[ "$actual" == "$expected_current" ]]; then
    echo "STAGED VIEWER ALREADY VALID: sha256=$actual"
    exit 0
  fi
  echo "BUILD BLOCKED: staged output exists with a different hash; preserving it at $output_dir" >&2
  echo "Move it aside manually after reviewing its provenance, then rerun this helper." >&2
  exit 2
fi

if [[ ! -d "$source_dir/sources/apps/sample_apps/deepstream-app" ]]; then
  echo "BUILD BLOCKED: preserved source tree is missing: $source_dir" >&2
  exit 2
fi
if ! command -v docker >/dev/null 2>&1 || ! docker image inspect "$image" >/dev/null 2>&1; then
  echo "BUILD BLOCKED: DeepStream 9.1 build image is not available locally: $image" >&2
  echo "Use the documented DeepStream 9.1 build environment; this helper will not pull or upgrade NVIDIA components." >&2
  exit 2
fi

mkdir -p -- "$root/.runtime"
cp -a -- "$source_dir" "$output_dir"
app_dir="$output_dir/sources/apps/sample_apps/deepstream-app"
if [[ ! -f "$app_dir/six_live_monitor.c" ]] ||
   rg -n 'alarm\s*\(\s*800\s*\)|hard_exit' "$app_dir/six_live_monitor.c"; then
  echo "BUILD BLOCKED: source still contains the retired daily timeout." >&2
  exit 2
fi

docker run --rm --network none \
  --volume "$output_dir:/build:rw" \
  --workdir /build/sources/apps/sample_apps/deepstream-app \
  "$image" bash -lc '
    set -euo pipefail
    make clean
    make -j2 CUDA_VER=13.2 PKGS="gstreamer-1.0 gstreamer-video-1.0 gstreamer-app-1.0 gstreamer-rtsp-1.0 json-glib-1.0 x11"
    if nm six_live_monitor.o | grep -Eq " U (alarm|_exit)$|hard_exit"; then
      echo "clean build still references the retired timeout" >&2
      exit 3
    fi
  '

if [[ ! -x "$app_dir/deepstream-app" ]]; then
  echo "BUILD FAILED: expected executable was not produced." >&2
  exit 3
fi
binary_sha="$(sha256sum "$app_dir/deepstream-app" | awk '{print $1}')"
source_sha="$(sha256sum "$app_dir/six_live_monitor.c" | awk '{print $1}')"

python3 - "$manifest" "$binary_sha" <<'PY'
import json, os, sys, tempfile
from pathlib import Path
path=Path(sys.argv[1])
data=json.loads(path.read_text(encoding="utf-8"))
expected=".runtime/six-camera-person-filter-v2/sources/apps/sample_apps/deepstream-app/deepstream-app"
data["release"]="six-camera-person-filter-v2-clean-build"
data["validation_status"]="staged_unvalidated"
data["viewer"]=expected
data["viewer_sha256"]=sys.argv[2]
fd,tmp=tempfile.mkstemp(prefix=".runtime-manifest-",dir=path.parent)
with os.fdopen(fd,"w",encoding="utf-8") as stream:
    json.dump(data,stream,indent=2)
    stream.write("\n")
    stream.flush()
    os.fsync(stream.fileno())
os.replace(tmp,path)
PY

python3 - "$output_dir/CANDIDATE.json" "$source_sha" "$binary_sha" <<'PY'
import json, sys
from pathlib import Path
path=Path(sys.argv[1])
data=json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
data.update({"source_sha256":sys.argv[2],"candidate_binary_sha256":sys.argv[3],
              "build_image":"nvcr.io/nvidia/deepstream:9.1-triton-multiarch",
              "build_toolchain":"DeepStream 9.1 / CUDA 13.2",
              "validation_status":"staged_unvalidated"})
path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
PY

echo "STAGED VIEWER BUILT: source_sha256=$source_sha binary_sha256=$binary_sha"
echo "No cameras were opened; production detector/tracker assets were not changed."
