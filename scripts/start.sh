#!/usr/bin/env bash
# Delegate to the single existing production launcher.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec bash "$root/scripts/six_camera_live/monitor.sh" start "$@"
