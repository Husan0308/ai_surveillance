"""Read-only health snapshot for the existing local surveillance services."""
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from services.shared.deployment import local_health_urls


def fetch(url):
    try:
        with urlopen(url, timeout=3) as response:
            if response.status != 200:
                return None
            value = json.load(response)
            return value if isinstance(value, dict) else None
    except (OSError, ValueError):
        return None


def command(args):
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=3, check=False)
        return result.stdout.strip() if result.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def assess(api, ml, monitor_state, active_age, gpu_free):
    issues = []
    if not api or api.get("status") != "ok":
        issues.append("api_unavailable")
    elif api.get("ml_accessible") is not True:
        issues.append("api_ml_connection_unavailable")
    if not ml or ml.get("status") != "ok":
        issues.append("ml_unavailable")
    if gpu_free is None:
        issues.append("gpu_status_unknown")
    elif gpu_free < 3500:
        issues.append("gpu_free_below_startup_minimum")
    if monitor_state == "failed":
        issues.append("monitor_failed_or_restart_limit_reached")
    elif monitor_state == "active":
        if active_age is None:
            issues.append("monitor_start_time_unknown")
        elif active_age >= 120 and ml:
            if ml.get("monitoring_status") != "fresh":
                issues.append("telemetry_offline_or_stale")
            if ml.get("six_camera_readiness") != "ready":
                issues.append("six_camera_not_ready")
                for camera in ml.get("cameras", []):
                    if not isinstance(camera, dict):
                        continue
                    ages = (camera.get("age_since_last_decoded_frame_ms"),
                            camera.get("age_since_last_pgie_frame_ms"),
                            camera.get("age_since_last_tracker_output_ms"),
                            camera.get("age_since_last_preview_ms"))
                    if (camera.get("online") is not True or camera.get("current_state") != "ONLINE"
                            or any(isinstance(age, bool) or not isinstance(age, (int, float))
                                   or not math.isfinite(age) or age < 0 or age > 2000 for age in ages)):
                        issues.append("camera_offline_or_stale:" + str(camera.get("camera_id", "unknown")))
    elif monitor_state not in {"inactive", "activating", "deactivating"}:
        issues.append("monitor_state_unknown")
    return {"status": "attention" if issues else "ok", "monitor_state": monitor_state,
            "monitor_note": "inactive means stopped or not started; intent is not inferred",
            "monitor_active_age_seconds": active_age, "gpu_free_mib": gpu_free,
            "monitoring_status": ml.get("monitoring_status") if ml else None,
            "six_camera_readiness": ml.get("six_camera_readiness") if ml else None,
            "issues": issues}


def main():
    api_url, ml_url = local_health_urls()
    api = fetch(api_url)
    ml = fetch(ml_url)
    state = command(["systemctl", "--user", "show", "ai-surveillance-monitor.service",
                     "--property=ActiveState", "--value"])
    entered = command(["systemctl", "--user", "show", "ai-surveillance-monitor.service",
                       "--property=ActiveEnterTimestampMonotonic", "--value"])
    age = max(0.0, time.monotonic() - int(entered) / 1e6) if entered and entered.isdigit() and int(entered) else None
    gpu = command(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"])
    try:
        free = int(gpu.splitlines()[0].strip()) if gpu else None
    except (ValueError, IndexError):
        free = None
    result = assess(api, ml, state, age, free)
    print(json.dumps(result, sort_keys=True))
    return 1 if result["issues"] else 0


if __name__ == "__main__":
    sys.exit(main())
