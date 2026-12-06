"""Pure container command and private configuration packaging helpers."""
from __future__ import annotations

import base64
import hashlib
import io
import os
from pathlib import Path
import shlex
import tarfile

from services.gpu.runtime.live_config import CAMERAS, CHANNELS, Camera, camera_uri
from services.camera_v11.mosaic_preview_ipc_v1 import (
    CONTAINER_MOSAIC_PREVIEW_DIR, CONTAINER_MOSAIC_PREVIEW_PATH,
    CONTAINER_MOSAIC_FULLSCREEN_PREVIEW_PATH,
    CONTAINER_MOSAIC_FULLSCREEN_REQUEST_PATH, DEFAULT_PUBLISH_RATE_FPS,
)


def secret_tar(app: str, infer: str, auth: str | None = None) -> bytes:
    """Carry sensitive application config over stdin into container tmpfs."""
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w") as tar:
        members = [("app.txt", app), ("infer.txt", infer)]
        if auth is not None:
            members.append(("auth.ini", auth))
        for name, value in members:
            data = value.encode("utf-8")
            item = tarfile.TarInfo(name)
            item.size = len(data)
            item.mode = 0o600
            item.uid = item.gid = 0
            tar.addfile(item, io.BytesIO(data))
    return out.getvalue()


def native_auth_config(cameras: list[Camera]) -> str:
    """Make the existing native monitor's tmpfs-only credential map."""
    if tuple(camera.camera_id for camera in cameras) != CAMERAS:
        raise ValueError("native auth mapping must match CAM-01..CAM-06 source order")
    lines: list[str] = []
    for index, (camera, channel) in enumerate(zip(cameras, CHANNELS, strict=True)):
        uri, _, _ = camera_uri(camera, channel)
        lines.extend((
            f"[source{index}]",
            f"username64={base64.b64encode(camera.username.encode('utf-8')).decode('ascii')}",
            f"password64={base64.b64encode(camera.password.encode('utf-8')).decode('ascii')}",
            f"uri_sha256={hashlib.sha256(uri.encode('utf-8')).hexdigest()}",
            "",
        ))
    return "\n".join(lines)


def _docker_args(image: str, models_root: Path, network: str,
                 display: str | None, xauth: Path | None, name: str,
                 mosaic_viewer_binary: Path | None = None,
                 mosaic_slot_path: Path | None = None,
                 runtime_limit_seconds: float | None = None,
                 telemetry_enabled: bool = False,
                 shutdown_gdb_dir: Path | None = None,
                 suppress_shutdown_pause: bool = False,
                 mosaic_pixel_provenance: bool = False,
                 latency_measurement: bool = False) -> list[str]:
    mosaic = mosaic_viewer_binary is not None or mosaic_slot_path is not None
    if mosaic and (mosaic_viewer_binary is None or mosaic_slot_path is None):
        raise ValueError("mosaic mode requires both the instrumented binary and private IPC slot")
    if suppress_shutdown_pause and not mosaic:
        raise ValueError("shutdown PAUSE suppression is available only for the isolated mosaic viewer")
    if mosaic_pixel_provenance and not mosaic:
        raise ValueError("mosaic pixel provenance requires the isolated mosaic viewer")
    if latency_measurement and not mosaic:
        raise ValueError("latency measurement requires the isolated mosaic viewer")
    if latency_measurement and not telemetry_enabled:
        raise ValueError("latency measurement requires the existing monitoring telemetry path")
    args = [
        # Keep this uniquely named test container until its state is captured;
        # main() explicitly removes only this owned container after diagnostics.
        "docker", "run", "-i", "--pull=never",
        "--name", name, "--log-driver=none", "--network", network,
        "--gpus", "device=0",
        "--user", f"{os.getuid()}:{os.getgid()}",
        "--cap-drop=ALL", "--security-opt=no-new-privileges",
        "--read-only", "--pids-limit=512",
        "--tmpfs", "/tmp:rw,nosuid,nodev,mode=1777",
        "--tmpfs", "/run/live:rw,nosuid,nodev,noexec,mode=1777",
        "--mount", f"type=bind,src={models_root},dst=/models,readonly",
    ]
    if mosaic:
        assert mosaic_viewer_binary is not None and mosaic_slot_path is not None
        args.extend([
            "--mount", f"type=bind,src={mosaic_viewer_binary},dst=/opt/live/deepstream-app-mosaic,readonly",
            "--mount", f"type=bind,src={mosaic_slot_path.parent},dst={CONTAINER_MOSAIC_PREVIEW_DIR}",
            "-e", "HOME=/tmp", "-e", "XDG_CACHE_HOME=/tmp",
            "-e", "GST_REGISTRY=/tmp/live-gst-registry.bin",
            "-e", "NVIDIA_DRIVER_CAPABILITIES=compute,utility,video,graphics,display",
            "-e", "V11_UI_MOSAIC_PREVIEW_ENABLE=1",
            "-e", "V11_UI_MOSAIC_PREVIEW_ENABLED=1",
            "-e", f"V11_UI_MOSAIC_PREVIEW_PATH={CONTAINER_MOSAIC_PREVIEW_PATH}",
            "-e", f"V11_UI_MOSAIC_PREVIEW_RATE_FPS={DEFAULT_PUBLISH_RATE_FPS}",
            "-e", "V11_UI_FULLSCREEN_PREVIEW_ENABLE=1",
            "-e", f"V11_UI_FULLSCREEN_PREVIEW_PATH={CONTAINER_MOSAIC_FULLSCREEN_PREVIEW_PATH}",
            "-e", f"V11_UI_FULLSCREEN_REQUEST_PATH={CONTAINER_MOSAIC_FULLSCREEN_REQUEST_PATH}",
            "-e", "SIX_LIVE_AUTH_FILE=/run/live/auth.ini",
        ])
        if telemetry_enabled:
            args.extend(["-e", "SIX_ML_TELEMETRY_ENABLED=1"])
        if mosaic_pixel_provenance:
            args.extend(["-e", "SIX_LIVE_PIXEL_PROVENANCE=1"])
        if latency_measurement:
            args.extend([
                "-e", "SIX_LIVE_LATENCY_SAMPLER=1",
                "-e", "NVDS_ENABLE_LATENCY_MEASUREMENT=1",
                "-e", "NVDS_LATENCY_MEASUREMENT_SILENT=1",
            ])
        if suppress_shutdown_pause:
            args.extend(["-e", "SIX_LIVE_SUPPRESS_SHUTDOWN_PAUSE=1"])
        command = "umask 077; tar -xf - -C /run/live; exec /opt/live/deepstream-app-mosaic -c /run/live/app.txt --tiledtext"
    else:
        if display is None or xauth is None:
            raise ValueError("the normal EGL viewer requires the checked X11 display and Xauthority")
        args.extend([
            "--mount", "type=bind,src=/tmp/.X11-unix,dst=/tmp/.X11-unix,readonly",
            "--mount", f"type=bind,src={xauth},dst=/run/xauth,readonly",
            "-e", f"DISPLAY={display}", "-e", "XAUTHORITY=/run/xauth",
            "-e", "HOME=/tmp", "-e", "XDG_CACHE_HOME=/tmp",
            "-e", "GST_REGISTRY=/tmp/live-gst-registry.bin",
            "-e", "NVIDIA_DRIVER_CAPABILITIES=compute,utility,video,graphics,display",
        ])
        command = "umask 077; tar -xf - -C /run/live; exec deepstream-app -c /run/live/app.txt --tiledtext"
    if shutdown_gdb_dir is not None:
        command = command.replace("exec /opt/live/deepstream-app-mosaic",
                                  "exec python3 /diag/target.py /opt/live/deepstream-app-mosaic")
    if runtime_limit_seconds is not None:
        if runtime_limit_seconds <= 0:
            raise RuntimeError("authorized startup budget exhausted; no camera started")
        # The host owns the one graceful SIGINT. GNU timeout is only the
        # independent hard-kill fallback. --foreground prevents GNU timeout's
        # process-group signal from killing the timeout monitor itself; this
        # preserves the child's abnormal status for Docker to report.
        command = ("exec timeout --foreground --verbose --signal=KILL "
                   f"{runtime_limit_seconds:.3f}s /bin/sh -ec {shlex.quote(command)}")
    args.extend(["--entrypoint", "/bin/sh", image, "-ec", command])
    if shutdown_gdb_dir is not None:
        from scripts.native_shutdown_diagnostics import six_live_debugger_command
        args = six_live_debugger_command(args, image, shutdown_gdb_dir)
    return args
