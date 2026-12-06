"""Camera, display and network preflight; no camera sessions are opened here."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess

from services.gpu.runtime.live_config import Camera
from services.shared.credential_redaction import child_environment_without_camera_secrets


def checked_network(name: str, hostname: str, port: int) -> None:
    # Reuse Docker's normal bridge. The host firewall remains in force; this
    # launcher neither edits firewall rules nor publishes container ports.
    if name != "bridge":
        raise ValueError("the existing Docker bridge network is required")
    result = subprocess.run(
        ["docker", "network", "inspect", name], capture_output=True,
        text=True, timeout=8, check=True,
        env=child_environment_without_camera_secrets(),
    )
    info = json.loads(result.stdout)[0]
    if info.get("Name") != name or info.get("Driver") != "bridge":
        raise ValueError("expected Docker's existing bridge network")
    if info.get("EnableIPv6"):
        raise ValueError("IPv6 egress needs separate review; refusing this network")
    if info.get("Internal"):
        raise ValueError("internal network cannot reach the external NVR")
    if not hostname or not 1 <= port <= 65535:
        raise ValueError("invalid configured NVR destination")


def display_preflight() -> tuple[str, Path]:
    display = os.environ.get("DISPLAY", "")
    if not display.startswith(":") or any(x in display for x in ("\n", "\r")):
        raise ValueError("a local X11 DISPLAY is required (Wayland-only unverified)")
    number = display[1:].split(".", 1)[0]
    if not number.isdecimal():
        raise ValueError("invalid local X11 display number")
    if not Path(f"/tmp/.X11-unix/X{number}").exists():
        raise ValueError("the X11 socket is unavailable")
    auth = Path(os.environ.get("XAUTHORITY") or Path.home() / ".Xauthority")
    if not auth.is_file():
        raise ValueError("XAUTHORITY file not found; do not use xhost +")
    return display, auth.resolve()


def nvr_sessions_preflight(hostname: str, port: int) -> None:
    """Fail closed if another host process already owns an NVR TCP session."""
    r = subprocess.run(["ss", "-H", "-tn", "state", "established"],
                       capture_output=True, text=True, timeout=5,
                       env=child_environment_without_camera_secrets())
    if r.returncode:
        raise RuntimeError("cannot inspect existing TCP sessions")
    for line in r.stdout.splitlines():
        if f"{hostname}:{port}" in line or f"[{hostname}]:{port}" in line:
            raise RuntimeError("NVR RTSP session already active; do not duplicate camera ownership")


def configured_cameras(settings) -> list[Camera]:
    """Resolve credentials and the existing low-latency source profile."""
    if settings.rtsp_transport != "tcp":
        raise ValueError("the reviewed camera-only network requires RTSP-over-TCP")
    if not settings.source_drop_on_latency:
        raise ValueError("the live RTSP profile requires drop-on-latency")
    return [
        Camera(
            c.camera_id, c.uri, c.username, c.password,
            latency_ms=(getattr(c, "latency_ms", None)
                        if getattr(c, "latency_ms", None) is not None
                        else settings.source_latency_ms),
            low_latency_mode=bool(getattr(c, "decoder_low_latency_mode", False)),
            extra_surfaces=(getattr(c, "decoder_extra_surfaces", None)
                            if getattr(c, "decoder_extra_surfaces", None) is not None
                            else settings.source_extra_surfaces),
        )
        for c in settings.cameras
    ]
