"""Manage one disposable, digest-pinned DeepStream container on Linux."""

from __future__ import annotations

import json
import os
import re
import selectors
import signal
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

from .health import FpsGuard
from .redaction import CredentialRedactor, child_environment_without_camera_secrets

IMAGE = (
    "nvcr.io/nvidia/deepstream@sha256:10eca409b3894e91c1bac915c9f1346307e56695e552487cbe8cf2f58a3f998f"
)
ENTRY = (
    "umask 077; tar -xf - -C /run/live; "
    "exec stdbuf -oL -eL deepstream-app -c /run/live/app.txt --tiledtext"
)
# Test the same source and caps first without opening a window. Both commands
# share the temporary plugin registry. Neither has camera or model inputs.
DISPLAY_TEST = """
caps='video/x-raw(memory:NVMM),width=1280,height=720,framerate=30/1'
echo '[1/2] Testing GPU frames without a window'
gst-launch-1.0 -e nvvideotestsrc num-buffers=2 ! "$caps" ! queue ! fakesink sync=false || exit 40
echo "[2/2] GPU frame test passed. Opening EGL color bars on DISPLAY=$DISPLAY"
exec gst-launch-1.0 -e nvvideotestsrc num-buffers=150 ! "$caps" ! queue ! nveglglessink sync=true
"""


def preflight(endpoint: str | None) -> None:
    def query(*args):
        return subprocess.run(
            args,
            check=True,
            capture_output=True,
            text=True,
            timeout=8,
            env=child_environment_without_camera_secrets(),
        ).stdout

    memory = query("nvidia-smi", "-i", "0", "--query-gpu=memory.free", "--format=csv,noheader,nounits")
    if int(memory.strip()) < 3500:
        raise RuntimeError("GPU 0 needs at least 3500 MiB free")
    if endpoint:
        info = json.loads(query("docker", "network", "inspect", "bridge"))[0]
        if info["Driver"] != "bridge" or info["Internal"] or info["EnableIPv6"]:
            raise RuntimeError("expected local IPv4 Docker bridge")
        host, port = endpoint.split(":")
        peers = {endpoint, f"[::ffff:{host}]:{port}"}
        for row in query("ss", "-H", "-tn", "state", "established").splitlines():
            if peers.intersection(row.split()):
                raise RuntimeError("NVR session already active")


def bind(source: Path, dest: str, *, writable: bool = False) -> list[str]:
    if "," in str(source):
        raise ValueError("commas not supported in Docker mount paths")
    spec = f"type=bind,src={source},dst={dest}"
    return ["--mount", spec if writable else spec + ",readonly"]


def display_args() -> list[str]:
    display = os.getenv("DISPLAY", ":0")
    match = re.fullmatch(r":(\d+)(?:\.\d+)?", display)
    if not match or not Path(f"/tmp/.X11-unix/X{match[1]}").is_socket():
        raise RuntimeError("a local X11 display is required")
    gdm = Path(f"/run/user/{os.getuid()}/gdm/Xauthority")
    auth = Path(os.getenv("XAUTHORITY") or (gdm if gdm.is_file() else Path.home() / ".Xauthority"))
    if not auth.is_file() or not os.access(auth, os.R_OK):
        raise RuntimeError("set XAUTHORITY to a readable local X11 cookie file")
    return [
        *bind(Path("/tmp/.X11-unix"), "/tmp/.X11-unix"),
        *bind(auth.resolve(), "/run/xauth"),
        "-e",
        f"DISPLAY={display}",
        "-e",
        "XAUTHORITY=/run/xauth",
    ]


def command(
    assets: dict[str, Path],
    work: Path,
    clip: Path | None,
    *,
    display_test: bool = False,
    host_ipc: bool = False,
) -> list[str]:
    if display_test and (assets or clip):
        raise ValueError("display test takes no model or video input")
    if clip and host_ipc:
        raise ValueError("offline smoke test requires private IPC")
    mode = "display" if display_test else "test" if clip else "live"
    args = [
        "docker",
        "run",
        "-i",
        "--rm",
        "--pull=never",
        "--stop-signal=SIGINT",
        "--cidfile",
        str(work / "cid"),
        "--network",
        "bridge" if mode == "live" else "none",
        "--ipc=host" if host_ipc else "--ipc=private",
        "--log-driver=none",
        "--name",
        f"ds-person-{mode}-{os.getuid()}",
        "--gpus",
        "device=0",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--read-only",
        "--pids-limit=512",
        "--tmpfs",
        "/tmp:rw,nosuid,nodev,mode=1777",
        "--tmpfs",
        "/run/live:rw,nosuid,nodev,noexec,mode=1777",
        "-e",
        "HOME=/tmp",
        "-e",
        "XDG_CACHE_HOME=/tmp",
        "-e",
        "GST_REGISTRY=/tmp/gst.bin",
        "-e",
        "NVIDIA_DRIVER_CAPABILITIES=compute,utility,video,graphics,display",
    ]
    for dest, source in assets.items():
        args.extend(bind(source, dest))
    if clip:
        args.extend(bind(clip, "/input.mp4"))
        args.extend(bind(work / "tracks", "/tracks", writable=True))
    else:
        args.extend(display_args())
        if not host_ipc:
            # Use NVIDIA EGL even on PRIME desktops. A Mesa software fallback
            # may try to attach a SysV segment that the host X server cannot see.
            vendor = Path(__file__).resolve().parents[1] / "config/nvidia-egl.json"
            args.extend(bind(vendor, "/run/nvidia-egl.json"))
            args.extend(
                [
                    "-e",
                    "__EGL_VENDOR_LIBRARY_FILENAMES=/run/nvidia-egl.json",
                    "-e",
                    "__NV_PRIME_RENDER_OFFLOAD=1",
                    "-e",
                    "__GLX_VENDOR_LIBRARY_NAME=nvidia",
                ]
            )
    if display_test:
        return [
            *args,
            "-e",
            "GST_DEBUG=2,GST_PLUGIN_LOADING:0",
            "-e",
            "GST_DEBUG_NO_COLOR=1",
            "--entrypoint",
            "/bin/sh",
            IMAGE,
            "-ec",
            DISPLAY_TEST,
        ]
    return [*args, "--entrypoint", "/bin/sh", IMAGE, "-ec", ENTRY]


def _docker(*args: str, timeout: float = 5) -> subprocess.CompletedProcess:
    # Ctrl+C belongs to the foreground launcher. It must not interrupt teardown.
    return subprocess.run(
        ["docker", *args],
        check=False,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        start_new_session=True,
        timeout=timeout,
        env=child_environment_without_camera_secrets(),
    )


def _state(cid: str) -> str | None:
    if not re.fullmatch("[0-9a-f]{64}", cid):
        raise RuntimeError("Refusing an unverified container ID")
    result = _docker(
        "ps", "-a", "--no-trunc", "--filter", f"id={cid}", "--format", "{{.ID}} {{.State}}"
    )
    result.check_returncode()
    if not result.stdout.strip():
        return None
    fields = result.stdout.split()
    if len(fields) != 2 or fields[0] != cid:
        raise RuntimeError("Could not verify Docker container state")
    return fields[1]


def _stop_owned(cid: str) -> None:
    """Only act on a confirmed immutable ID and verify removal even after client errors."""
    state = _state(cid)
    for attempt in range(2):
        if state not in ("running", "restarting", "paused"):
            break
        try:
            result = _docker("stop", "-t", "15", cid, timeout=21)
        except subprocess.TimeoutExpired:
            state = _state(cid)
            break
        state = _state(cid)
        if result.returncode not in (130, -signal.SIGINT) or attempt:
            break
    # Docker --rm can still be finishing after stop returns. Give it a head
    # start, then retry normal removal only for a confirmed, inactive ID.
    deadline = time.monotonic() + 5
    next_remove = time.monotonic() + 0.75
    retries = 2
    detail = ""
    while state in ("created", "exited", "dead", "removing") and time.monotonic() < deadline:
        if state != "removing" and retries and time.monotonic() >= next_remove:
            retries -= 1
            try:
                result = _docker("rm", cid)
                if result.returncode:
                    error = result.stderr.lower()
                    if "busy" in error:
                        detail = " Docker reported a busy resource."
                    elif "permission denied" in error:
                        detail = " Docker reported permission denied."
            except subprocess.TimeoutExpired:
                detail = " Docker rm timed out."
            next_remove = time.monotonic() + 1.5
        else:
            time.sleep(0.25)
        state = _state(cid)
    if state in ("created", "exited", "dead"):
        raise RuntimeError(
            f"Container {cid[:12]} still {state}.{detail} For diagnostics run docker container rm {cid}"
        )
    if state is not None:
        raise RuntimeError(f"Container {cid[:12]} still {state}. Run bash scripts/stop.sh again.")


def recover_live(root: Path) -> None:
    """Called by an explicit stop with the live lock held, including after a launcher crash."""
    name = f"ds-person-live-{os.getuid()}"
    result = _docker(
        "ps", "-a", "--no-trunc", "--filter", f"name={name}", "--format", "{{.ID}} {{.Names}}"
    )
    result.check_returncode()
    for row in result.stdout.splitlines():
        cid, actual = row.split(maxsplit=1)
        if actual != name:
            continue
        if not re.fullmatch("[0-9a-f]{64}", cid):
            raise RuntimeError("Invalid Docker container ID")
        info = _docker("container", "inspect", cid)
        if info.returncode and _state(cid) is None:
            return
        info.check_returncode()
        (item,) = json.loads(info.stdout)
        cfg = item["Config"]
        owned_model = any(
            mount["Destination"] == "/models/peoplenet.onnx"
            and mount["Type"] == "bind"
            and Path(mount["Source"]).resolve().is_relative_to(root.resolve())
            for mount in item["Mounts"]
        )
        if not (
            item["Id"] == cid
            and item["Name"] == "/" + name
            and owned_model
            and item["HostConfig"]["AutoRemove"] is True
            and cfg["Image"] == IMAGE
            and cfg["User"].split(":")[0] == str(os.getuid())
            and cfg["Entrypoint"] == ["/bin/sh"]
            and cfg["Cmd"] == ["-ec", ENTRY]
        ):
            raise RuntimeError(f"Container {name} does not match this checkout. Left untouched.")
        _stop_owned(cid)
        return


def shutdown(proc: subprocess.Popen, cidfile: Path) -> None:
    """The attached Docker client can exit before its container."""
    try:
        deadline = time.monotonic() + 5
        while True:
            cid = cidfile.read_text().strip() if cidfile.exists() else ""
            if re.fullmatch("[0-9a-f]{64}", cid):
                _stop_owned(cid)
                proc.communicate(timeout=5)
                return
            if proc.poll() is not None and not cid:
                return
            if time.monotonic() >= deadline:
                raise RuntimeError("Cannot verify container ID. Run bash scripts/stop.sh")
            time.sleep(0.1)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=3)


def execute(
    assets: dict[str, Path],
    work: Path,
    clip: Path | None,
    data: bytes,
    redact: CredentialRedactor,
    stopping: Callable[[], bool],
    *,
    display_test: bool = False,
    host_ipc: bool = False,
) -> None:
    args = command(assets, work, clip, display_test=display_test, host_ipc=host_ipc)
    live = clip is None and not display_test
    if host_ipc:
        print("X11 compatibility mode shares the host IPC namespace for this run.", flush=True)
    # The archive is small and private. No pipes to block on before the reader starts.
    with os.fdopen(os.memfd_create("ds-config"), "w+b") as config:
        config.write(data)
        config.seek(0)
        proc = subprocess.Popen(
            args,
            stdin=config,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=child_environment_without_camera_secrets(),
        )
    try:
        start = time.monotonic()
        guard = FpsGuard(start, timeout=120 if "/models/peoplenet.engine" in assets else 300)
        pending = b""
        with selectors.DefaultSelector() as poll:
            poll.register(proc.stdout, selectors.EVENT_READ)
            while not stopping():
                now = time.monotonic()
                if live:
                    guard.check(now)
                elif display_test and now - start > 30:
                    raise RuntimeError("EGL display test timed out")
                elif now - start > 300:
                    raise RuntimeError("GPU smoke test timed out")
                if not poll.select(0.25):
                    continue
                chunk = os.read(proc.stdout.fileno(), 65536)
                *lines, pending = (pending + chunk).split(b"\n")
                if len(pending) > 1_048_576:
                    raise RuntimeError("oversized DeepStream log line")
                if not chunk and pending:
                    lines.append(pending)
                for raw in lines:
                    line = raw.decode(errors="replace")
                    print(redact.sanitize(line), flush=True)
                    if clip is None and "Failed to attach to x11 shm" in line:
                        raise RuntimeError(
                            "X11 shared memory failed. Check the display before restarting."
                        )
                    if live:
                        guard.feed(line, time.monotonic())
                if not chunk:
                    status = proc.wait(timeout=5)
                    if display_test:
                        if status == 40:
                            raise RuntimeError("GPU frame test failed before opening the EGL window")
                        if status:
                            raise RuntimeError(f"EGL display test exited with code {status}")
                        return
                    if status == 125 and live:
                        raise RuntimeError(
                            "Docker could not start the viewer (125). For a name conflict, "
                            "run bash scripts/stop.sh before restarting."
                        )
                    if status or (live and not guard.ready):
                        raise RuntimeError(
                            f"DeepStream exited (code {status}) before successful operation"
                        )
                    return
        if display_test:
            raise RuntimeError("EGL display test interrupted")
        if clip is not None:
            raise RuntimeError("GPU smoke test interrupted")
    finally:
        try:
            shutdown(proc, work / "cid")
        finally:
            proc.stdout.close()
