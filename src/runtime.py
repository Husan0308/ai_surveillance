"""Manage one disposable, digest-pinned DeepStream container on Linux."""

from __future__ import annotations

import json
import os
import re
import selectors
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


def command(assets: dict[str, Path], work: Path, clip: Path | None) -> list[str]:
    network = "none" if clip else "bridge"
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
        network,
        "--log-driver=none",
        "--name",
        f"ds-person-{'test' if clip else 'live'}-{os.getuid()}",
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
    return [*args, "--entrypoint", "/bin/sh", IMAGE, "-ec", ENTRY]


def shutdown(proc: subprocess.Popen, cidfile: Path) -> None:
    """Use only the immutable ID written by this launch, even if the name was reused."""
    if proc.poll() is not None:
        return
    try:
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                return
            if cidfile.exists():
                cid = cidfile.read_text().strip()
                if re.fullmatch("[0-9a-f]{64}", cid):
                    subprocess.run(
                        ["docker", "stop", "--time", "15", cid],
                        timeout=20,
                        check=True,
                        capture_output=True,
                        env=child_environment_without_camera_secrets(),
                    )
                    proc.communicate(timeout=5)
                    return
            time.sleep(0.1)
        raise RuntimeError("could not verify container ID; inspect docker ps")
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
) -> None:
    args = command(assets, work, clip)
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
                if clip is None:
                    guard.check(now)
                elif now - start > 300:
                    raise RuntimeError("GPU smoke test timed out")
                if not poll.select(0.25):
                    continue
                chunk = os.read(proc.stdout.fileno(), 65536)
                if not chunk:
                    status = proc.wait(timeout=5)
                    if pending:
                        print(redact.sanitize(pending.decode(errors="replace")), flush=True)
                    if status or (clip is None and not guard.ready):
                        raise RuntimeError(
                            f"DeepStream exited (code {status}) before successful operation"
                        )
                    return
                *lines, pending = (pending + chunk).split(b"\n")
                if len(pending) > 1_048_576:
                    raise RuntimeError("oversized DeepStream log line")
                for raw in lines:
                    line = raw.decode(errors="replace")
                    print(redact.sanitize(line), flush=True)
                    if clip is None:
                        guard.feed(line, time.monotonic())
        if clip is not None:
            raise RuntimeError("GPU smoke test interrupted")
    finally:
        try:
            shutdown(proc, work / "cid")
        finally:
            proc.stdout.close()
