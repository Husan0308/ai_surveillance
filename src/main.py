"""Single entry point for the six-camera pipeline and offline checks."""

from __future__ import annotations

import argparse
import fcntl
import os
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

from .camera import IDS, settings, sources
from .metadata import verify_tracks
from .pipeline import application, detector, payload
from .redaction import CredentialRedactor
from .runtime import IMAGE, execute, preflight, recover_live

ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def ownership(runtime: Path):
    """Share the per-camera lock convention with the previous production launcher."""
    directory = runtime / "camera-owner-locks"
    directory.mkdir(exist_ok=True, mode=0o700)
    with ExitStack() as stack:
        for path in [runtime / "person-live.lock", *(directory / f"{name}.lock" for name in IDS)]:
            fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
            stack.callback(os.close, fd)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError(f"already in use: {path.name}") from None
        stop = runtime / "person.stop"
        stop.unlink(missing_ok=True)
        try:
            yield stop
        finally:
            stop.unlink(missing_ok=True)


def request_stop(runtime: Path) -> None:
    lock = runtime / "person-live.lock"
    if runtime.is_symlink():
        raise ValueError(".runtime must be a local directory")
    runtime.mkdir(mode=0o700, exist_ok=True)
    fd = os.open(lock, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "r+b") as handle:
        deadline = time.monotonic() + 65
        while time.monotonic() < deadline:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                (runtime / "person.stop").touch(mode=0o600)
                time.sleep(0.2)
                continue
            recover_live(runtime.parent)
            (runtime / "person.stop").unlink(missing_ok=True)
            print("Live launcher stopped")
            return
        raise RuntimeError("stop timed out, check the live terminal and docker ps")


def main(argv=None, root=ROOT) -> int:
    parser = argparse.ArgumentParser()
    modes = parser.add_subparsers(dest="action", required=True)
    modes.add_parser("check", help="validate cameras and assets offline")
    modes.add_parser("image", help="print the pinned Docker image")
    live = modes.add_parser("live", help="open the six configured RTSP channels")
    display = modes.add_parser("display", help="show a synthetic EGL test pattern without cameras")
    for mode in (live, display):
        mode.add_argument(
            "--x11-host-ipc",
            action="store_true",
            help="allow automatic EGL selection and share host IPC for X11 compatibility",
        )
    modes.add_parser("stop", help="request graceful live shutdown")
    modes.add_parser("smoke", help="run a GPU test without cameras").add_argument("clip", type=Path)
    args = parser.parse_args(argv)
    redact = CredentialRedactor()
    runtime = root / ".runtime"
    try:
        if args.action == "image":
            print(IMAGE)
            return 0
        if args.action == "stop":
            request_stop(runtime)
            return 0
        display_test = args.action == "display"
        cameras = None
        clip = None
        if display_test:
            assets, data = {}, b""
            print("Look for a color bar window for about five seconds.", flush=True)
        else:
            env = settings(root)
            if args.action == "smoke":
                clip = args.clip.resolve(strict=True)
                if clip.suffix.lower() != ".mp4" or not clip.is_file() or not clip.stat().st_size:
                    raise ValueError("expected a nonempty local MP4")
            else:
                cameras = sources(root, env, redact)
            app = application(root, cameras)
            infer, assets = detector(root, env)
            if "/models/peoplenet.engine" not in assets:
                print("ONNX only: nvinfer will build a temporary FP16 engine on each run.")
            if args.action == "check":
                print("Configuration and model files OK. No GPU or RTSP access attempted.")
                return 0
            data = payload(app, infer)

        interrupted = False

        def interrupt(*_):
            nonlocal interrupted
            interrupted = True

        with ExitStack() as stack:
            for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
                previous = signal.signal(sig, interrupt)
                stack.callback(signal.signal, sig, previous)
            if runtime.is_symlink():
                raise ValueError(".runtime must be a local directory")
            runtime.mkdir(mode=0o700, exist_ok=True)
            stop = None
            if cameras:
                stop = stack.enter_context(ownership(runtime))
            if not display_test:
                preflight(cameras[0].endpoint if cameras else None)
            work = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=runtime)))
            if clip:
                (work / "tracks").mkdir(mode=0o700)

            def stopping():
                return interrupted or (stop is not None and stop.exists())

            if stopping():
                return 130
            execute(
                assets,
                work,
                clip,
                data,
                redact,
                stopping,
                display_test=display_test,
                host_ipc=getattr(args, "x11_host_ipc", False),
            )
            if display_test:
                print("Display test finished. Only start live viewing if the color bars were visible.")
            if clip:
                verify_tracks(work / "tracks")
                print("GPU smoke passed: six sources with repeated Person IDs and valid boxes.")
        return 0
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as exc:
        print("ERROR", redact.sanitize_exception(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
