"""Bounded restart supervisor for the six-camera daily DeepStream monitor.

The supervisor owns no camera or container. It starts one launcher at a time
and retries only the launcher's explicit recoverable-source exit code, after
verifying that the previous owner's container, locks and IPC resources are gone.
"""
from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import signal
import stat
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
LOCK_PATH = ROOT / ".runtime/six-live-supervisor.lock"
PREVIEW_OWNER_PATH = ROOT / ".runtime/six-live-preview.lock"
RECOVERY_EXIT_CODE = 75
BACKOFF_SECONDS = (5, 10, 20, 40, 60)
STOP_GRACE_SECONDS = 35.0


def _start_ticks(pid: int) -> str | None:
    try:
        proc = Path(f"/proc/{pid}")
        if pid <= 1 or proc.stat().st_uid != os.getuid():
            return None
        fields = (proc / "stat").read_text().rsplit(")", 1)[1].split()
        return fields[19] if fields[0] != "Z" else None
    except (OSError, IndexError):
        return None


def _write_owner(stream, **fields) -> None:
    stream.seek(0)
    stream.truncate()
    payload = {"mode": "recovery-supervisor", "pid": os.getpid(),
               "start_ticks": _start_ticks(os.getpid()),
               "updated_monotonic_ns": time.monotonic_ns(), **fields}
    stream.write(json.dumps(payload, sort_keys=True))
    stream.flush()
    os.fsync(stream.fileno())


def _read_json(path: Path) -> dict | None:
    try:
        info = path.lstat()
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()):
            return None
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _child_cleanup_verified() -> tuple[bool, dict]:
    """Require affirmative cleanup evidence and current resource absence."""
    owner = _read_json(PREVIEW_OWNER_PATH)
    if not owner or owner.get("mode") != "daily" or owner.get("cleanup_ok") is not True:
        return False, {"owner_record": "missing_or_not_clean"}
    checks = owner.get("cleanup_checks")
    predicates = checks.get("predicates") if isinstance(checks, dict) else None
    if not isinstance(predicates, dict) or not predicates or not all(
            value is True for value in predicates.values()):
        return False, {"owner_record": "cleanup_predicate_failed"}
    name = owner.get("container_name")
    if (not isinstance(name, str) or not name.startswith("ai-surveillance-six-live-")
            or any(ch not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for ch in name)):
        return False, {"owner_record": "invalid_container_name"}
    try:
        from src.runtime.live_launcher import (
            _camera_locks_free, _container_absent, _preview_ipc_clear,
            _telemetry_ipc_checks,
        )
        container_absent = _container_absent(name, deadline=time.monotonic() + 8)
        camera_locks_free = _camera_locks_free()
        preview_absent = (not owner.get("mosaic_preview_enabled", True)
                          or _preview_ipc_clear())
        telemetry_absent = all(_telemetry_ipc_checks(
            enabled=owner.get("telemetry_enabled", False)).values())
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        return False, {"verification_error": type(exc).__name__}
    result = {"container_absent": container_absent,
              "camera_locks_free": camera_locks_free,
              "preview_ipc_absent": preview_absent,
              "telemetry_ipc_absent": telemetry_absent}
    return all(value is True for value in result.values()), result


def _acquire_lock():
    ROOT.joinpath(".runtime").mkdir(mode=0o700, parents=True, exist_ok=True)
    runtime = ROOT / ".runtime"
    info = runtime.lstat()
    if runtime.is_symlink() or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise PermissionError("private runtime directory is not safe for supervisor ownership")
    fd = os.open(LOCK_PATH, os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0), 0o600)
    stream = os.fdopen(fd, "r+", encoding="utf-8")
    os.fchmod(stream.fileno(), 0o600)
    info = os.fstat(stream.fileno())
    if info.st_uid != os.getuid() or not stat.S_ISREG(info.st_mode):
        stream.close()
        raise PermissionError("supervisor lock is not a private user-owned file")
    try:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        stream.close()
        raise RuntimeError("six-camera recovery supervisor already owns monitoring") from None
    return stream


def request_stop_if_active(timeout: float = STOP_GRACE_SECONDS) -> int | None:
    """Cancel an active supervisor; return None when no supervisor owns the lock."""
    try:
        fd = os.open(LOCK_PATH, os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_NOFOLLOW", 0))
    except FileNotFoundError:
        return None
    except OSError:
        print("STOP FAILED: recovery supervisor lock is inaccessible.", file=sys.stderr)
        return 2
    try:
        info = os.fstat(fd)
        if info.st_uid != os.getuid() or not stat.S_ISREG(info.st_mode):
            print("STOP FAILED: recovery supervisor lock is not user-owned.", file=sys.stderr)
            return 2
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        else:
            return None
        record = None
        # Owner metadata is rewritten under the held flock. A reader can catch
        # the tiny truncate/write interval, so retry boundedly before declaring
        # a valid active owner unverifiable.
        for _ in range(10):
            record = _read_json(LOCK_PATH)
            if record is not None:
                break
            time.sleep(0.02)
        if (not record or record.get("mode") != "recovery-supervisor"
                or not isinstance(record.get("pid"), int)
                or record.get("start_ticks") != _start_ticks(record["pid"])):
            print("STOP FAILED: recovery supervisor owner could not be verified.", file=sys.stderr)
            return 2
        try:
            os.kill(record["pid"], signal.SIGTERM)
        except ProcessLookupError:
            pass
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                time.sleep(min(0.1, max(0.0, deadline - time.monotonic())))
                continue
            final = _read_json(LOCK_PATH) or {}
            if final.get("state") not in {"stopped", "failed"}:
                print("STOP FAILED: supervisor released ownership without a final state.",
                      file=sys.stderr)
                return 2
            if final.get("child_pid") is not None:
                print("STOP FAILED: supervisor still reports a child process.", file=sys.stderr)
                return 2
            if final.get("state") == "stopped":
                print("Monitoring stopped; recovery supervisor and child exited cleanly.")
                return 0
            print("STOP FAILED: recovery supervisor ended in a failed state.", file=sys.stderr)
            return 2
        print("STOP FAILED: recovery cancellation exceeded its cleanup deadline.", file=sys.stderr)
        return 2
    finally:
        os.close(fd)


def supervise(command: list[str]) -> int:
    if not command or any(not isinstance(item, str) or not item for item in command):
        raise ValueError("a non-empty child command is required")
    owner = _acquire_lock()
    cancel = threading.Event()
    previous_handlers = {}

    def request_cancel(_signum, _frame):
        cancel.set()

    for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        previous_handlers[signum] = signal.signal(signum, request_cancel)

    attempt = 0
    child = None
    result = 2
    try:
        # Publish supervisor ownership before cleanup checks so `stop` can
        # cancel safely even during the preflight/backoff boundary.
        _write_owner(owner, state="starting", attempt=attempt, child_pid=None,
                     child_start_ticks=None, backoff_seconds=0, cleanup=None)
        clean, evidence = _child_cleanup_verified()
        if not clean:
            # On first launch there may be no previous owner at all. Locks and
            # IPC must still be absent; the launcher will create its own files.
            from src.runtime.live_launcher import (
                _camera_locks_free, _preview_ipc_clear, _telemetry_ipc_checks,
            )
            try:
                containers = subprocess.run(
                    ["docker", "ps", "--all", "--filter",
                     "name=ai-surveillance-six-live-", "--format", "{{.Names}}"],
                    capture_output=True, text=True, timeout=5, check=False,
                    env=os.environ.copy(),
                )
                container_names = containers.stdout.splitlines() if containers.returncode == 0 else None
            except (OSError, subprocess.SubprocessError):
                container_names = None
            initial = {"camera_locks_free": _camera_locks_free(),
                       "preview_ipc_absent": _preview_ipc_clear(),
                       "telemetry_ipc_absent": all(_telemetry_ipc_checks().values()),
                       "owned_containers_absent": (container_names is not None and
                           not any(name.startswith("ai-surveillance-six-live-")
                                   for name in container_names))}
            if not all(initial.values()):
                raise RuntimeError(f"unsafe resources exist before first launch: {initial}")
            evidence = {"initial_resources": initial}

        while not cancel.is_set():
            attempt += 1
            _write_owner(owner, state="starting", attempt=attempt, child_pid=None,
                         child_start_ticks=None, backoff_seconds=0, cleanup=evidence)
            print(f"SIX_SUPERVISOR state=starting attempt={attempt}", flush=True)
            try:
                child = subprocess.Popen(command, cwd=ROOT, env=os.environ.copy(),
                                         start_new_session=True)
            except OSError as exc:
                print(f"SIX_SUPERVISOR state=failed reason=child_start_{type(exc).__name__}",
                      file=sys.stderr, flush=True)
                result = 2
                break
            _write_owner(owner, state="running", attempt=attempt, child_pid=child.pid,
                         child_start_ticks=_start_ticks(child.pid), backoff_seconds=0,
                         cleanup=None)
            cancelled_child = False
            while child.poll() is None:
                if cancel.wait(0.2):
                    cancelled_child = True
                    print("SIX_SUPERVISOR state=cancelling_child signal=SIGTERM", flush=True)
                    try:
                        child.send_signal(signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    deadline = time.monotonic() + STOP_GRACE_SECONDS
                    while child.poll() is None and time.monotonic() < deadline:
                        time.sleep(0.1)
                    if child.poll() is None:
                        _write_owner(owner, state="stopping", attempt=attempt,
                                     child_pid=child.pid,
                                     child_start_ticks=_start_ticks(child.pid),
                                     backoff_seconds=0, cleanup=None)
                        print("SIX_SUPERVISOR state=stopping reason=child_cleanup_exceeded_grace; "
                              "retaining ownership until verified child exit",
                              file=sys.stderr, flush=True)
                        # Do not leave a camera-owning child behind. This is a
                        # fail-closed wait, not a kill or a restart; the child
                        # retains its own orderly container/source cleanup.
                        child.wait()
                    exit_code = child.returncode
                    clean, cleanup = _child_cleanup_verified()
                    if not clean:
                        print("SIX_SUPERVISOR state=failed reason=manual_stop_cleanup_unverified "
                              + json.dumps(cleanup, sort_keys=True),
                              file=sys.stderr, flush=True)
                        result = 2
                    else:
                        result = 0 if exit_code == 0 else 2
                    break
            if cancelled_child:
                child = None
                break
            exit_code = child.wait()
            child = None
            clean, evidence = _child_cleanup_verified()
            if not clean:
                print("SIX_SUPERVISOR state=failed reason=cleanup_not_proven "
                      + json.dumps(evidence, sort_keys=True), file=sys.stderr, flush=True)
                result = 2
                break
            if exit_code == 0:
                result = 0
                break
            if exit_code != RECOVERY_EXIT_CODE:
                print(f"SIX_SUPERVISOR state=failed child_exit={exit_code}; no retry for fatal/unsafe exit",
                      file=sys.stderr, flush=True)
                result = exit_code if 0 < exit_code < 126 else 2
                break
            delay = BACKOFF_SECONDS[min(attempt - 1, len(BACKOFF_SECONDS) - 1)]
            _write_owner(owner, state="backoff", attempt=attempt, child_pid=None,
                         child_start_ticks=None, backoff_seconds=delay,
                         cleanup=evidence)
            print(f"SIX_SUPERVISOR state=backoff attempt={attempt} seconds={delay}", flush=True)
            if cancel.wait(delay):
                result = 0
                break
        if cancel.is_set() and child is None and result == 2:
            result = 0
        final_state = "stopped" if result == 0 else "failed"
        _write_owner(owner, state=final_state, attempt=attempt, child_pid=None,
                     child_start_ticks=None, backoff_seconds=0, exit_code=result)
        print(f"SIX_SUPERVISOR state={final_state} exit_code={result}", flush=True)
        return result
    finally:
        if child is not None and child.poll() is None:
            cancel.set()
            try:
                child.send_signal(signal.SIGTERM)
                try:
                    child.wait(timeout=STOP_GRACE_SECONDS)
                except subprocess.TimeoutExpired:
                    _write_owner(owner, state="stopping", attempt=attempt,
                                 child_pid=child.pid,
                                 child_start_ticks=_start_ticks(child.pid),
                                 backoff_seconds=0, cleanup=None)
                    child.wait()
            except ProcessLookupError:
                pass
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)
        owner.close()


def main(argv: list[str] | None = None) -> int:
    command = list(sys.argv[1:] if argv is None else argv)
    if command and command[0] == "--":
        command.pop(0)
    if not command:
        print("Usage: python -m src.runtime.live_supervisor -- <launcher command...>",
              file=sys.stderr)
        return 2
    try:
        return supervise(command)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"SIX_SUPERVISOR state=failed reason={type(exc).__name__}: {exc}",
              file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
