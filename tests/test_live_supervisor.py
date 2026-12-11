"""CPU-only tests for exclusive, cancellable live recovery supervision."""
from __future__ import annotations

import os
import signal
import threading
from types import SimpleNamespace

import pytest

from src.runtime import live_supervisor as supervisor


def test_supervisor_lock_rejects_second_owner(tmp_path, monkeypatch):
    monkeypatch.setattr(supervisor, "ROOT", tmp_path)
    monkeypatch.setattr(supervisor, "LOCK_PATH", tmp_path / ".runtime/supervisor.lock")
    owner = supervisor._acquire_lock()
    try:
        with pytest.raises(RuntimeError, match="already owns monitoring"):
            supervisor._acquire_lock()
    finally:
        owner.close()


def test_recoverable_exit_is_retried_only_after_cleanup_and_with_backoff(
        tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(supervisor, "ROOT", tmp_path)
    monkeypatch.setattr(supervisor, "LOCK_PATH", tmp_path / ".runtime/supervisor.lock")
    monkeypatch.setattr(supervisor, "PREVIEW_OWNER_PATH", tmp_path / ".runtime/preview.lock")
    cleanup = []
    monkeypatch.setattr(supervisor, "_child_cleanup_verified",
                        lambda: (cleanup.append(True) or True, {"all_resources_absent": True}))
    signal_handlers = {}
    monkeypatch.setattr(supervisor.signal, "signal",
                        lambda signum, handler: signal_handlers.setdefault(signum, handler))

    class CancelAfterBackoff:
        def __init__(self):
            self.cancelled = False
            self.wait_calls = []

        def set(self):
            self.cancelled = True

        def is_set(self):
            return self.cancelled

        def wait(self, timeout):
            self.wait_calls.append(timeout)
            self.cancelled = True
            return True

    cancel = CancelAfterBackoff()
    monkeypatch.setattr(supervisor.threading, "Event", lambda: cancel)
    started = []

    class Child:
        pid = os.getpid()
        returncode = 75

        def __init__(self, *args, **kwargs):
            started.append((args, kwargs))

        def poll(self):
            return self.returncode

        def wait(self):
            return self.returncode

    monkeypatch.setattr(supervisor.subprocess, "Popen", Child)
    result = supervisor.supervise(["fixture-launcher"])
    assert result == 0
    assert len(started) == 1
    assert cleanup == [True, True]  # startup safety and retry cleanup evidence
    assert cancel.wait_calls == [5]
    assert "state=backoff attempt=1 seconds=5" in capsys.readouterr().out
    record = supervisor._read_json(supervisor.LOCK_PATH)
    assert record["state"] == "stopped"
    assert record["child_pid"] is None


def test_manual_shutdown_during_preflight_prevents_child_start(
        tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(supervisor, "ROOT", tmp_path)
    monkeypatch.setattr(supervisor, "LOCK_PATH", tmp_path / ".runtime/supervisor.lock")
    monkeypatch.setattr(supervisor, "PREVIEW_OWNER_PATH", tmp_path / ".runtime/preview.lock")
    entered = threading.Event()
    continue_preflight = threading.Event()

    def cleanup():
        entered.set()
        assert continue_preflight.wait(2)
        return True, {"clean": True}

    monkeypatch.setattr(supervisor, "_child_cleanup_verified", cleanup)
    handlers = {}
    monkeypatch.setattr(supervisor.signal, "signal",
                        lambda signum, handler: handlers.__setitem__(signum, handler))
    starts = []
    monkeypatch.setattr(supervisor.subprocess, "Popen",
                        lambda *args, **kwargs: starts.append(args))
    result = []
    thread = threading.Thread(target=lambda: result.append(
        supervisor.supervise(["fixture-launcher"])))
    thread.start()
    assert entered.wait(2)
    record = supervisor._read_json(supervisor.LOCK_PATH)
    assert record["state"] == "starting"
    handlers[signal.SIGTERM](signal.SIGTERM, None)
    continue_preflight.set()
    thread.join(2)
    assert not thread.is_alive()
    assert result == [0]
    assert starts == []
    assert supervisor._read_json(supervisor.LOCK_PATH)["state"] == "stopped"
    assert "state=stopped exit_code=0" in capsys.readouterr().out


def test_manual_shutdown_cancels_active_child_without_retry(
        tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(supervisor, "ROOT", tmp_path)
    monkeypatch.setattr(supervisor, "LOCK_PATH", tmp_path / ".runtime/supervisor.lock")
    monkeypatch.setattr(supervisor, "PREVIEW_OWNER_PATH", tmp_path / ".runtime/preview.lock")
    monkeypatch.setattr(supervisor, "_child_cleanup_verified", lambda: (True, {"clean": True}))
    handlers = {}
    monkeypatch.setattr(supervisor.signal, "signal",
                        lambda signum, handler: handlers.__setitem__(signum, handler))
    started = threading.Event()
    launch_count = []

    class Child:
        pid = os.getpid()
        returncode = None

        def __init__(self, *args, **kwargs):
            launch_count.append(1)
            started.set()

        def poll(self):
            return self.returncode

        def send_signal(self, signum):
            assert signum == signal.SIGTERM
            self.returncode = 0

    monkeypatch.setattr(supervisor.subprocess, "Popen", Child)
    result = []
    thread = threading.Thread(target=lambda: result.append(
        supervisor.supervise(["fixture-launcher"])))
    # signal.signal is mocked because the supervisor is intentionally run in a test thread.
    thread.start()
    assert started.wait(2)
    handlers[signal.SIGTERM](signal.SIGTERM, None)
    thread.join(2)
    assert not thread.is_alive()
    assert result == [0]
    assert launch_count == [1]
    assert "state=stopped exit_code=0" in capsys.readouterr().out
