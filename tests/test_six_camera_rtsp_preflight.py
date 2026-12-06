from types import SimpleNamespace

import pytest

from scripts.six_camera_live.rtsp_session_preflight import (
    SS_RTSP_COMMAND,
    inspect_established_rtsp_sessions,
)


def _completed(stdout="", stderr="", returncode=0):
    return SimpleNamespace(stdout=stdout, stderr=stderr, returncode=returncode)


def test_rtsp_preflight_uses_valid_ss_destination_port_filter_and_accepts_no_sessions():
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        return _completed()

    assert inspect_established_rtsp_sessions(run) == ()
    assert calls == [(SS_RTSP_COMMAND, {
        "capture_output": True, "text": True, "check": False,
    })]
    assert SS_RTSP_COMMAND == (
        "ss", "-Htn", "state", "established", "( dport = :554 )",
    )


@pytest.mark.parametrize("peer", ["192.168.1.210:554", "[2001:db8::2]:554"])
def test_rtsp_preflight_reports_active_session_rows(peer):
    line = f"ESTAB 0 0 192.168.1.4:45000 {peer}\n"
    assert inspect_established_rtsp_sessions(
        lambda *_args, **_kwargs: _completed(stdout=line)
    ) == (line.strip(),)


def test_rtsp_preflight_fails_closed_on_command_failure():
    with pytest.raises(RuntimeError, match="SS_COMMAND_FAILED"):
        inspect_established_rtsp_sessions(
            lambda *_args, **_kwargs: _completed(stderr="ss failed", returncode=1)
        )


def test_rtsp_preflight_fails_closed_when_command_cannot_start():
    def run(*_args, **_kwargs):
        raise FileNotFoundError("ss")

    with pytest.raises(RuntimeError, match="SS_COMMAND_UNAVAILABLE"):
        inspect_established_rtsp_sessions(run)


@pytest.mark.parametrize("stdout", [
    "not an ss row\n",
    "ESTAB 0 nope local:22 remote:554\n",
    "ESTAB 0 0 local:22 remote:8554\n",
])
def test_rtsp_preflight_fails_closed_on_malformed_or_unfiltered_output(stdout):
    with pytest.raises(RuntimeError):
        inspect_established_rtsp_sessions(
            lambda *_args, **_kwargs: _completed(stdout=stdout)
        )


def test_rtsp_preflight_fails_closed_on_stderr_even_when_returncode_is_zero():
    with pytest.raises(RuntimeError, match="SS_REPORTED_ERROR"):
        inspect_established_rtsp_sessions(
            lambda *_args, **_kwargs: _completed(stderr="warning: inspection incomplete")
        )
