"""Exercise orchestration without invoking NVIDIA, a real Docker daemon, or RTSP."""

import sys
from types import SimpleNamespace

import pytest

from src import runtime
from src.main import main


@pytest.fixture
def fake_docker(project, monkeypatch):
    # Real subprocess and stdin archive transfer with a local Docker CLI double.
    docker = project / "docker"
    docker.write_text(
        f"#!{sys.executable}\n"
        + r"""
import os,sys,pathlib,tarfile,time
root=pathlib.Path(__file__).parent
cid='a'*64
if sys.argv[1]=='ps':
    assert os.getsid(0)==os.getpid()
    if os.getenv('WAIT') and not (root/'stopped').exists():
        assert 'id='+cid in sys.argv
        print(cid, 'running')
    sys.exit(0)
if sys.argv[1]=='stop':
    assert os.getsid(0)==os.getpid()
    assert sys.argv[-1]==cid
    if os.getenv('INTERRUPT') and not (root/'interrupted').exists():
        (root/'interrupted').touch()
        sys.exit(130)
    (root/'stopped').touch()
    sys.exit(0)
assert sys.argv[1]=='run'
if os.getenv('CONFLICT'):
    sys.exit(125)
assert 'SURVEILLANCE_RTSP_PASSWORD' not in os.environ
assert 'rtsp://' not in str(sys.argv)
work=pathlib.Path(sys.argv[sys.argv.index('--cidfile')+1]).parent
(work/'cid').write_text(cid)
with tarfile.open(fileobj=sys.stdin.buffer, mode='r|') as data:
    app=data.extractfile(data.next()).read().decode()
    infer=data.extractfile(data.next()).read().decode()
assert 'filter-out-class-ids=1;2' in infer
assert 'config_tracker_NvDCF_perf.yml' in app
if 'file:///input.mp4' in app:
    assert sys.argv[sys.argv.index('--network')+1]=='none'
    assert 'rtsp://' not in app
    if os.getenv("NO_TRACKS"):
        sys.exit(0)
    for i in range(6):
        for f in range(3):
            (work/'tracks'/f'00_{i:03}_{f:06}.txt').write_text("Person 3 0 0 0 10 20 30 40 0 0 0 0 0 0 0 0.9\n")
else:
    assert app.count('rtsp://')==6
    print('rtsp://fake:pass@192.0.2.10:554/test private:#pass')
    if os.getenv('FAIL'):
        sys.exit(12)
    print('**PERF: '+6*'20.00 (20.00) ')
    print('**PERF: '+6*'20.00 (20.00) ',flush=True)
    if os.getenv('WAIT'):
        (root/'.runtime'/'person.stop').touch()
        for _ in range(100):
            if (root/'stopped').exists():
                sys.exit(0)
            time.sleep(0.05)
        sys.exit(2)
"""
    )
    docker.chmod(0o700)
    monkeypatch.setenv("PATH", str(project))
    monkeypatch.setattr(runtime, "display_args", list)
    monkeypatch.setattr("src.main.preflight", lambda _: None)
    return project


def test_live_process(fake_docker, capsys, monkeypatch):
    monkeypatch.setenv("SURVEILLANCE_RTSP_PASSWORD", "private:#pass")
    assert main(["live"], fake_docker) == 0
    result = capsys.readouterr()
    assert "Six camera streams ready" in result.out
    for secret in ("private", "192.0.2.10", "fake:pass"):
        assert secret not in result.out + result.err


def test_abnormal_exit(fake_docker, monkeypatch, capsys):
    monkeypatch.setenv("FAIL", "yes")
    assert main(["live"], fake_docker) == 1
    assert "code 12" in capsys.readouterr().err


def test_shutdown_targets_only_the_owned_container(fake_docker, monkeypatch):
    monkeypatch.setenv("WAIT", "yes")
    assert main(["live"], fake_docker) == 0
    assert (fake_docker / "stopped").exists()
    assert not (fake_docker / ".runtime/person.stop").exists()


@pytest.mark.parametrize("empty", [True, False])
def test_gpu_test_logic_requires_real_evidence_even_after_exit_zero(fake_docker, monkeypatch, empty):
    if empty:
        monkeypatch.setenv("NO_TRACKS", "1")
    (fake_docker / ".env").unlink()
    clip = fake_docker / "test.mp4"
    clip.write_bytes(b"fixture")
    assert main(["smoke", str(clip)], fake_docker) == int(empty)
    assert not list((fake_docker / ".runtime").iterdir())


def test_container_arguments(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, "display_args", lambda: ["-e", "DISPLAY=:0"])
    args = runtime.command({"/models/labels.txt": tmp_path / "labels.txt"}, tmp_path, None)
    assert args[args.index("--network") + 1] == "bridge"
    assert args[args.index("--gpus") + 1] == "device=0"
    assert "--privileged" not in args
    assert "--rm" in args and "--read-only" in args
    assert "dst=/models/labels.txt,readonly" in str(args)
    assert "deepstream-app" in args[-1] and "--tiledtext" in args[-1]
    assert "sha256:" in runtime.IMAGE


@pytest.mark.parametrize(
    "memory,network,session,match",
    [
        ("300", False, "", "GPU"),
        ("4000", True, "", "bridge"),
        ("4000", False, "1 2 192.0.2.1:123 192.0.2.10:554", "session"),
    ],
)
def test_preflight_blocks_conflicts(monkeypatch, memory, network, session, match):
    def query(args, **kwargs):
        outputs = {
            "nvidia-smi": memory,
            "ss": session,
            "docker": '[{"Driver":"bridge","Internal":false,"EnableIPv6":'
            + str(network).lower()
            + "}]",
        }
        return SimpleNamespace(stdout=outputs[args[0]])

    monkeypatch.setattr(runtime.subprocess, "run", query)
    with pytest.raises(RuntimeError, match=match):
        runtime.preflight("192.0.2.10:554")


def test_stop_from_another_process(fake_docker):
    tmp_path = fake_docker
    import subprocess
    import time

    from src.main import ownership

    script = "from src.main import request_stop;from pathlib import Path;import sys;request_stop(Path(sys.argv[1]))"
    with ownership(tmp_path) as stop:
        child = subprocess.Popen([sys.executable, "-c", script, str(tmp_path)])
        deadline = time.monotonic() + 3
        while not stop.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert stop.is_file()
    assert child.wait(timeout=3) == 0
    assert not stop.exists()


def test_interrupt_during_stop_then_restart(fake_docker, monkeypatch):
    monkeypatch.setenv("WAIT", "1")
    monkeypatch.setenv("INTERRUPT", "1")
    assert main(["live"], fake_docker) == 0
    assert (fake_docker / "interrupted").exists()
    assert (fake_docker / "stopped").exists()
    monkeypatch.delenv("WAIT")
    assert main(["live"], fake_docker) == 0


def test_name_conflict_does_not_try_to_stop_another_owner(fake_docker, monkeypatch, capsys):
    monkeypatch.setenv("CONFLICT", "yes")
    assert main(["live"], fake_docker) == 1
    assert "scripts/stop.sh" in capsys.readouterr().err
    assert not (fake_docker / "stopped").exists()


@pytest.mark.parametrize(
    "mode", ["running", "exited", "wrong-root", "wrong-image", "wrong-name", "gone"]
)
def test_explicit_stop_after_lost_launcher(project, monkeypatch, mode):
    import json
    import os
    from subprocess import CompletedProcess

    cid = "b" * 64
    name = f"ds-person-live-{os.getuid()}"
    folder = project.parent if mode == "wrong-root" else project
    mount = {
        "Destination": "/models/peoplenet.onnx",
        "Type": "bind",
        "Source": str(folder / "models/peoplenet.onnx"),
    }
    info = {
        "Id": cid,
        "Name": "/" + name,
        "Mounts": [mount],
        "HostConfig": {"AutoRemove": True},
        "Config": {
            "Image": "unexpected" if mode == "wrong-image" else runtime.IMAGE,
            "Entrypoint": ["/bin/sh"],
            "User": f"{os.getuid()}:1000",
            "Cmd": ["-ec", runtime.ENTRY],
        },
    }
    commands = []
    state = "exited" if mode == "exited" else "running"

    def docker(*args, **kwargs):
        nonlocal state
        out = ""
        if args[0] == "ps":
            if f"name={name}" in args:
                if mode != "gone":
                    out = f"{cid} {name}" + ("-other" if mode == "wrong-name" else "")
            elif state:
                assert f"id={cid}" in args
                out = f"{cid} {state}"
        elif args[0] == "container":
            assert args == ("container", "inspect", cid)
            out = json.dumps([info])
        else:
            commands.append(args)
            state = None
        return CompletedProcess(args, 0, stdout=out, stderr="")

    monkeypatch.setattr(runtime, "_docker", docker)
    if mode != "running":
        (project / ".runtime").mkdir()
        (project / ".runtime/person-live.lock").touch()
    assert main(["stop"], project) == int(mode in ("wrong-root", "wrong-image"))
    if mode == "running":
        assert commands == [("stop", "-t", "15", cid)]
    elif mode == "exited":
        assert commands == [("rm", cid)]
    else:
        assert commands == []


def test_unconfirmed_stop_fails_without_force_removal(monkeypatch):
    calls = []

    def docker(*args, **kwargs):
        calls.append(args[0])
        return SimpleNamespace(returncode=130)

    monkeypatch.setattr(runtime, "_state", lambda _: "running")
    monkeypatch.setattr(runtime, "_docker", docker)
    with pytest.raises(RuntimeError, match="still running"):
        runtime._stop_owned("b" * 64)
    assert calls == ["stop", "stop"]


def test_interrupt_status_after_auto_removal_is_success(monkeypatch):
    states = iter(["running", None])
    calls = []

    def docker(*args, **kwargs):
        calls.append(args)
        return SimpleNamespace(returncode=130)

    monkeypatch.setattr(runtime, "_state", lambda _: next(states))
    monkeypatch.setattr(runtime, "_docker", docker)
    runtime._stop_owned("b" * 64)
    assert calls == [("stop", "-t", "15", "b" * 64)]


def test_failed_docker_query_never_reports_success(monkeypatch, project, capsys):
    import subprocess

    def docker(*args, **kwargs):
        assert args[0] == "ps"
        return subprocess.CompletedProcess(args, 1, stdout="", stderr="daemon failed")

    monkeypatch.setattr(runtime, "_docker", docker)
    assert main(["stop"], project) == 1
    assert "stopped" not in capsys.readouterr().out
