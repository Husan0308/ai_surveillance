"""Exercise orchestration without invoking NVIDIA, a real Docker daemon, or RTSP."""

import sys
from types import SimpleNamespace

import pytest

from src import runtime
from src.main import main


@pytest.fixture
def fake_docker(project, monkeypatch):
    # Real subprocess and stdin archive transfer. Simulate the two Docker commands.
    docker = project / "docker"
    docker.write_text(
        f"#!{sys.executable}\n"
        + r"""
import os,sys,pathlib,tarfile,time
root=pathlib.Path(__file__).parent
cid='a'*64
if sys.argv[1]=='stop':
    assert sys.argv[-1]==cid
    (root/'stopped').touch()
    sys.exit(0)
assert sys.argv[1]=='run'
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


def test_stop_from_another_process(tmp_path):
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
