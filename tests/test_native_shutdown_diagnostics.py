"""CPU-only checks of the diagnostic gate, deadline and private evidence."""
import json
import os
from pathlib import Path
from types import SimpleNamespace
import threading
import pytest
from scripts import native_shutdown_diagnostics as diag
from services.gpu.runtime import live_launcher as live


def bundle(tmp_path):
    directory=tmp_path/'deepstream-shutdown-gdb-test'/'diagnostics'
    directory.mkdir(parents=True)
    for name in ('gdb','capture.py','target.py','manifest.json','lib/ld-linux-x86-64.so.2'):
        path=directory/name; path.parent.mkdir(exist_ok=True);path.touch()
    return directory


def test_default_and_opt_in_launcher_command(tmp_path):
    directory=bundle(tmp_path)
    args=('image',tmp_path,'none',None,None,'ai-surveillance-six-live-test',tmp_path/'binary',tmp_path/'slot')
    default=live._docker_args(*args, runtime_limit_seconds=40)
    opt=live._docker_args(*args, runtime_limit_seconds=40, shutdown_gdb_dir=directory)
    assert '--cap-add=SYS_PTRACE' not in default
    assert '/diag/target.py' not in default[-1]
    assert '--cap-add=SYS_PTRACE' in opt
    assert '/diag/target.py' in opt[-1]
    assert '--cap-drop=ALL' in opt
    assert '--privileged' not in opt
    assert not any('seccomp=unconfined' in x for x in opt)
    assert any('dst=/diag,readonly' in x for x in opt)


def test_missing_tooling_fails_closed(tmp_path):
    with pytest.raises(RuntimeError,match='incomplete'):
        diag.six_live_debugger_command(['docker','run','image'],'image',tmp_path)


def test_backtrace_one_bounded_command_private_output(tmp_path,monkeypatch):
    tmp_path.chmod(0o700)
    calls=[]
    def run(command,**kw):
        calls.append((command,kw));kw['stdout'].write('synthetic stacks\n')
        return SimpleNamespace(returncode=2)
    monkeypatch.setattr(diag.subprocess,'run',run)
    output=tmp_path/'threads.log'
    result=diag.six_live_shutdown_backtrace('ai-surveillance-six-live-test',output)
    assert result['capture_exit']==2
    assert len(calls)==1 and calls[0][1]['timeout']==5
    assert calls[0][0][-1]==diag.SIX_LIVE_NATIVE_EXE
    assert calls[0][0][3]==f'{os.getuid()}:{os.getgid()}'
    assert output.stat().st_mode & 0o777==0o600
    with pytest.raises(FileExistsError):
        diag.six_live_shutdown_backtrace('ai-surveillance-six-live-test',output)
    with pytest.raises(RuntimeError,match='unrelated'):
        diag.six_live_shutdown_backtrace('unrelated',output)


def test_no_capture_after_null_completes(tmp_path,monkeypatch):
    d=live.ChildOutputDiagnostics()
    d.ingest('SIX_SHUTDOWN event=pipeline_null_started')
    d.ingest('SIX_SHUTDOWN event=pipeline_null_observed')
    monkeypatch.setattr(diag,'six_live_shutdown_backtrace',lambda *a:pytest.fail('unexpected attach'))
    result={}
    thread=diag.start_shutdown_capture('unused',tmp_path/'log',d,SimpleNamespace(poll=lambda:None),999999999,result)
    thread.join(1)
    assert not thread.is_alive() and result['ok']


def test_one_capture_on_stalled_null_and_exception_is_fail_closed(tmp_path,monkeypatch):
    d=live.ChildOutputDiagnostics();d.null_started.set()
    calls=[]
    def capture(*args): calls.append(args);raise TimeoutError('bounded failure')
    monkeypatch.setattr(diag,'six_live_shutdown_backtrace',capture)
    result={}
    thread=diag.start_shutdown_capture('unused',tmp_path/'log',d,SimpleNamespace(poll=lambda:None),999999999,result)
    thread.join(1)
    assert not thread.is_alive() and len(calls)==1
    assert result=={'ok':False,'error':'TimeoutError'}


def test_private_output_and_production_binary_refused(tmp_path):
    tmp_path.chmod(0o755)
    with pytest.raises(RuntimeError,match='private'):
        diag._open_private_output(tmp_path/'log')
    with pytest.raises(RuntimeError,match='isolated'):
        diag.validate_six_live_bundle(tmp_path/'production',tmp_path/'bundle')


def test_diagnostic_needs_explicit_short_duration_before_any_camera():
    with pytest.raises(SystemExit):
        live.main(['--shutdown-gdb-dir','missing','--run','--infer-config','unused'])


def test_insufficient_capture_budget_fails_closed(tmp_path,monkeypatch):
    import time
    d=live.ChildOutputDiagnostics();d.null_started.set()
    monkeypatch.setattr(diag,'six_live_shutdown_backtrace',lambda *a:pytest.fail('over-budget attach'))
    result={}
    thread=diag.start_shutdown_capture('unused',tmp_path/'log',d,SimpleNamespace(poll=lambda:None),time.monotonic()+1,result)
    thread.join(1)
    assert not thread.is_alive() and result['ok'] is False
    assert result['reason']=='insufficient capture/cleanup budget'


def test_hash_tampering_rejected_before_debugger(tmp_path):
    import hashlib
    directory=bundle(tmp_path)
    binary=directory.parent/'viewer'
    binary.write_bytes(b'isolated viewer')
    (directory/'manifest.json').write_text(json.dumps({
        'diagnostic_only':True,'binary_sha256':'0'*64}))
    with pytest.raises(RuntimeError,match='hash mismatch'):
        diag.validate_six_live_bundle(binary,directory)
