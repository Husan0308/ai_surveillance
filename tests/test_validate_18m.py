import http.server
import importlib.util
import json
import os
import secrets
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HELPER = ROOT / 'scripts/six_camera_live/validate_18m.py'
spec = importlib.util.spec_from_file_location('validate_18m', HELPER)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)


def _rows(path):
    rows = []
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _fake_run(tmp_path, monkeypatch, runid='fixture'):
    runtime = tmp_path / 'runtime'
    run_dir = runtime / runid
    run_dir.mkdir(parents=True, mode=0o700)
    report = run_dir / 'monitor_18m.jsonl'
    report.touch(mode=0o600)
    state = {'run_id': runid, 'report': str(report), 'display': ':fixture',
             'xauthority': '/tmp/fake-xauthority', 'start_mono': time.monotonic()}
    (run_dir / 'state.json').write_text(json.dumps(state))
    os.chmod(run_dir / 'state.json', 0o600)
    monkeypatch.setattr(module, 'RUNTIME', runtime)
    return run_dir, report


def _fake_child(tmp_path, *, graceful=True, exit_code=None):
    child = tmp_path / ('fake_launcher_' + secrets.token_hex(3) + '.py')
    if exit_code is not None:
        source = f'import time\ntime.sleep(0.15)\nraise SystemExit({exit_code})\n'
    elif graceful:
        source = ('import signal,sys,time\n'
                  'signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))\n'
                  'while True: time.sleep(.05)\n')
    else:
        source = 'import time\nwhile True: time.sleep(.05)\n'
    child.write_text(source)
    return [sys.executable, str(child)]


def _bypass_candidate_pins_for_unit(monkeypatch):
    """Let preflight unit tests reach their specifically mocked gate.

    Candidate provenance tests are separate and require an ignored local
    .runtime bundle; a missing candidate must not mask GPU/ownership behavior.
    """
    monkeypatch.setattr(module, '_verify_candidate_file', lambda *_a, **_k: None)
    monkeypatch.setattr(module, '_verify_runtime_image_pin', lambda: None)


def _good_health(port, timeout=3):
    del timeout
    if port == 8100:
        body = {'service': 'api_service', 'status': 'ok', 'ml_accessible': True}
    else:
        body = {'service': 'ml_service', 'status': 'ok', 'monitoring_status': 'fresh',
                'analytics_status': 'ready', 'six_camera_readiness': 'ready',
                'shared_pipeline_status': 'healthy', 'cameras': []}
    return module.HealthResult(200, body)


def test_isolated_18m_launcher_explicitly_enables_bounded_stall_diagnostics():
    command = module.launcher_cmd()
    assert command[0] == str(ROOT / '.runtime/full-stack-venv/bin/python')
    assert command[1] == '-B'
    assert command[2] == str(module.CANDIDATE_LAUNCHER)
    assert command[command.index('--mosaic-viewer-binary') + 1] == str(module.CANDIDATE)
    assert '--run' in command and '--monitor' in command
    assert '--source-stall-diagnostics' in command
    assert '--upstream-progress-diagnostics' in command
    assert '--verify-fullscreen' in command
    assert [command[index + 1] for index, value in enumerate(command[:-1])
            if value == '--fullscreen-camera'] == [
                'CAM-01', 'CAM-02', 'CAM-03', 'CAM-04', 'CAM-05', 'CAM-06']
    assert command[command.index('--mosaic-viewer-binary') + 1] == str(module.CANDIDATE)


def test_validation_contract_preserves_18m_and_defines_bounded_short_mode(monkeypatch):
    monkeypatch.delenv('SIX_LIVE_REQUIRED_NATIVE_OBSERVATION_SECONDS', raising=False)
    default = module.validation_contract()
    assert default.acceptance_mode == '18M'
    assert default.observation_seconds == 1080
    assert default.startup_allowance_seconds == 300
    assert default.shutdown_reserve_seconds == 90
    assert default.pre_stop_deadline_seconds == 1380
    assert default.overall_deadline_seconds == 1500

    monkeypatch.setenv('SIX_LIVE_REQUIRED_NATIVE_OBSERVATION_SECONDS', '1')
    short = module.validation_contract(module.SHORT_ACCEPTANCE_MODE)
    assert short.acceptance_mode == 'SHORT_LIVE_300S'
    assert short.observation_seconds == 300
    assert short.startup_allowance_seconds == 300
    assert short.shutdown_reserve_seconds == 90
    assert short.pre_stop_deadline_seconds == 600
    assert short.overall_deadline_seconds == 720
    with pytest.raises(ValueError, match='unsupported_validation_mode'):
        module.validation_contract('SHORT_LIVE_299S')


def test_cli_selects_short_mode_only_with_explicit_flag(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(module, 'RUNTIME', tmp_path / 'runtime')
    selected = []
    monkeypatch.setattr(module, 'start_run',
                        lambda **kwargs: (selected.append(kwargs) or tmp_path / 'report'))
    module.main(['start'])
    assert selected == [{'acceptance_mode': '18M'}]
    capsys.readouterr()
    module.main(['start', '--short-live-300s'])
    assert selected[-1] == {'acceptance_mode': 'SHORT_LIVE_300S'}
    capsys.readouterr()

    before = list(selected)
    with pytest.raises(SystemExit, match='usage: validate_18m.py start'):
        module.main(['start', '--observation-seconds', '300'])
    with pytest.raises(SystemExit, match='usage: validate_18m.py start'):
        module.main(['start', '--short-live-300s', '--short-live-300s'])
    assert selected == before


@pytest.mark.parametrize(('acceptance_mode', 'observation', 'startup', 'pre_stop',
                          'overall', 'report_name'), [
    ('18M', 1080, 300, 1380, 1500, 'monitor_18m.jsonl'),
    ('SHORT_LIVE_300S', 300, 300, 600, 720, 'monitor_short_live_300s.jsonl'),
])
def test_start_run_persists_mode_and_derived_systemd_deadline(
        tmp_path, monkeypatch, acceptance_mode, observation, startup, pre_stop,
        overall, report_name):
    runtime = tmp_path / 'runtime'
    monkeypatch.setattr(module, 'RUNTIME', runtime)
    calls = []

    def fake_call(argv, timeout):
        calls.append((list(argv), timeout))
        if argv[0] == 'systemd-run':
            return subprocess.CompletedProcess(argv, 0, '', '')
        return subprocess.CompletedProcess(argv, 0, 'active\n', '')

    report = module.start_run(
        preflight_fn=lambda: {'display': ':fixture', 'xauthority': '/tmp/xauth'},
        call_fn=fake_call, acceptance_mode=acceptance_mode)
    state = json.loads((report.parent / 'state.json').read_text())
    start_record = _rows(report)[-1]
    assert report.name == report_name
    assert state['acceptance_mode'] == acceptance_mode
    assert state['native_observation_target_seconds'] == observation
    assert state['startup_allowance_seconds'] == startup
    assert state['pre_stop_deadline_seconds'] == pre_stop
    assert state['overall_deadline_seconds'] == overall
    assert start_record['acceptance_mode'] == acceptance_mode
    assert start_record['required_native_observation_seconds'] == observation
    assert start_record['total_limit_seconds'] == overall
    systemd = calls[0][0]
    runtime_max = next(arg for arg in systemd if arg.startswith('--property=RuntimeMaxSec='))
    assert 0 < int(runtime_max.rsplit('=', 1)[1][:-1]) <= pre_stop
    assert f'--property=TimeoutStopSec=90s' in systemd


def test_short_timeline_requires_300_seconds_after_playing_not_process_start(tmp_path):
    timeline = module.NativeTimeline(tmp_path / 'launcher.log', observation_seconds=300)
    native_start = 10_000_000_000
    playing = native_start + 17_000_000_000
    timeline.native_start_ns = native_start
    timeline.playing_ns = playing
    assert not timeline.planned_observation_complete(playing + 299_000_000_000)
    assert timeline.planned_observation_complete(playing + 300_000_000_000)
    timeline.shutdown_requested_ns = playing + 299_000_000_000
    assert not timeline.observation_met(300)
    timeline.shutdown_requested_ns = playing + 300_000_000_000
    assert timeline.observation_met(300)


def test_short_mode_labels_never_claim_18m_or_soak_and_qt_is_not_observed():
    short = module.validation_contract(module.SHORT_ACCEPTANCE_MODE)
    qt = module._qt_presentation_evidence(None, Path('/tmp/not-a-run'))
    assert qt['verdict'] == 'NOT_OBSERVED'
    assert qt['source_frame_identity'] == 'NOT_OBSERVED_MOSAIC_V4'
    assert module._result_label(short, True, qt_verdict='PASS', native_success=True) == \
        'SHORT_LIVE_300S_PASS'
    assert module._result_label(short, False, qt_verdict='NOT_OBSERVED', native_success=True) == \
        'SHORT_LIVE_300S_NOT_OBSERVED'
    assert module._result_label(short, False, qt_verdict='INCONCLUSIVE', native_success=True) == \
        'SHORT_LIVE_300S_PARTIAL'


@pytest.mark.parametrize(('free_mib', 'accepted'), [(8026, True), (5119, False)])
def test_simulated_vram_samples_use_the_existing_5120_mib_preflight_gate(
        monkeypatch, free_mib, accepted):
    _bypass_candidate_pins_for_unit(monkeypatch)
    assert module.GPU_MIN_FREE_MIB == 5120
    monkeypatch.setattr(module, 'session', lambda *_: (True, ':fixture', '/tmp/xauth'))
    monkeypatch.setattr(module, '_container_names', lambda *_: ())
    monkeypatch.setattr(module, 'gpu_snapshot', lambda *_: {'vram_free_mib': free_mib})
    monkeypatch.setattr(module, '_camera_locks_free', lambda: True)
    monkeypatch.setattr(module, '_ipc_clear', lambda: {'preview': True, 'telemetry': True})
    monkeypatch.setattr(module, '_rtsp_rows', lambda *_: ())
    monkeypatch.setattr(module, 'health', _good_health)
    monkeypatch.setattr(module, '_monitor_lock_clear', lambda: True)
    monkeypatch.setattr(module, '_active_unit', lambda *_: False)
    monkeypatch.setattr(module, 'call', lambda args, _timeout=8, **_kw:
                        subprocess.CompletedProcess(args, 0, '', ''))
    if accepted:
        assert module.preflight(deadline=time.monotonic() + 10) == {
            'display': ':fixture', 'xauthority': '/tmp/xauth'}
    else:
        with pytest.raises(RuntimeError, match='gpu_unavailable_or_insufficient_free_vram'):
            module.preflight(deadline=time.monotonic() + 10)
def test_candidate_source_and_binary_are_alarm_free_and_isolated():
    if not module.CANDIDATE.is_file() or not (module.CANDIDATE_SOURCE / 'six_live_monitor.c').is_file():
        pytest.skip('requires the preserved local 18M native candidate under ignored .runtime')
    src = module.CANDIDATE_SOURCE / 'six_live_monitor.c'
    exe = module.CANDIDATE
    assert 'alarm(800)' not in src.read_text() and '_exit (124)' not in src.read_text()
    assert module.hashlib.sha256(exe.read_bytes()).hexdigest() == module.EXPECTED
    assert module.hashlib.sha256(module.CANDIDATE_LAUNCHER.read_bytes()).hexdigest() == \
        module.CANDIDATE_LAUNCHER_EXPECTED
    nm = subprocess.run(['nm', '-D', str(exe)], capture_output=True, text=True, check=True).stdout
    assert ' alarm@' not in nm
    assert ' sigaction@' in nm


def test_fix6_generation_ownership_and_upstream_counters_are_isolated():
    if not (module.CANDIDATE_SOURCE / 'six_live_monitor.c').is_file():
        pytest.skip('requires the preserved local Fix6 native source bundle under ignored .runtime')
    source = module.CANDIDATE_SOURCE / 'six_live_monitor.c'
    monitor = source.read_text()
    upstream = module.CANDIDATE_SOURCE / 'six_live_upstream_progress.c'
    upstream_text = upstream.read_text()
    source_bin = (module.CANDIDATE_ROOT / 'sources/apps/apps-common/src/deepstream_source_bin.c').read_text()

    copy_fn = monitor.split('static gpointer source_owner_copy', 1)[1].split(
        'static void source_owner_release', 1)[0]
    lineage = monitor.split('static GstPadProbeReturn source_lineage_probe', 1)[1].split(
        'static SourceOwnerResult source_frame_owner', 1)[0]
    owner_check = monitor.split('static SourceOwnerResult source_frame_owner', 1)[1].split(
        'gboolean six_live_preview_frame_generation', 1)[0]
    assert 'memcpy (copy, data, sizeof *copy)' in copy_fn
    assert 'memcpy (owned, &token, sizeof *owned)' in lineage
    assert 'token->generation =' not in owner_check
    assert 'source_owner_copy' in monitor and 'source_owner_release' in monitor
    assert 'source_generation[fm->source_id] == token->generation' in monitor
    assert 'source_frame_owner (fm, &owner)' in monitor
    assert monitor.index('source_frame_owner (fm, &owner)') < monitor.index('update(stage,fm->source_id')
    reconnect = monitor.split('void six_live_source_reconnecting', 1)[1].split(
        'void six_live_source_generation_boundary', 1)[0]
    assert 'source_epoch_ready[id] = FALSE' in reconnect
    assert 'six_upstream_progress_generation_begin (id)' in reconnect
    assert 'six_upstream_progress_generation_boundary (id, generation)' in monitor
    assert 'source_epoch_ready[id] = TRUE' in monitor
    assert 'generation != __atomic_load_n (&counter->generation' in upstream_text
    assert 'expected_generation' in upstream_text and 'generation_before == generation_after' in upstream_text
    assert 'SIX_LIVE_UPSTREAM_DIAGNOSTICS' in upstream_text
    assert 'SIX_UPSTREAM_RTP_PAD' in source_bin
    assert 'SIX_UPSTREAM_COMPRESSED_PRE_DECODE' in source_bin


def test_fix6_candidate_cli_constructs_without_opening_cameras():
    if not module.CANDIDATE_LAUNCHER.is_file():
        pytest.skip('requires the preserved local Fix6 launcher under ignored .runtime')
    env = os.environ.copy()
    env['SIX_LIVE_PROJECT_ROOT'] = str(ROOT)
    env['PYTHONPATH'] = str(ROOT)
    result = subprocess.run(
        [sys.executable, '-B', str(module.CANDIDATE_LAUNCHER), '--help'],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    assert '--upstream-progress-diagnostics' in result.stdout
    assert '--verify-fullscreen' in result.stdout
    assert module.CANDIDATE_LAUNCHER.read_text().count(
        'parser.add_argument("--upstream-progress-diagnostics"') == 1


def test_preflight_pins_both_fix6_artifacts_before_resource_checks(tmp_path, monkeypatch):
    candidate = tmp_path / 'deepstream-app'
    launcher = tmp_path / 'live_launcher.py'
    candidate.write_bytes(b'cpu test executable identity')
    launcher.write_bytes(b'cpu test launcher identity')
    monkeypatch.setattr(module, 'CANDIDATE', candidate)
    monkeypatch.setattr(module, 'CANDIDATE_LAUNCHER', launcher)
    monkeypatch.setattr(module, 'EXPECTED', module.hashlib.sha256(candidate.read_bytes()).hexdigest())
    monkeypatch.setattr(module, 'CANDIDATE_LAUNCHER_EXPECTED',
                        module.hashlib.sha256(launcher.read_bytes()).hexdigest())
    called = []
    monkeypatch.setattr(module, 'session', lambda *_: (called.append('session') or (True, ':x', '/tmp/x')))
    monkeypatch.setattr(module, '_container_names', lambda *_: ())
    monkeypatch.setattr(module, 'gpu_snapshot', lambda *_: {'vram_free_mib': 6000})
    monkeypatch.setattr(module, '_camera_locks_free', lambda: True)
    monkeypatch.setattr(module, '_ipc_clear', lambda: {'preview': True, 'telemetry': True})
    monkeypatch.setattr(module, '_rtsp_rows', lambda *_: ())
    monkeypatch.setattr(module, 'health', _good_health)
    monkeypatch.setattr(module, '_monitor_lock_clear', lambda: True)
    monkeypatch.setattr(module, '_active_unit', lambda *_: False)
    monkeypatch.setattr(module, 'call', lambda *_args, **_kwargs: subprocess.CompletedProcess([], 0, '', ''))
    result = module.preflight(deadline=time.monotonic() + 10)
    assert result == {'display': ':x', 'xauthority': '/tmp/x'}
    assert called == ['session']


@pytest.mark.parametrize(('missing', 'expected_error'), [
    ('candidate', 'candidate_unavailable'),
    ('launcher', 'candidate_launcher_unavailable'),
])
def test_preflight_rejects_missing_fix6_artifact_before_resource_checks(
        tmp_path, monkeypatch, missing, expected_error):
    candidate = tmp_path / 'deepstream-app'
    launcher = tmp_path / 'live_launcher.py'
    candidate.write_bytes(b'candidate')
    launcher.write_bytes(b'launcher')
    monkeypatch.setattr(module, 'CANDIDATE', candidate)
    monkeypatch.setattr(module, 'CANDIDATE_LAUNCHER', launcher)
    monkeypatch.setattr(module, 'EXPECTED', module.hashlib.sha256(candidate.read_bytes()).hexdigest())
    monkeypatch.setattr(module, 'CANDIDATE_LAUNCHER_EXPECTED',
                        module.hashlib.sha256(launcher.read_bytes()).hexdigest())
    candidate.unlink() if missing == 'candidate' else launcher.unlink()
    resource_checks = []
    monkeypatch.setattr(module, 'session', lambda *_: resource_checks.append('session'))
    with pytest.raises(RuntimeError, match=expected_error):
        module.preflight(deadline=time.monotonic() + 5)
    assert resource_checks == []


def test_preflight_rejects_modified_candidate_launcher_before_resources(tmp_path, monkeypatch):
    candidate = tmp_path / 'deepstream-app'
    launcher = tmp_path / 'live_launcher.py'
    candidate.write_bytes(b'candidate')
    launcher.write_bytes(b'modified launcher')
    monkeypatch.setattr(module, 'CANDIDATE', candidate)
    monkeypatch.setattr(module, 'CANDIDATE_LAUNCHER', launcher)
    monkeypatch.setattr(module, 'EXPECTED', module.hashlib.sha256(candidate.read_bytes()).hexdigest())
    monkeypatch.setattr(module, 'CANDIDATE_LAUNCHER_EXPECTED', '0' * 64)
    resource_checks = []
    monkeypatch.setattr(module, 'session', lambda *_: resource_checks.append('session'))
    with pytest.raises(RuntimeError, match='candidate_launcher_hash_mismatch'):
        module.preflight(deadline=time.monotonic() + 5)
    assert resource_checks == []


def test_preflight_rejects_modified_viewer_before_resources(tmp_path, monkeypatch):
    candidate = tmp_path / 'deepstream-app'
    launcher = tmp_path / 'live_launcher.py'
    candidate.write_bytes(b'modified viewer')
    launcher.write_bytes(b'pinned launcher')
    monkeypatch.setattr(module, 'CANDIDATE', candidate)
    monkeypatch.setattr(module, 'CANDIDATE_LAUNCHER', launcher)
    monkeypatch.setattr(module, 'EXPECTED', '0' * 64)
    monkeypatch.setattr(module, 'CANDIDATE_LAUNCHER_EXPECTED',
                        module.hashlib.sha256(launcher.read_bytes()).hexdigest())
    resource_checks = []
    monkeypatch.setattr(module, 'session', lambda *_: resource_checks.append('session'))
    with pytest.raises(RuntimeError, match='candidate_hash_mismatch'):
        module.preflight(deadline=time.monotonic() + 5)
    assert resource_checks == []


def test_preflight_rejects_unpinned_runtime_image_before_resources(tmp_path, monkeypatch):
    project = tmp_path / 'project'
    project.mkdir()
    (project / 'config').mkdir()
    (project / 'config' / 'deepstream-platform.json').write_text(
        json.dumps({'image': 'nvcr.io/nvidia/deepstream:latest'}))
    candidate = tmp_path / 'deepstream-app'
    launcher = tmp_path / 'live_launcher.py'
    candidate.write_bytes(b'pinned viewer')
    launcher.write_bytes(b'pinned launcher')
    monkeypatch.setattr(module, 'ROOT', project)
    monkeypatch.setattr(module, 'CANDIDATE', candidate)
    monkeypatch.setattr(module, 'CANDIDATE_LAUNCHER', launcher)
    monkeypatch.setattr(module, 'EXPECTED', module.hashlib.sha256(candidate.read_bytes()).hexdigest())
    monkeypatch.setattr(module, 'CANDIDATE_LAUNCHER_EXPECTED',
                        module.hashlib.sha256(launcher.read_bytes()).hexdigest())
    resource_checks = []
    monkeypatch.setattr(module, 'session', lambda *_: resource_checks.append('session'))
    with pytest.raises(RuntimeError, match='runtime_image_digest_mismatch'):
        module.preflight(deadline=time.monotonic() + 5)
    assert resource_checks == []


def test_direct_script_imports_project_with_pythonpath_unset():
    env = os.environ.copy()
    env.pop('PYTHONPATH', None)
    result = subprocess.run([str(ROOT / '.runtime/full-stack-venv/bin/python'), '-B',
                             str(HELPER), 'import-check'], cwd=ROOT, env=env,
                            capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
    assert 'PROJECT_IMPORTS_OK' in result.stdout


def test_transient_worker_imports_project_with_explicit_pythonpath():
    unit = 'ai-surveillance-18m-import-' + secrets.token_hex(4)
    env = os.environ.copy()
    env.pop('PYTHONPATH', None)
    result = subprocess.run([
        'systemd-run', '--user', '--pipe', '--wait', '--collect', f'--unit={unit}',
        '--property=Type=exec', '--property=Restart=no',
        '--property=WorkingDirectory=' + str(ROOT),
        '--setenv=PYTHONPATH=' + str(ROOT),
        str(ROOT / '.runtime/full-stack-venv/bin/python'), '-B', str(HELPER), 'import-check',
    ], cwd=ROOT, env=env, capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr
    assert 'PROJECT_IMPORTS_OK' in result.stdout


def test_total_deadline_includes_stop_reserve():
    assert module.TOTAL == 1500
    assert module.PRE + module.STOP <= module.TOTAL
    assert module.TOTAL - module.PRE - module.STOP >= 15
    text = HELPER.read_text()
    assert '"--property=Restart=no"' in text
    assert '"--property=KillMode=mixed"' in text
    assert 'RuntimeMaxSec={remaining}s' in text
    assert 'TimeoutStopSec={contract.shutdown_reserve_seconds:g}s' in text
    assert module.validation_contract().shutdown_reserve_seconds == module.STOP == 90
    assert module.STOP_COMMAND_TIMEOUT + module.STOP_CLEANUP_MARGIN < module.STOP
    assert module.STOP_COMMAND_TIMEOUT + max(1, module.STOP - module.STOP_COMMAND_TIMEOUT - module.STOP_CLEANUP_MARGIN) <= module.STOP


def test_health_helper_uses_one_typed_200_contract():
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            body = b'{"status":"ok","ml_accessible":true}'
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        def log_message(self, *_args):
            pass

    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        result = module.health(server.server_port, timeout=1)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=1)
    assert isinstance(result, module.HealthResult)
    assert result.healthy
    assert result.status == 200
    assert result.body['ml_accessible'] is True


def test_health_helper_retains_http_failure_response():
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            body = b'{"status":"unavailable"}'
            self.send_response(503)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        def log_message(self, *_args):
            pass

    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        result = module.health(server.server_port, timeout=1)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=1)
    assert result.status == 503
    assert result.body == {'status': 'unavailable'}
    assert not result.healthy


def test_health_helper_reports_timeout():
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            time.sleep(0.2)
            try:
                self.send_response(200)
                self.end_headers()
            except (BrokenPipeError, ConnectionResetError):
                pass
        def log_message(self, *_args):
            pass

    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        result = module.health(server.server_port, timeout=0.03)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=1)
    assert result.status is None
    assert result.error == 'network_timeout'
    assert not result.healthy


def test_health_helper_rejects_malformed_health_json():
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            body = b'<html>not health json</html>'
            self.send_response(200)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        def log_message(self, *_args):
            pass

    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        result = module.health(server.server_port, timeout=1)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=1)
    assert result.status == 200
    assert result.body is None
    assert result.error == 'malformed_json'
    assert not result.healthy


def test_preflight_failure_creates_no_report_unit_or_camera_child(tmp_path, monkeypatch):
    monkeypatch.setattr(module, 'RUNTIME', tmp_path / 'runtime')
    calls = []
    def fail_preflight():
        raise RuntimeError('api_or_ml_health_unavailable')
    def forbidden_call(*args, **kwargs):
        calls.append(args)
        raise AssertionError('systemd must not be called after failed preflight')
    with pytest.raises(RuntimeError, match='api_or_ml_health_unavailable'):
        module.start_run(preflight_fn=fail_preflight, call_fn=forbidden_call)
    assert calls == []
    assert not module.RUNTIME.exists()


def test_transient_command_explicitly_sets_project_pythonpath(tmp_path, monkeypatch):
    monkeypatch.setattr(module, 'RUNTIME', tmp_path / 'runtime')
    calls = []
    def fake_call(args, timeout=8):
        calls.append((list(args), timeout))
        if args[0] == 'systemd-run':
            return subprocess.CompletedProcess(args, 0, '', '')
        return subprocess.CompletedProcess(args, 0, 'active\n', '')
    report = module.start_run(preflight_fn=lambda: {'display': ':fixture', 'xauthority': '/tmp/xauth'},
                              call_fn=fake_call)
    unit_command = calls[0][0]
    assert '--setenv=PYTHONPATH=' + str(ROOT) in unit_command
    assert report.exists()


def test_worker_manual_stop_is_not_validation_pass(tmp_path, monkeypatch):
    run_dir, report = _fake_run(tmp_path, monkeypatch)
    child_script = tmp_path / ('graceful_fake_launcher_' + secrets.token_hex(3) + '.py')
    ready_path = tmp_path / ('fake_launcher_ready_' + secrets.token_hex(3))
    child_script.write_text(
        'import pathlib,signal,sys,time\n'
        'signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))\n'
        f'pathlib.Path({str(ready_path)!r}).write_text("ready")\n'
        'while True: time.sleep(.05)\n')
    command = [sys.executable, str(child_script)]
    stop_event = threading.Event()
    monkeypatch.setattr(module, 'gpu_snapshot', lambda: {'utilization_percent': 1})
    monkeypatch.setattr(module, 'host_snapshot', lambda: {'cpu_percent': 1})
    def sampled_health(port):
        result = _good_health(port)
        if port == 8001:
            deadline = time.monotonic() + 2
            while not ready_path.exists() and time.monotonic() < deadline:
                time.sleep(0.005)
            assert ready_path.exists(), 'fake launcher did not finish its signal setup'
            stop_event.set()
        return result
    child_envs = []
    def launch_child(cmd, **kwargs):
        child_envs.append(kwargs['env'])
        return subprocess.Popen(cmd, **kwargs)
    result = module.worker(
        'fixture', preflight_fn=lambda: {'display': ':fixture', 'xauthority': '/tmp/fake'},
        command_factory=lambda: command, child_factory=launch_child, health_fn=sampled_health,
        session_fn=lambda: (True, ':fixture', '/tmp/fake'),
        cleanup_fn=lambda pid, rc: {'launcher_reaped': rc is not None,
                                    'owned_container_absent': True,
                                    'camera_source_locks_free': True,
                                    'preview_ipc_clear': True,
                                    'telemetry_ipc_clear': True},
        poll_interval=0.01, sample_interval=0.05, stop_event=stop_event)
    rows = _rows(report)
    final = rows[-1]
    assert result == 1
    assert any(row['type'] == 'pipeline_started' for row in rows)
    assert any(row['type'] == 'health' and row['api_http'] == 200 and row['ml_http'] == 200 for row in rows)
    assert final['reason'] == 'manual_or_systemd_stop'
    assert final['launcher_exit_code'] == 0
    assert final['cleanup_ok'] is True
    assert final['success'] is False
    assert child_envs and str(ROOT) in child_envs[0]['PYTHONPATH'].split(os.pathsep)
    assert (run_dir / 'launcher.log').exists()
    assert report.stat().st_mode & 0o777 == 0o600


def test_worker_preflight_failure_spawns_zero_launcher_children(tmp_path, monkeypatch):
    _run_dir, report = _fake_run(tmp_path, monkeypatch)
    spawned = []
    def child_factory(*args, **kwargs):
        spawned.append(args)
        raise AssertionError('camera launcher must not be spawned')
    result = module.worker(
        'fixture', preflight_fn=lambda: (_ for _ in ()).throw(RuntimeError('x11 unavailable')),
        child_factory=child_factory, cleanup_fn=lambda *_: {'no_owned_child': True})
    rows = _rows(report)
    assert result == 1
    assert spawned == []
    assert rows[-1]['reason'] == 'worker_exception'
    assert rows[-1]['exception_category'] == 'RuntimeError'
    assert rows[-1]['cleanup_ok'] is True
    assert rows[-1]['success'] is False


def test_worker_exception_after_spawn_stops_reaps_and_preserves_exit_code(tmp_path, monkeypatch):
    _run_dir, report = _fake_run(tmp_path, monkeypatch)
    command = _fake_child(tmp_path, graceful=False)
    monkeypatch.setattr(module, 'gpu_snapshot', lambda: None)
    monkeypatch.setattr(module, 'host_snapshot', lambda: None)
    def broken_health(_port):
        raise ValueError('synthetic health sampler fault')
    def checks(pid, rc):
        return {'launcher_reaped': rc is not None and not Path(f'/proc/{pid}').exists(),
                'owned_container_absent': True, 'camera_source_locks_free': True,
                'preview_ipc_clear': True, 'telemetry_ipc_clear': True}
    result = module.worker(
        'fixture', preflight_fn=lambda: {'display': ':fixture', 'xauthority': '/tmp/fake'},
        command_factory=lambda: command, health_fn=broken_health,
        session_fn=lambda: (True, ':fixture', '/tmp/fake'), cleanup_fn=checks,
        poll_interval=0.01, install_signal_handlers=False)
    rows = _rows(report)
    final = rows[-1]
    assert result == 1
    assert any(row['type'] == 'pipeline_started' for row in rows)
    assert any(row['type'] == 'worker_exception' and row['category'] == 'ValueError' for row in rows)
    assert final['reason'] == 'worker_exception'
    assert final['exception_category'] == 'ValueError'
    assert final['launcher_exit_code'] == -signal.SIGTERM
    assert final['stop_method'] == 'exact_popen_child_sigterm'
    assert final['cleanup_ok'] is True
    assert final['success'] is False


def test_monitor_child_nonzero_exit_is_failed_and_preserved(tmp_path, monkeypatch):
    _run_dir, report = _fake_run(tmp_path, monkeypatch)
    command = _fake_child(tmp_path, exit_code=23)
    result = module.worker(
        'fixture', preflight_fn=lambda: {'display': ':fixture', 'xauthority': '/tmp/fake'},
        command_factory=lambda: command, health_fn=_good_health,
        session_fn=lambda: (True, ':fixture', '/tmp/fake'),
        cleanup_fn=lambda pid, rc: {'launcher_reaped': rc == 23, 'owned_container_absent': True},
        poll_interval=0.01, sample_interval=0.02, install_signal_handlers=False)
    final = _rows(report)[-1]
    assert result == 1
    assert final['reason'] == 'launcher_failure'
    assert final['termination_source'] == 'launcher_nonzero_exit'
    assert final['launcher_exit_code'] == 23
    assert final['success'] is False




def test_planned_native_observation_boundary_and_budget(tmp_path):
    timeline = module.NativeTimeline(tmp_path / "unused.log")

    required = module.REQUIRED_NATIVE_OBSERVATION_SECONDS
    assert required == 1080
    assert module.PRE >= (
        required + 2 * module.PREFLIGHT_BUDGET + 120 + 15
    )
    assert module.TOTAL >= module.PRE + module.STOP + 15

    start = 1_000_000_000_000
    playing = start + 1_000_000_000

    # Missing native markers: fail closed.
    assert not timeline.planned_observation_complete(
        playing + required * 1_000_000_000
    )

    timeline.native_start_ns = start
    timeline.playing_ns = playing

    assert not timeline.planned_observation_complete(
        playing + required * 1_000_000_000 - 1
    )

    assert timeline.planned_observation_complete(
        playing + required * 1_000_000_000
    )

    # Invalid marker ordering: fail closed.
    timeline.native_start_ns = playing + 1
    assert not timeline.planned_observation_complete(
        playing + required * 1_000_000_000
    )


def test_native_observation_must_reach_required_duration(tmp_path):
    timeline = module.NativeTimeline(tmp_path / "missing.log")
    begin = 1_000_000_000_000
    required = module.REQUIRED_NATIVE_OBSERVATION_SECONDS

    timeline.playing_ns = begin

    # No shutdown marker: cannot establish valid observation.
    assert timeline.native_observation_seconds() is None
    assert timeline.observation_met(required) is False

    # One second short must fail.
    timeline.shutdown_requested_ns = begin + (required - 1) * 1_000_000_000
    assert timeline.observation_met(required) is False

    # Exact threshold qualifies.
    timeline.shutdown_requested_ns = begin + required * 1_000_000_000
    assert timeline.observation_met(required) is True

    # Invalid timestamp ordering must fail closed.
    timeline.shutdown_requested_ns = begin - 1
    assert timeline.native_observation_seconds() is None
    assert timeline.observation_met(required) is False


def test_native_timeline_records_playing_800_null_and_distinct_exit_codes(tmp_path):
    log = tmp_path / 'launcher.log'
    start_ns = 1_000_000_000_000
    exit_ns = start_ns + 801_250_000_000
    log.write_text('\n'.join([
        f'SIX_PIPELINE {{"status":"starting","monotonic_ns":{start_ns}}}',
        f'SIX_PIPELINE {{"status":"playing","monotonic_ns":{start_ns + 1_000_000_000}}}',
        f'SIX_PIPELINE {{"status":"playing","monotonic_ns":{start_ns + 800_500_000_000}}}',
        'LIVE WINDOW COMPLETE; using reserved shutdown budget.',
        'DOCKER_SIGNAL event=stop_request_started signal=SIGINT monotonic_ns=1800000000000',
        'SIX_SHUTDOWN event=sigint_received signal=2',
        'SIX_SHUTDOWN event=pipeline_null_observed set_result=1 query_result=1 current_state=NULL pending_state=VOID_PENDING',
        f'SIX_SHUTDOWN event=process_exit_initiated code=0 monotonic_ns={exit_ns}',
        'DOCKER_RUN_EXIT code=0',
        'DOCKER_STATE {"Status":"exited","Running":false,"OOMKilled":false,"ExitCode":0,"Dead":false}',
        'CLEANUP_PREDICATES {"cleanup_ok":true}',
    ]) + '\n')
    timeline = module.NativeTimeline(log)
    events = timeline.poll()
    names = [event['milestone'] for event in events]
    assert names == [
        'native_viewer_started', 'viewer_reached_playing',
        'native_800_second_boundary_crossed', 'shutdown_initiated',
        'native_sigint_received', 'graceful_null_state_verified',
        'native_process_exit_initiated', 'docker_run_exited',
        'container_exited', 'exact_owned_cleanup_verified',
    ]
    assert timeline.null_state_completed is True
    assert timeline.native_pipeline_uptime_seconds() == 801.25
    assert timeline.docker_run_exit_code == 0
    assert timeline.container_exit_code == 0
    assert timeline.cleanup_ok is True
    assert timeline.final_reason(0, None) == ('deadline', 'planned_live_window_completion')
    early = module.NativeTimeline(tmp_path / 'no_planned_end.log')
    assert early.final_reason(0, None) == ('monitor_exit', 'zero_exit_before_planned_completion')


def test_terminal_output_summary_proves_complete_ordered_delivery(tmp_path):
    log = tmp_path / 'launcher.log'
    summary = {
        'enqueued_records': 12, 'delivered_records': 9, 'queued_records': 2,
        'in_flight': {'record_id': 10, 'stage': 'flush'},
        'dropped_records': 0, 'dropped_mandatory_records': 0,
        'ambiguous_records': 0, 'overflow_events': 0,
        'writer_errors': 0, 'writer_stall_events': 0,
        'failure_code': None,
        'terminal_marker': {
            'name': 'OUTPUT_FORWARDING_SUMMARY',
            'ordered_after_all_accepted_records': True,
            'counts_exclude_terminal_marker': True,
        },
    }
    log.write_text('OUTPUT_FORWARDING_SUMMARY ' + json.dumps(summary) + '\n')
    timeline = module.NativeTimeline(log)
    timeline.poll()
    assert timeline.output_forwarding_summary_received is True
    assert timeline.output_forwarding_evidence_complete is True
    assert timeline.output_forwarding_summary['terminal_marker'][
        'ordered_after_all_accepted_records'] is True

    summary['dropped_mandatory_records'] = 1
    log.write_text('OUTPUT_FORWARDING_SUMMARY ' + json.dumps(summary) + '\n')
    failed = module.NativeTimeline(log)
    failed.poll()
    assert failed.output_forwarding_summary_received is True
    assert failed.output_forwarding_evidence_complete is False


def test_parent_log_reader_records_receipt_and_parse_timing(tmp_path):
    log = tmp_path / 'launcher.log'
    log.write_text('SIX_PIPELINE {"status":"starting","monotonic_ns":123}\n')
    timeline = module.NativeTimeline(log)
    timeline.poll()
    with log.open('a') as stream:
        stream.write('SIX_PIPELINE {"status":"playing","monotonic_ns":456}\n')
    timeline.poll()
    stats = timeline.reader_snapshot()
    assert stats['polls'] == 2
    assert stats['bytes_read'] > 0
    assert stats['complete_lines_parsed'] == 2
    assert stats['last_nonempty_read_monotonic_ns'] is not None
    assert stats['max_gap_between_nonempty_reads_ns'] >= 0
    assert stats['max_poll_duration_ns'] >= stats['max_parse_duration_ns']


def test_private_failure_sidecar_classifies_delivery_stall(tmp_path, monkeypatch):
    project = tmp_path / 'project'
    runtime = project / '.runtime'
    runtime.mkdir(parents=True, mode=0o700)
    monkeypatch.setattr(module, 'ROOT', project)
    pid = 424242
    path = runtime / f'six-live-failure-{time.time_ns()}-{pid}.json'
    path.write_text(json.dumps({
        'failure_stage': 'telemetry_output_delivery',
        'failure': 'RuntimeError: DELIVERY_FAILURE:writer_stall',
        'source_stall_diagnostics': {'output_forwarding': {
            'failure_code': 'DELIVERY_FAILURE:writer_stall',
            'writer_stall_events': 1,
            'max_writer_stall_duration_ns': 10_000_000_000,
            'in_flight': {'stage': 'write', 'age_ns': 10_000_000_000},
        }},
    }))
    os.chmod(path, 0o600)
    timeline = module.NativeTimeline(runtime / 'launcher.log')
    recovered = timeline.recover_child_failure_diagnostic(pid, time.time_ns() - 2_000_000_000)
    assert recovered == str(path.resolve())
    assert timeline.failure_stage == 'telemetry_output_delivery'
    assert timeline.output_forwarding_at_stop['failure_code'] == \
        'DELIVERY_FAILURE:writer_stall'
    assert timeline.output_forwarding_at_stop['in_flight']['stage'] == 'write'
    assert timeline.final_reason(2, None) == \
        ('telemetry_delivery_failure', 'launcher_nonzero_exit')


def test_slow_report_fsync_is_measured_without_claiming_fast_persistence(
        tmp_path, monkeypatch):
    class VirtualClock:
        value = 1_000_000_000

        def now(self):
            return self.value

        def advance(self, amount):
            self.value += amount

    clock = VirtualClock()
    real_fsync = os.fsync
    monkeypatch.setattr(module.time, 'monotonic_ns', clock.now)
    monkeypatch.setattr(module.os, 'fsync',
                        lambda fd: (clock.advance(3_000_000_000), real_fsync(fd))[1])
    monkeypatch.setattr(module, '_report_io_stats', {
        'calls': 0, 'succeeded': 0, 'failed': 0,
        'max_total_duration_ns': 0, 'max_write_flush_duration_ns': 0,
        'max_fsync_duration_ns': 0, 'last_start_monotonic_ns': None,
        'last_complete_monotonic_ns': None, 'last_error_type': None,
    })
    report = tmp_path / 'monitor.jsonl'
    report.touch(mode=0o600)
    module.put(report, {'type': 'synthetic', 'value': 'bounded'})
    metrics = module.report_persistence_snapshot()
    assert metrics['calls'] == metrics['succeeded'] == 1
    assert metrics['max_fsync_duration_ns'] == 3_000_000_000
    assert metrics['max_total_duration_ns'] >= metrics['max_fsync_duration_ns']
    assert json.loads(report.read_text())['value'] == 'bounded'


def test_null_state_requires_a_successful_native_state_query(tmp_path):
    log = tmp_path / 'launcher.log'
    log.write_text('SIX_SHUTDOWN event=pipeline_null_observed set_result=0 query_result=0 '
                   'current_state=PLAYING pending_state=NULL\n')
    timeline = module.NativeTimeline(log)
    events = timeline.poll()
    assert timeline.null_state_completed is False
    assert [event['milestone'] for event in events] == ['null_state_marker_incomplete']


def test_exit_124_is_preserved_as_abnormal_even_if_cleanup_succeeds(tmp_path):
    log = tmp_path / 'launcher.log'
    log.write_text('DOCKER_RUN_EXIT code=124\n'
                   'DOCKER_STATE {"Status":"exited","Running":false,"OOMKilled":false,'
                   '"ExitCode":124,"Dead":false}\n'
                   'CLEANUP_PREDICATES {"cleanup_ok":true}\n')
    timeline = module.NativeTimeline(log)
    timeline.poll()
    assert timeline.docker_run_exit_code == 124
    assert timeline.container_exit_code == 124
    assert timeline.cleanup_ok is True
    assert timeline.final_reason(124, None) == ('launcher_failure', 'launcher_nonzero_exit')


def test_failure_source_summary_uses_last_pre_shutdown_sample_only():
    timeline = module.NativeTimeline(Path('/unused'))
    timeline.shutdown_requested_ns = 1_000
    def message(sid, event, decode, tracker):
        sample = {'source_id': sid, 'camera_id': f'CAM-{sid + 1:02d}',
                  'monotonic_ns': event, 'stages': [
                      {'count': decode, 'last_ns': event}, {}, {},
                      {'count': tracker, 'last_ns': event}]}
        return 'SIX_PROGRESS ' + json.dumps(sample)
    summary = timeline._summarize_source_progress([
        message(0, 900, 10, 10), message(0, 1_000, 10, 10),
        message(0, 1_100, 20, 20),  # After stop request: must not mask the stall.
        message(1, 900, 10, 10), message(1, 1_000, 20, 20),
    ])
    by_id = {row['source_id']: row for row in summary}
    assert by_id[0]['decode_delta_since_previous_sample'] == 0
    assert by_id[0]['tracker_delta_since_previous_sample'] == 0
    assert by_id[1]['decode_delta_since_previous_sample'] == 10
    assert by_id[1]['tracker_delta_since_previous_sample'] == 10
    assert by_id[0]['event_monotonic_ns'] == 1_000


def test_rtsp_report_retains_bounded_upstream_progress_without_fabricating_values(
        tmp_path, monkeypatch):
    project = tmp_path / 'project'
    runtime = project / '.runtime' / 'six-live-rtsp-pause-reports'
    runtime.mkdir(parents=True)
    monkeypatch.setattr(module, 'ROOT', project)
    now = time.monotonic_ns()

    def stage(generation, buffers, last_ns, *, attached=True, valid=True):
        return {'probe_attached': attached, 'valid': valid,
                'source_generation': generation, 'buffers': buffers,
                'last_progress_monotonic_ns': last_ns}

    def sample(sid, generation, receipt_ns, native_ns, rtp, compressed):
        return {'source_id': sid, 'camera_id': f'CAM-{sid + 1:02d}',
                'source_generation': generation,
                'native_monotonic_ns': native_ns,
                'host_receipt_monotonic_ns': receipt_ns,
                'upstream_diagnostics': {'enabled': True,
                    'sample_monotonic_ns': native_ns,
                    'stages': {'rtp_pad': rtp, 'compressed_pre_decode': compressed}}}

    records = [
        sample(0, 0, now - 2_000_000_000, 100_000_000_000,
               stage(0, 10, 99_000_000_000), stage(0, 8, 99_500_000_000)),
        sample(0, 1, now - 1_000_000_000, 101_000_000_000,
               stage(1, 0, None), stage(1, 5, 100_500_000_000)),
        sample(1, 2, now - 1_000_000_000, 101_000_000_000,
               stage(1, 17, 100_900_000_000), stage(1, 7, 100_900_000_000)),
        sample(3, 0, now - 1_000_000_000, 101_000_000_000,
               stage(0, None, None, attached=False, valid=False),
               stage(0, None, None, attached=False, valid=False)),
        sample(4, 0, now - 20_000_000_000, 81_000_000_000,
               stage(0, 10, 80_000_000_000), stage(0, 10, 80_000_000_000)),
        sample(5, 0, now - 100_000_000, 102_000_000_000,
               stage(0, 22, 101_900_000_000), stage(0, 22, 101_900_000_000)),
    ]
    report = runtime / 'report.json'
    report.write_text(json.dumps({
        'report_type': 'six_live_rtsp_pause_suppression',
        'diagnostics': {
            'source_progress_messages': [],
            'source_stall_diagnostics': {
                'enabled': True, 'upstream_progress_enabled': True,
                'progress_samples': records, 'progress_samples_observed': 12,
                    'progress_samples_dropped': 7,
                    'events': [{'event': 'source_reconnecting', 'source_id': 0,
                        'source_generation': 1, 'severity': None, 'condition': None,
                        'native_monotonic_ns': 100_500_000_000,
                        'host_receipt_monotonic_ns': now - 1_000_000_000}],
                    'events_observed': 1, 'events_dropped': 0,
            },
        },
    }))
    os.chmod(report, 0o600)
    timeline = module.NativeTimeline(tmp_path / 'launcher.log')
    timeline.shutdown_requested_ns = 101_000_000_000
    timeline._consume(f'SIX LIVE RTSP SHUTDOWN REPORT: {report}', now)

    assert timeline.upstream_progress_enabled is True
    assert timeline.upstream_progress_samples_observed == 12
    assert timeline.upstream_progress_samples_dropped == 7
    assert timeline.upstream_source_events_observed == 1
    assert timeline.upstream_source_events_dropped == 0
    assert timeline.upstream_source_events[0]['camera_id'] == 'CAM-01'
    assert timeline.upstream_source_events[0]['source_generation'] == 1
    assert timeline.upstream_diagnostics_report_path == str(report.resolve())
    rows = {row['source_id']: row for row in timeline.upstream_progress_at_stop}
    camera0 = rows[0]
    assert camera0['source_generation'] == 1
    assert camera0['stages']['rtp_pad']['valid'] is True
    assert camera0['stages']['rtp_pad']['buffers'] == 0
    assert camera0['stages']['rtp_pad']['status'] == 'zero_progress_observed'
    assert camera0['stages']['rtp_pad']['delta_same_generation'] is None
    assert camera0['stages']['compressed_pre_decode']['delta_same_generation'] is None
    assert rows[1]['stages']['compressed_pre_decode']['valid'] is False
    assert rows[1]['stages']['compressed_pre_decode']['buffers'] is None
    assert rows[2]['status'] == 'missing'
    assert rows[3]['stages']['rtp_pad']['status'] == 'missing_probe'
    assert rows[4]['status'] == 'stale_sample'
    assert rows[4]['stages']['rtp_pad']['buffers'] == 10
    assert rows[5]['status'] == 'missing'  # Post-shutdown samples cannot mask the stop state.


def test_upstream_counters_cannot_establish_source_readiness():
    from services.gpu.runtime.live_health import SourceFpsMonitor

    monitor = SourceFpsMonitor(min_fps=5.0, max_age_sec=15.0, min_consecutive=2)
    for sid in range(6):
        for sequence in (1, 2):
            event_ns = 1_000_000_000 + sequence * 1_000_000_000
            sample = {
                'source_id': sid, 'camera_id': f'CAM-{sid + 1:02d}',
                'source_generation': 0, 'monotonic_ns': event_ns,
                'fatal_metadata': False,
                # Decode and tracker counts remain unchanged while upstream
                # diagnostics advance; the readiness guard must remain false.
                'stages': [
                    {'count': 10, 'last_ns': 1_500_000_000}, {}, {},
                    {'count': 10, 'last_ns': 1_500_000_000},
                ],
                'upstream_diagnostics': {
                    'enabled': True, 'sample_monotonic_ns': event_ns,
                    'rtp_pad': {'probe_attached': True, 'valid': True,
                                'source_generation': 0, 'buffers': 100 + sequence,
                                'last_progress_monotonic_ns': event_ns},
                    'compressed_pre_decode': {'probe_attached': True, 'valid': True,
                                'source_generation': 0, 'buffers': 90 + sequence,
                                'last_progress_monotonic_ns': event_ns},
                },
            }
            assert monitor.ingest('SIX_PROGRESS ' + json.dumps(sample), now=10 + sequence)
    snapshot = monitor.snapshot(now=13)
    assert snapshot['ready'] is False
    assert snapshot['source_progress_mode'] == 'native_decode_and_tracker_counters'
    assert all(fps == 0.0 for stages in snapshot['camera_stage_fps'].values()
               for fps in stages.values())


def test_failure_report_upstream_samples_and_old_records_are_compatible(tmp_path, monkeypatch):
    project = tmp_path / 'project'
    runtime = project / '.runtime'
    runtime.mkdir(parents=True)
    monkeypatch.setattr(module, 'ROOT', project)
    sample = {
        'source_id': 0, 'camera_id': 'CAM-01', 'source_generation': 0,
        'native_monotonic_ns': 500, 'host_receipt_monotonic_ns': time.monotonic_ns(),
        'upstream_diagnostics': {'enabled': True, 'sample_monotonic_ns': 500,
            'stages': {
                'rtp_pad': {'probe_attached': True, 'valid': True,
                            'source_generation': 0, 'buffers': 0,
                            'last_progress_monotonic_ns': None},
                'compressed_pre_decode': {'probe_attached': False, 'valid': False,
                            'source_generation': None, 'buffers': None,
                            'last_progress_monotonic_ns': None},
            }},
    }
    path = runtime / 'failure.json'
    path.write_text(json.dumps({
        'failure_stage': 'source_readiness', 'failure': 'guard failed',
        'source_progress_messages': [],
        'source_stall_diagnostics': {
            'enabled': True, 'upstream_progress_enabled': True,
            'progress_samples': [sample], 'progress_samples_observed': 1,
            'progress_samples_dropped': 0,
        },
    }))
    os.chmod(path, 0o600)
    timeline = module.NativeTimeline(tmp_path / 'launcher.log')
    timeline._failure_details(str(path))
    assert timeline.failure_stage == 'source_readiness'
    assert timeline.upstream_progress_at_stop[0]['stages']['rtp_pad']['buffers'] == 0
    assert timeline.upstream_progress_at_stop[0]['stages']['compressed_pre_decode']['status'] == 'missing_probe'
    assert timeline.source_progress_at_stop == []

    # An older failure report has raw SIX_PROGRESS but no upstream envelope.
    old = module.NativeTimeline(tmp_path / 'old.log')
    old._capture_progress_diagnostics({'source_progress_messages': [
        'SIX_PROGRESS ' + json.dumps({'source_id': 0, 'camera_id': 'CAM-01',
            'monotonic_ns': 100, 'stages': [{'count': 1}, {}, {}, {'count': 1}]})
    ]}, str(path))
    assert old.source_progress_at_stop[0]['decode_count'] == 1
    assert old.upstream_progress_at_stop is None


@pytest.mark.parametrize('acceptance_mode', ['18M', 'SHORT_LIVE_300S'])
def test_worker_passes_isolated_fix6_command_and_project_root_to_fake_child(
        tmp_path, monkeypatch, acceptance_mode):
    _run_dir, report = _fake_run(tmp_path, monkeypatch)
    if acceptance_mode == 'SHORT_LIVE_300S':
        report.unlink()
        report = _run_dir / 'monitor_short_live_300s.jsonl'
        report.touch(mode=0o600)
        state_path = _run_dir / 'state.json'
        state = json.loads(state_path.read_text())
        state.update({
            'report': str(report),
            'acceptance_mode': acceptance_mode,
            'native_observation_target_seconds': 300,
            'camera_wall_sequence_path': str(_run_dir / 'camera-wall-sequence.jsonl'),
        })
        state_path.write_text(json.dumps(state))
        os.chmod(state_path, 0o600)
        monkeypatch.setattr(module, '_qt_presentation_evidence',
                            lambda _path, _dir: {
                                'verdict': 'PASS', 'verified_fullscreen_camera_ids': [
                                    'CAM-01', 'CAM-02', 'CAM-03', 'CAM-04', 'CAM-05', 'CAM-06'],
                                'grid_capture_verified': True,
                                'source_frame_identity': 'NOT_OBSERVED_MOSAIC_V4'})
    child = tmp_path / 'capture_fix6_launcher_args.py'
    marker = tmp_path / 'captured.json'
    child.write_text(
        'import json, pathlib, signal, sys, time\n'
        f'marker = pathlib.Path({str(marker)!r})\n'
        'marker.write_text(json.dumps({"env": {k: __import__("os").environ.get(k) '
        'for k in ("SIX_LIVE_PROJECT_ROOT", "PYTHONPATH", '
        '"V11_UI_FULLSCREEN_SEQUENCE_OUTPUT", '
        '"SIX_LIVE_SUPPRESS_SHUTDOWN_PAUSE")}, "args": sys.argv[2:]}))\n'
        'def mark(status):\n'
        ' print("SIX_PIPELINE " + json.dumps({"status": status, '
        '"monotonic_ns": time.monotonic_ns()}), flush=True)\n'
        'signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))\n'
        'mark("starting")\nmark("playing")\n'
        'while True: time.sleep(.02)\n')
    intended = module.launcher_cmd()
    fake_command = [sys.executable, str(child), str(marker), *intended[3:]]
    captured_env = {}
    original_popen = subprocess.Popen

    def child_factory(cmd, **kwargs):
        captured_env.update(kwargs['env'])
        fake_child = original_popen(cmd, **kwargs)
        ready_deadline = time.monotonic() + 5.0
        while (not marker.exists() and fake_child.poll() is None
               and time.monotonic() < ready_deadline):
            time.sleep(.005)
        if not marker.exists():
            if fake_child.poll() is None:
                fake_child.terminate()
                try:
                    fake_child.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    fake_child.kill()
                    fake_child.wait(timeout=1.0)
            raise AssertionError("fake launcher child did not reach its ready marker")
        return fake_child

    stop_event = threading.Event()
    monkeypatch.setattr(module, 'gpu_snapshot', lambda: None)
    monkeypatch.setattr(module, 'host_snapshot', lambda: None)
    monkeypatch.setattr(module, 'stop_owned',
                        lambda _report, _reason, owned, _identity:
                        (owned.send_signal(signal.SIGTERM) or module.StopResult(0, 'fake_owned_child')))

    def health(port, timeout=3):
        del timeout
        deadline = time.monotonic() + 2
        while not marker.exists() and time.monotonic() < deadline:
            time.sleep(.005)
        if port == 8001:
            stop_event.set()
        return _good_health(port)

    result = module.worker(
        'fixture', preflight_fn=lambda: {'display': ':fixture', 'xauthority': '/tmp/fake'},
        child_factory=child_factory, command_factory=lambda: fake_command,
        health_fn=health, session_fn=lambda: (True, ':fixture', '/tmp/fake'),
        cleanup_fn=lambda _pid, rc: {'launcher_reaped': rc == 0},
        poll_interval=.005, sample_interval=.02, stop_event=stop_event,
        install_signal_handlers=False)

    captured = json.loads(marker.read_text())
    args = captured['args']
    assert result == 1  # A manual stop remains non-PASS.
    assert captured['env']['SIX_LIVE_PROJECT_ROOT'] == str(module.ROOT)
    assert str(module.ROOT) in captured['env']['PYTHONPATH'].split(os.pathsep)
    assert captured['env']['SIX_LIVE_SUPPRESS_SHUTDOWN_PAUSE'] == '1'
    assert captured['env']['V11_UI_FULLSCREEN_SEQUENCE_OUTPUT'] == str(
        _run_dir / 'camera-wall-sequence.jsonl')
    assert '--upstream-progress-diagnostics' in args
    assert '--source-stall-diagnostics' in args
    assert '--verify-fullscreen' in args
    assert [args[index + 1] for index, value in enumerate(args[:-1])
            if value == '--fullscreen-camera'] == [
                'CAM-01', 'CAM-02', 'CAM-03', 'CAM-04', 'CAM-05', 'CAM-06']
    assert '--mosaic-viewer-binary' in args
    assert args[args.index('--mosaic-viewer-binary') + 1] == str(module.CANDIDATE)
    final = _rows(report)[-1]
    assert final['reason'] == 'manual_or_systemd_stop'
    assert final['success'] is False
    assert final['acceptance_mode'] == acceptance_mode
    if acceptance_mode == 'SHORT_LIVE_300S':
        assert final['result_label'] == 'SHORT_LIVE_300S_FAIL'
        assert final['native_validation_success'] is False


def test_health_records_use_native_monotonic_elapsed_seconds(tmp_path, monkeypatch):
    _run_dir, report = _fake_run(tmp_path, monkeypatch)
    native_child = tmp_path / 'fake_native_launcher.py'
    ready_path = tmp_path / 'native_marker_ready'
    native_child.write_text(
        'import json,pathlib,signal,sys,time\n'
        'print("SIX_PIPELINE " + json.dumps({"status":"starting", "monotonic_ns":time.monotonic_ns()}), flush=True)\n'
        'print("SIX_PIPELINE " + json.dumps({"status":"playing", "monotonic_ns":time.monotonic_ns()}), flush=True)\n'
        f'pathlib.Path({str(ready_path)!r}).write_text("ready")\n'
        'signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))\n'
        'while True: time.sleep(.02)\n')
    stop_event = threading.Event()
    monkeypatch.setattr(module, 'gpu_snapshot', lambda: None)
    monkeypatch.setattr(module, 'host_snapshot', lambda: None)
    def sampled_health(port):
        deadline = time.monotonic() + 1
        while not ready_path.exists() and time.monotonic() < deadline:
            time.sleep(.002)
        if port == 8001:
            stop_event.set()
        return _good_health(port)
    result = module.worker(
        'fixture', preflight_fn=lambda: {'display': ':fixture', 'xauthority': '/tmp/fake'},
        command_factory=lambda: [sys.executable, str(native_child)], health_fn=sampled_health,
        session_fn=lambda: (True, ':fixture', '/tmp/fake'),
        cleanup_fn=lambda _pid, rc: {'launcher_reaped': rc == 0},
        poll_interval=.01, sample_interval=.02, stop_event=stop_event)
    rows = _rows(report)
    health = next(row for row in rows if row.get('type') == 'health')
    assert result == 1, rows
    assert health['elapsed_clock'] == 'CLOCK_MONOTONIC'
    assert isinstance(health['elapsed_seconds'], float)
    assert health['elapsed_seconds'] >= 0
    assert isinstance(health['native_viewer_elapsed_seconds'], float)
    assert health['native_viewer_elapsed_seconds'] >= 0
    final = rows[-1]
    assert final['native_viewer_started_monotonic_ns'] is not None
    assert final['reason'] == 'manual_or_systemd_stop'
    assert final['success'] is False
    assert final['cleanup_ok'] is True


def test_nonzero_launcher_failure_diagnostic_is_not_misclassified_as_monitor_exit(tmp_path, monkeypatch):
    _run_dir, report = _fake_run(tmp_path, monkeypatch)
    private_runtime = tmp_path / 'project' / '.runtime'
    private_runtime.mkdir(parents=True)
    monkeypatch.setattr(module, 'ROOT', tmp_path / 'project')
    diagnostic = private_runtime / 'failure.json'
    diagnostic.write_text(json.dumps({
        'failure_stage': 'observation_window',
        'failure': 'RuntimeError: one or more DeepStream source FPS streams stalled or became unmeasurable',
        'exit_status': {'container_state_before_cleanup': {'Status': 'exited', 'Running': False,
                                                            'ExitCode': 0, 'OOMKilled': False}},
    }))
    os.chmod(diagnostic, 0o600)
    child = tmp_path / 'fake_failure_launcher.py'
    child.write_text(
        'import json,time\n'
        'start=time.monotonic_ns()\n'
        'print("SIX_PIPELINE " + json.dumps({"status":"starting", "monotonic_ns":start}), flush=True)\n'
        'print("SIX_PIPELINE " + json.dumps({"status":"playing", "monotonic_ns":start+1_000_000_000}), flush=True)\n'
        'print("DOCKER_SIGNAL event=stop_request_started signal=SIGINT monotonic_ns=" + str(start+2_000_000_000), flush=True)\n'
        'print("SIX_SHUTDOWN event=pipeline_null_observed set_result=1 query_result=1 current_state=NULL pending_state=VOID_PENDING", flush=True)\n'
        'print("SIX_SHUTDOWN event=process_exit_initiated code=0 monotonic_ns=" + str(start+3_000_000_000), flush=True)\n'
        'print("DOCKER_RUN_EXIT code=0", flush=True)\n'
        'print("DOCKER_STATE {\\"Status\\":\\"exited\\",\\"Running\\":false,\\"OOMKilled\\":false,\\"ExitCode\\":0,\\"Dead\\":false}", flush=True)\n'
        'print("CLEANUP_PREDICATES {\\"cleanup_ok\\":true}", flush=True)\n'
        f'print("LIVE FAILURE DIAGNOSTICS: {diagnostic}", flush=True)\n'
        'raise SystemExit(2)\n')
    monkeypatch.setattr(module, 'gpu_snapshot', lambda: None)
    monkeypatch.setattr(module, 'host_snapshot', lambda: None)
    result = module.worker(
        'fixture', preflight_fn=lambda: {'display': ':fixture', 'xauthority': '/tmp/fake'},
        command_factory=lambda: [sys.executable, str(child)], health_fn=_good_health,
        session_fn=lambda: (True, ':fixture', '/tmp/fake'),
        cleanup_fn=lambda _pid, _rc: {'launcher_reaped': True, 'owned_container_absent': True},
        poll_interval=.01, sample_interval=60, install_signal_handlers=False)
    final = _rows(report)[-1]
    assert result == 1
    assert final['reason'] == 'source_progress_failure'
    assert final['termination_source'] == 'launcher_nonzero_exit'
    assert final['launcher_exit_code'] == 2
    assert final['docker_run_exit_code'] == 0
    assert final['container_exit_code'] == 0
    assert final['null_state_completed'] is True
    assert final['launcher_failure_stage'] == 'observation_window'
    assert 'source FPS streams stalled' in final['launcher_failure']
    assert final['native_pipeline_uptime_seconds'] == 3.0
    assert final['crossed_800_seconds'] is False
    assert final['cleanup_ok'] is True
    assert final['success'] is False


def test_owned_container_matching_is_exact_and_does_not_include_other_runs():
    names = ('ai-surveillance-six-live-123-abcdef123456',
             'ai-surveillance-six-live-123-abcdef123456-extra',
             'ai-surveillance-six-live-124-abcdef123456',
             'unrelated-deepstream')
    assert module._owned_container_names(123, names) == (names[0],)
    assert module._owned_container_names(999, names) == ()


def test_partial_jsonl_is_skipped_and_fallback_remains_failed(tmp_path, monkeypatch):
    run_dir, report = _fake_run(tmp_path, monkeypatch)
    with report.open('a') as stream:
        stream.write('{"type":"partial')
    state_path = run_dir / 'state.json'
    state = json.loads(state_path.read_text())
    state['child_identity'] = None
    state_path.write_text(json.dumps(state))
    monkeypatch.setattr(module, '_cleanup_checks', lambda *_: {'should_not_be_called': True})
    result = module.poststop('fixture')
    rows = _rows(report)
    assert result != 0
    assert any(row['type'] == 'final' and row['reason'] == 'supervisor_exit_fallback'
               and row['success'] is False and row['cleanup_ok'] is False for row in rows)


def test_start_rejects_duplicate_from_preflight_before_systemd(tmp_path, monkeypatch):
    monkeypatch.setattr(module, 'RUNTIME', tmp_path / 'runtime')
    calls = []
    def duplicate():
        raise RuntimeError('diagnostic_unit_already_active')
    with pytest.raises(RuntimeError, match='diagnostic_unit_already_active'):
        module.start_run(preflight_fn=duplicate,
                         call_fn=lambda *args, **kwargs: calls.append(args))
    assert calls == []
    assert not module.RUNTIME.exists()


def test_exact_existing_six_camera_container_blocks_preflight(monkeypatch):
    _bypass_candidate_pins_for_unit(monkeypatch)
    monkeypatch.setattr(module, 'session', lambda timeout=5: (True, ':fixture', '/tmp/xauth'))
    monkeypatch.setattr(module, '_container_names', lambda timeout=7: ('ai-surveillance-six-live-88-abcdef123456',))
    monkeypatch.setattr(module, 'gpu_snapshot', lambda timeout=5: {'vram_free_mib': 9000})
    monkeypatch.setattr(module, '_camera_locks_free', lambda: True)
    monkeypatch.setattr(module, '_monitor_lock_clear', lambda: True)
    monkeypatch.setattr(module, '_ipc_clear', lambda: {'preview_slot': True, 'telemetry_lock': True})
    monkeypatch.setattr(module, '_rtsp_rows', lambda timeout=4: ())
    monkeypatch.setattr(module, 'health', _good_health)
    monkeypatch.setattr(module, '_active_unit', lambda: pytest.fail('unit check must not run before orphan check'))
    with pytest.raises(RuntimeError, match='existing_orphan_six_camera_container'):
        module.preflight()


def test_health_preflight_precedes_duplicate_owner_check(monkeypatch):
    _bypass_candidate_pins_for_unit(monkeypatch)
    observed = []
    monkeypatch.setattr(module, 'session', lambda timeout=5: (observed.append('x11') or True, ':fixture', '/tmp/xauth'))
    monkeypatch.setattr(module, '_container_names', lambda timeout=7: (observed.append('docker') or ()))
    monkeypatch.setattr(module, 'gpu_snapshot', lambda timeout=5: (observed.append('gpu') or {'vram_free_mib': 9000}))
    monkeypatch.setattr(module, '_camera_locks_free', lambda: (observed.append('camera_locks') or True))
    monkeypatch.setattr(module, '_monitor_lock_clear', lambda: (observed.append('owner_lock') or True))
    monkeypatch.setattr(module, '_ipc_clear', lambda: (observed.append('ipc') or {'preview_slot': True}))
    monkeypatch.setattr(module, '_rtsp_rows', lambda timeout=4: (observed.append('rtsp') or ()))
    def health(port, timeout=3):
        observed.append(f'health_{port}')
        return _good_health(port)
    monkeypatch.setattr(module, 'health', health)
    monkeypatch.setattr(module, '_active_unit', lambda timeout=4: (observed.append('unit') or False))
    monkeypatch.setattr(module, 'call', lambda args, timeout=8: subprocess.CompletedProcess(args, 0, '', ''))
    module.preflight()
    assert observed.index('health_8100') < observed.index('owner_lock') < observed.index('unit')


def test_real_transient_unit_rejects_duplicate_name_and_is_stopped():
    unit = 'ai-surveillance-18m-duplicate-' + secrets.token_hex(4)
    first = subprocess.run(['systemd-run', '--user', '--collect', f'--unit={unit}',
                            '--property=Type=exec', '--property=Restart=no',
                            '/usr/bin/sleep', '30'], capture_output=True, text=True, timeout=10)
    assert first.returncode == 0, first.stderr
    try:
        duplicate = subprocess.run(['systemd-run', '--user', '--collect', f'--unit={unit}',
                                    '--property=Type=exec', '--property=Restart=no',
                                    '/usr/bin/sleep', '30'], capture_output=True, text=True, timeout=10)
        assert duplicate.returncode != 0
    finally:
        stopped = subprocess.run(['systemctl', '--user', 'stop', unit],
                                 capture_output=True, text=True, timeout=8)
        assert stopped.returncode == 0, stopped.stderr


def test_real_transient_service_runtime_deadline_and_cleanup(tmp_path):
    unit = 'ai-surveillance-18m-fixture-' + secrets.token_hex(4)
    run = subprocess.run(['systemd-run', '--user', '--collect', f'--unit={unit}',
                          '--property=Type=exec', '--property=Restart=no', '--property=KillMode=mixed',
                          '--property=RuntimeMaxSec=2s', '--property=TimeoutStopSec=2s',
                          '/usr/bin/sleep', '30'], capture_output=True, text=True, timeout=10)
    assert run.returncode == 0, run.stderr
    (tmp_path / 'systemd-run.txt').write_text(run.stdout)
    deadline = time.monotonic() + 8
    state = 'active'
    props = {}
    while time.monotonic() < deadline:
        result = subprocess.run(['systemctl', '--user', 'show', unit,
                                 '--property=ActiveState', '--property=Result', '--property=MainPID'],
                                capture_output=True, text=True, timeout=4)
        assert result.returncode == 0
        (tmp_path / 'systemd-status.txt').write_text(result.stdout)
        props = dict(line.split('=', 1) for line in result.stdout.splitlines() if '=' in line)
        state = props.get('ActiveState')
        if state == 'inactive':
            break
        time.sleep(.1)
    assert state == 'inactive', result.stdout
    assert props.get('MainPID') in ('0', '')
    (tmp_path / 'systemd-result.txt').write_text(props.get('Result', ''))


def test_real_transient_service_manual_stop_and_abnormal_exit(tmp_path):
    unit = 'ai-surveillance-18m-manual-' + secrets.token_hex(4)
    start = subprocess.run(['systemd-run', '--user', '--collect', f'--unit={unit}',
                            '--property=Type=exec', '--property=Restart=no', '--property=KillMode=mixed',
                            '--property=TimeoutStopSec=3s', '/usr/bin/sleep', '30'],
                           capture_output=True, text=True, timeout=10)
    assert start.returncode == 0, start.stderr
    time.sleep(.2)
    stopped = subprocess.run(['systemctl', '--user', 'stop', unit], capture_output=True,
                             text=True, timeout=8)
    assert stopped.returncode == 0, stopped.stderr
    state = subprocess.run(['systemctl', '--user', 'show', unit,
                             '--property=ActiveState', '--value'], capture_output=True,
                            text=True, timeout=5)
    assert state.stdout.strip() == 'inactive'
    (tmp_path / 'manual-stop.txt').write_text(state.stdout)

    failed_unit = 'ai-surveillance-18m-crash-' + secrets.token_hex(4)
    bad = subprocess.run(['systemd-run', '--user', '--wait', '--collect', f'--unit={failed_unit}',
                          '--property=Type=exec', '--property=Restart=no', '/bin/sh', '-c', 'exit 42'],
                         capture_output=True, text=True, timeout=10)
    assert bad.returncode == 42, f'expected child exit 42, got {bad.returncode}: {bad.stderr} {bad.stdout}'
    st = subprocess.run(['systemctl', '--user', 'is-active', failed_unit],
                        capture_output=True, text=True, timeout=4)
    assert st.returncode != 0
    (tmp_path / 'abnormal-result.txt').write_text(f'exit={bad.returncode}; unit={st.stdout.strip()}')


@pytest.mark.parametrize(('acceptance_mode', 'qt_verdict', 'summary_present',
                          'cleanup_verified', 'expected_success', 'expected_label'), [
    ('18M', 'NOT_OBSERVED', True, True, True, '18M_PASS'),
    ('SHORT_LIVE_300S', 'PASS', True, True, True, 'SHORT_LIVE_300S_PASS'),
    ('SHORT_LIVE_300S', 'NOT_OBSERVED', True, True, False,
     'SHORT_LIVE_300S_NOT_OBSERVED'),
    ('SHORT_LIVE_300S', 'PASS', False, True, False, 'SHORT_LIVE_300S_FAIL'),
    ('SHORT_LIVE_300S', 'PASS', True, False, False, 'SHORT_LIVE_300S_FAIL'),
])
def test_planned_observation_full_shutdown_integration(
        tmp_path, monkeypatch, acceptance_mode, qt_verdict, summary_present,
        cleanup_verified, expected_success, expected_label):
    """Exercise native PLAYING timing, cleanup, summary and per-mode acceptance."""
    run_dir, report = _fake_run(tmp_path, monkeypatch)
    is_short = acceptance_mode == 'SHORT_LIVE_300S'
    if is_short:
        report.unlink()
        report = run_dir / 'monitor_short_live_300s.jsonl'
        report.touch(mode=0o600)
        sequence_path = run_dir / 'camera-wall-sequence.jsonl'
        state_path = run_dir / 'state.json'
        state = json.loads(state_path.read_text())
        state.update({
            'report': str(report),
            'acceptance_mode': 'SHORT_LIVE_300S',
            'native_observation_target_seconds': 300,
            'camera_wall_sequence_path': str(sequence_path),
        })
        state_path.write_text(json.dumps(state))
        os.chmod(state_path, 0o600)
    else:
        # Accelerate the default contract only in this CPU fixture.
        monkeypatch.setattr(module, 'REQUIRED_NATIVE_OBSERVATION_SECONDS', 0.3)
    monkeypatch.setattr(module, "gpu_snapshot", lambda: None)
    monkeypatch.setattr(module, "host_snapshot", lambda: None)
    monkeypatch.setattr(module, '_qt_presentation_evidence',
                        lambda _path, _run_dir: {
                            'verdict': qt_verdict,
                            'verified_fullscreen_camera_ids': [],
                            'grid_capture_verified': False,
                            'source_frame_identity': 'NOT_OBSERVED_MOSAIC_V4',
                        })

    child = tmp_path / "fake_planned_launcher.py"
    native_offset = 302_000_000_000 if is_short else 1_000_000_000
    summary_line = (
        "    print('OUTPUT_FORWARDING_SUMMARY ' + json.dumps({"
        "'enqueued_records': 0, 'delivered_records': 0, 'queued_records': 0, "
        "'in_flight': None, 'dropped_records': 0, "
        "'dropped_mandatory_records': 0, 'ambiguous_records': 0, "
        "'overflow_events': 0, 'writer_errors': 0, 'writer_stall_events': 0, "
        "'failure_code': None, 'terminal_marker': {"
        "'name':'OUTPUT_FORWARDING_SUMMARY', "
        "'ordered_after_all_accepted_records': True, "
        "'counts_exclude_terminal_marker': True}}), flush=True)\n"
        if summary_present else "")
    child.write_text(
        "import json, signal, sys, time\n"
        "def mark(status, monotonic_ns=None):\n"
        "    stamp = time.monotonic_ns() if monotonic_ns is None else monotonic_ns\n"
        "    print('SIX_PIPELINE ' + json.dumps({"
        "'status': status, 'monotonic_ns': stamp"
        "}), flush=True)\n"
        "def stop(*_):\n"
        "    print('DOCKER_SIGNAL event=stop_request_started "
        "signal=SIGTERM monotonic_ns=%d' % time.monotonic_ns(), "
        "flush=True)\n"
        "    print('SIX_SHUTDOWN event=pipeline_null_observed "
        "set_result=1 query_result=1 current_state=NULL "
        "pending_state=VOID_PENDING', flush=True)\n"
        "    mark('stopped')\n"
        "    print('SIX_SHUTDOWN event=process_exit_initiated "
        "code=0 monotonic_ns=%d' % time.monotonic_ns(), flush=True)\n"
        "    print('DOCKER_RUN_EXIT code=0', flush=True)\n"
        "    print('DOCKER_STATE {\"Status\":\"exited\","
        "\"Running\":false,\"OOMKilled\":false,"
        "\"ExitCode\":0,\"Dead\":false}', flush=True)\n"
        "    print('CLEANUP_PREDICATES {\"cleanup_ok\":true}', "
        "flush=True)\n"
        + summary_line
        + "    sys.exit(0)\n"
        "signal.signal(signal.SIGTERM, stop)\n"
        f"base = time.monotonic_ns() - {native_offset}\n"
        "mark('starting', base)\n"
        "mark('playing', base + 1_000_000_000)\n"
        "while True: time.sleep(.01)\n"
    )

    def ready_child_factory(argv, **kwargs):
        # Popen can return before this synthetic interpreter has replaced the
        # fork child with Python. Wait for a bounded child-owned marker before
        # the worker performs its real /proc argv and start-time identity check.
        process = subprocess.Popen(argv, **kwargs)
        marker_deadline = time.monotonic() + 2.0
        log_path = run_dir / "launcher.log"
        while time.monotonic() < marker_deadline:
            if process.poll() is not None:
                raise RuntimeError("synthetic_launcher_exited_before_ready_marker")
            try:
                if "SIX_PIPELINE " in log_path.read_text(encoding="utf-8"):
                    return process
            except FileNotFoundError:
                pass
            time.sleep(0.005)
        process.terminate()
        process.wait(timeout=2)
        raise RuntimeError("synthetic_launcher_ready_marker_timeout")

    result = module.worker(
        "fixture",
        preflight_fn=lambda: {
            "display": ":fixture",
            "xauthority": "/tmp/fake",
        },
        command_factory=lambda: [sys.executable, str(child)],
        child_factory=ready_child_factory,
        health_fn=_good_health,
        session_fn=lambda: (True, ":fixture", "/tmp/fake"),
        cleanup_fn=lambda pid, rc: {
            "launcher_reaped": rc == 0,
            "owned_container_absent": cleanup_verified,
        },
        poll_interval=0.01,
        sample_interval=0.1,
        install_signal_handlers=False,
    )

    rows = _rows(report)
    final = rows[-1]

    assert result == (0 if expected_success else 1), final
    if summary_present:
        assert final["reason"] == "deadline"
        assert final["termination_source"] == "planned_native_observation_completed"
    else:
        assert final["reason"] == "telemetry_delivery_evidence_missing"
        assert final["termination_source"] == "missing_or_incomplete_terminal_output_summary"
    assert final["native_observation_met"] is True
    assert final["native_observation_seconds"] >= (300 if is_short else 0.3)
    assert final["null_state_completed"] is True
    assert final["launcher_exit_code"] == 0
    assert final["cleanup_ok"] is cleanup_verified
    assert final["acceptance_mode"] == acceptance_mode
    assert final["result_label"] == expected_label
    assert final["native_validation_success"] is (summary_present and cleanup_verified)
    assert final["qt_presentation_verdict"] == qt_verdict
    assert final["success"] is expected_success
