"""CPU-only soak lifecycle verification. Never opens RTSP or GPU."""
import importlib.util
import io
import json
import os
import pathlib
import subprocess
import time
from types import SimpleNamespace

import pytest

FILE = pathlib.Path(__file__).resolve().parents[1] / 'scripts/six_camera_live/soak_13h.py'
spec = importlib.util.spec_from_file_location('soak_13h_review', FILE)
soak = importlib.util.module_from_spec(spec)
spec.loader.exec_module(soak)


def test_daily_monitor_and_viewer_hash_pins_match_local_files():
    assert soak.digest(soak.MONITOR) == soak.MONITOR_HASH
    if not soak.VIEWER.is_file():
        pytest.skip('Pinned native viewer is not restored in this checkout')
    assert soak.digest(soak.VIEWER) == soak.VIEWER_HASH


@pytest.fixture
def env(tmp_path, monkeypatch):
    root = tmp_path / 'root'
    root.mkdir()
    runtime = root / '.runtime/six-camera-soak'
    runtime.mkdir(parents=True)
    monitor = root / 'scripts/six_camera_live/monitor.sh'
    monitor.parent.mkdir(parents=True)
    monitor.write_text('#!/bin/sh\nexit 0\n')
    viewer = root / 'viewer'
    viewer.write_text('test viewer')
    monkeypatch.setattr(soak, 'ROOT', root)
    monkeypatch.setattr(soak, 'RUNTIME', runtime)
    monkeypatch.setattr(soak, 'STATE', runtime / 'active.json')
    monkeypatch.setattr(soak, 'LOCK', runtime / 'control.lock')
    monkeypatch.setattr(soak, 'MONITOR', monitor)
    monkeypatch.setattr(soak, 'VIEWER', viewer)
    monkeypatch.setattr(soak, 'MONITOR_HASH', soak.digest(monitor))
    monkeypatch.setattr(soak, 'VIEWER_HASH', soak.digest(viewer))
    return root, runtime, monitor


def test_state_roundtrip_and_private_mode(env):
    soak.save_state({'run_id': 'test', 'state': 'starting'})
    assert soak.load_state()['run_id'] == 'test'
    assert soak.STATE.stat().st_mode & 0o777 == 0o600


def test_first_append_creates_report(env):
    report = soak.RUNTIME / 'first.jsonl'
    soak.append(report, {'type': 'start'})
    assert soak.records(report) == [{'type': 'start'}]


def test_truncated_jsonl_tail_survives(env):
    report = soak.RUNTIME / 'report.jsonl'
    soak.append(report, {'type': 'ok'})
    with report.open('ab') as f:
        f.write(b'{"type":"incomplete"')
    assert soak.records(report) == [{'type': 'ok'}]


def test_report_size_enforced(env, monkeypatch):
    report = soak.RUNTIME / 'limit.jsonl'
    monkeypatch.setattr(soak, 'REPORT_MAX_BYTES', 3)
    with pytest.raises(RuntimeError, match='size limit'):
        soak.append(report, {'long': True})


def test_ram_stats_are_numeric():
    info = soak.host_stats()
    assert info is not None
    assert info['ram_total_mib'] > 0


def test_disk_and_fd_safety_helpers():
    assert soak.disk_free_bytes() is None or soak.disk_free_bytes() > 0
    assert soak.fd_count(os.getpid()) is not None


def test_report_records_resource_growth_fields(env, monkeypatch):
    monkeypatch.setattr(soak, 'health', lambda url: (200, {
        'ml_accessible': True, 'six_camera_readiness': 'ready', 'cameras': []}))
    monkeypatch.setattr(soak, 'gpu_stats', lambda: {'vram_free_mib': 9000})
    monkeypatch.setattr(soak, 'host_stats', lambda: {'ram_available_mib': 1})
    monkeypatch.setattr(soak, 'disk_free_bytes', lambda: soak.MIN_FREE_BYTES + 1)
    monkeypatch.setattr(soak, 'fd_count', lambda pid: 20)
    data = {'monitor_pid': os.getpid(), 'monitor_fd_baseline': 10}
    row = soak.sample(data, 8.0)
    assert row['disk_free_bytes'] == soak.MIN_FREE_BYTES + 1
    assert row['monitor_fd_growth'] == 10


def test_process_identity():
    assert soak.proc_ticks(os.getpid()) is not None
    assert soak.proc_ticks(-1) is None


def test_owner_missing_lock_is_not_verified(env):
    state = {'monitor_pid': os.getpid(), 'monitor_ticks': soak.proc_ticks(os.getpid())}
    assert soak.owner_from_launcher(state) is None


def test_owner_bad_container_identity_rejected(env):
    pid = os.getpid()
    state = {'monitor_pid': pid, 'monitor_ticks': soak.proc_ticks(pid)}
    owner_path = soak.ROOT / '.runtime/six-live-preview.lock'
    owner_path.write_text(json.dumps({'mode': 'daily', 'pid': pid,
                                      'start_ticks': state['monitor_ticks'],
                                      'container_name': 'ai-surveillance-six-live-1-abcdef123456'}))
    assert soak.owner_from_launcher(state) is None


def test_owner_exact_pid_ticks_accepted(env):
    pid = os.getpid()
    state = {'monitor_pid': pid, 'monitor_ticks': soak.proc_ticks(pid)}
    owner_path = soak.ROOT / '.runtime/six-live-preview.lock'
    owner_path.write_text(json.dumps({'mode': 'daily', 'pid': pid,
                                      'start_ticks': state['monitor_ticks'],
                                      'container_name': f'ai-surveillance-six-live-{pid}-abcdef123456'}))
    assert soak.owner_from_launcher(state)['pid'] == pid


def test_docker_inspection_failure_blocks(env, monkeypatch):
    monkeypatch.setattr(soak, 'run_cmd',
                        lambda *a, **kw: SimpleNamespace(returncode=1, stdout='', stderr='denied'))
    with pytest.raises(RuntimeError, match='Docker inspection failed'):
        soak.docker_names()


def test_transient_start_arguments_and_report(env, monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(soak, 'systemd_state', lambda: 'inactive')
    monkeypatch.setattr(soak, 'preflight', lambda: (':0', '/tmp/test-Xauthority'))
    def fake_run(args, **kw):
        calls.append(args)
        return SimpleNamespace(returncode=0, stdout='Running as unit', stderr='')
    monkeypatch.setattr(soak, 'run_cmd', fake_run)
    soak.start()
    state = soak.load_state()
    assert state['state'] == 'starting'
    args = calls[0]
    assert '--property=Restart=no' in args
    runtime_values = [item for item in args if item.startswith('--property=RuntimeMaxSec=')]
    assert len(runtime_values) == 1
    runtime_max = int(runtime_values[0].rsplit('=', 1)[1][:-1])
    assert runtime_max + soak.SYSTEMD_STOP <= soak.OVERALL_LIMIT_SECONDS
    assert any('ExecStopPost=' in item and 'post-stop' in item for item in args)
    assert args[-2:] == ['run', state['run_id']]
    assert 'Report:' in capsys.readouterr().out


def test_default_start_remains_production_path(env, monkeypatch, capsys):
    calls = []
    monkeypatch.delenv('SOAK_PIPELINE', raising=False)
    monkeypatch.setattr(soak, 'systemd_state', lambda: 'inactive')
    monkeypatch.setattr(soak, 'preflight', lambda: (':0', '/tmp/test-Xauthority'))
    monkeypatch.setattr(soak, 'run_cmd', lambda args, **kw:
                        (calls.append(args) or SimpleNamespace(returncode=0,
                                                               stdout='Running as unit', stderr='')))
    soak.start()
    assert not any('fix7c' in str(arg).lower() for arg in calls[0])


def test_fix7c_parity_command_is_explicit_and_pinned():
    command = soak.parity_command()
    assert command[2] == str(soak.PARITY_LAUNCHER)
    assert '--source-stall-diagnostics' in command
    assert '--upstream-progress-diagnostics' in command
    assert str(soak.PARITY_VIEWER) in command
    assert soak.PARITY_VIEWER_HASH == '4bad12623814d7f89d1c8f57bcc10d9d811b52a24660430305fa9517fcdd5199'
    assert soak.PARITY_LAUNCHER_HASH == 'd2ddca7a892c93d69eab53740fdac5ae1334d880f939776a8d26a07dd85bc626'


def test_fix7c_stop_uses_exact_candidate_launcher():
    assert soak.stop_command({'pipeline': 'fix7c'}) == [
        soak.sys.executable, '-B', str(soak.PARITY_LAUNCHER), '--stop-monitoring']
    assert soak.stop_command({'pipeline': 'production'}) == ['bash', str(soak.MONITOR), 'stop']


def test_fix7c_uses_reviewed_six_camera_mapping():
    from src.detection.live_config import CAMERAS, CHANNELS
    assert CAMERAS == ('CAM-01', 'CAM-02', 'CAM-03', 'CAM-04', 'CAM-05', 'CAM-06')
    assert CHANNELS == (101, 201, 301, 601, 501, 401)


def test_duplicate_start_refused(env, monkeypatch):
    monkeypatch.setattr(soak, 'systemd_state', lambda: 'active')
    with pytest.raises(RuntimeError, match='already active'):
        soak.start()


def test_unresolved_orphan_state_refused(env, monkeypatch):
    soak.save_state({'run_id': 'old', 'state': 'running'})
    monkeypatch.setattr(soak, 'systemd_state', lambda: 'inactive')
    with pytest.raises(RuntimeError, match='unresolved state'):
        soak.start()


def test_stop_signals_only_supervised_unit(env, monkeypatch):
    soak.save_state({'run_id': 'one', 'state': 'running',
                     'report': str(soak.RUNTIME / 'sample.jsonl')})
    monkeypatch.setattr(soak, 'systemd_state', lambda: 'active')
    calls = []
    monkeypatch.setattr(soak, 'run_cmd',
                        lambda args, **kw: (calls.append(args) or
                                            SimpleNamespace(returncode=0, stdout='', stderr='')))
    soak.stop()
    assert calls == [['systemctl', '--user', 'stop', soak.UNIT]]


def test_supervisor_failure_fallback_preserves_failure(env, monkeypatch):
    report = soak.RUNTIME / 'report.jsonl'
    soak.append(report, {'type': 'start'})
    soak.save_state({'run_id': 'one', 'state': 'running', 'report': str(report)})
    observations = []
    monkeypatch.setattr(soak, 'cleanup',
                        lambda data, **kw: (observations.append(kw) or {'ok': True}))
    assert soak.post_stop('one') == 0
    assert observations[0]['fallback']
    assert soak.load_state()['state'] == 'failed'
    assert soak.records(report)[-1]['status'] == 'failed'


def test_clean_post_stop_is_idempotent(env, monkeypatch):
    report = soak.RUNTIME / 'report.jsonl'
    soak.append(report, {'type': 'final', 'status': 'clean'})
    soak.save_state({'run_id': 'one', 'state': 'stopped', 'report': str(report)})
    monkeypatch.setattr(soak, 'cleanup', lambda *a, **kw:
                        pytest.fail('unexpected cleanup'))
    assert soak.post_stop('one') == 0
    assert len(soak.records(report)) == 1


def test_unverified_container_is_never_force_removed(env, monkeypatch):
    pid = os.getpid()
    name = f'ai-surveillance-six-live-{pid}-abcdef123456'
    data = {'monitor_pid': pid, 'monitor_ticks': soak.proc_ticks(pid),
            'container_name': name}
    calls = []
    def fake_run(args, **kw):
        calls.append(args)
        if args[:2] == ['docker', 'ps']:
            return SimpleNamespace(returncode=0, stdout=name, stderr='')
        raise AssertionError(f'unsafe Docker action: {args}')
    monkeypatch.setattr(soak, 'run_cmd', fake_run)
    result = soak.cleanup(data, reason='test')
    assert not result['ok']
    assert result['owned_container_remaining']
    assert all(args[:2] != ['docker', 'rm'] for args in calls)


def test_total_deadline_has_cleanup_reserve():
    assert soak.PLAYING_OBSERVATION_SECONDS == 46800
    assert soak.STARTUP_ALLOWANCE_SECONDS > 0
    assert soak.OVERALL_LIMIT_SECONDS == (soak.PLAYING_OBSERVATION_SECONDS +
                                          soak.STARTUP_ALLOWANCE_SECONDS + soak.SYSTEMD_STOP)
    assert soak.SYSTEMD_RUNTIME + soak.SYSTEMD_STOP < soak.LIMIT
    assert soak.SAMPLE_SECONDS == 60


def test_deadline_contract_preserves_full_playing_target():
    contract = soak.deadline_contract(100.0, 200.0, 37.5)
    assert contract['playing_target_seconds'] == 46800
    assert contract['startup_deadline_mono'] == 100.0 + soak.STARTUP_ALLOWANCE_SECONDS
    assert contract['overall_deadline_mono'] == 100.0 + soak.OVERALL_LIMIT_SECONDS
    assert contract['runtime_max_seconds'] + soak.SYSTEMD_STOP <= soak.OVERALL_LIMIT_SECONDS


def test_deadline_contract_fails_closed_after_slow_startup():
    with pytest.raises(RuntimeError, match='runtime reserve'):
        soak.deadline_contract(0.0, 0.0, soak.OVERALL_LIMIT_SECONDS)


def test_playing_marker_is_strict_and_credential_free(tmp_path):
    log = tmp_path / 'launcher.log'
    log.write_text('SIX_PIPELINE {"status":"starting"}\n'
                   'SIX_PIPELINE {"status":"playing","monotonic_ns":123}\n')
    offset, playing, readable = soak.consume_lifecycle_markers(log, 0)
    assert offset == log.stat().st_size
    assert playing and readable
    log.write_text('SIX_PIPELINE {"status":"playing","url":"rtsp://secret"}\n')
    _, playing, _ = soak.consume_lifecycle_markers(log, offset)
    assert playing


def test_progress_parser_preserves_stage_and_generation(tmp_path):
    log = tmp_path / 'launcher.log'
    record = {'source_id': 0, 'camera_id': 'CAM-01', 'source_generation': 2,
              'monotonic_ns': 10, 'stages': [{'count': 7, 'frame': 8, 'last_ns': 9}],
              'upstream_diagnostics': {'enabled': True, 'rtp_pad': {'buffers': 3}}}
    log.write_text('SIX_PROGRESS ' + json.dumps(record) + '\n')
    offset, pending, rows, readable = soak.consume_progress_records(log, 0)
    assert readable and not pending and rows[0]['source_generation'] == 2
    compact = soak.compact_progress(rows[0])
    assert compact['stages'][0]['count'] == 7
    assert compact['upstream_diagnostics']['rtp_pad']['buffers'] == 3


def test_progress_parser_rejects_oversized_and_malformed(tmp_path):
    log = tmp_path / 'launcher.log'
    log.write_text('SIX_PROGRESS {bad}\n' + 'SIX_PROGRESS ' + ('x' * 20000) + '\n')
    _, _, rows, readable = soak.consume_progress_records(log, 0)
    assert readable and rows == []


def test_delivery_ledger_is_bounded_and_tracks_stage_timings():
    ledger = soak.DeliveryLedger(capacity=2)
    ledger.received(1.0, 6, 2.0)
    ledger.received(4.0, 6, 3.0)
    ledger.persisted(4.1, 1.0)
    ledger.persisted(4.2, 2.0)
    snapshot = ledger.snapshot()
    assert snapshot['max_receipt_gap_seconds'] == 3.0
    assert snapshot['max_parse_ms'] == 3.0
    assert snapshot['max_persist_ms'] == 2.0
    assert len(snapshot['recent_events']) == 2


def test_bounded_output_pump_preserves_six_sources_without_raw_retention():
    marker = {'status': 'playing', 'monotonic_ns': time.monotonic_ns()}
    lines = [('SIX_PIPELINE ' + json.dumps(marker) + '\n').encode()]
    for source_id in range(6):
        record = {'source_id': source_id, 'camera_id': f'CAM-{source_id + 1:02d}',
                  'source_generation': 0, 'monotonic_ns': 2_000_000_000 + source_id,
                  'fatal_metadata': False,
                  'stages': [{'count': 1, 'frame': 1, 'last_ns': 2_000_000_000 + source_id}
                             for _ in range(4)],
                  'upstream_diagnostics': {'enabled': True}}
        lines.append(('SIX_PROGRESS ' + json.dumps(record) + '\n').encode())
    pump = soak.BoundedOutputPump(io.BytesIO(b''.join(lines)))
    pump.start()
    assert pump.join(1)
    snapshot = pump.snapshot()
    assert snapshot['playing_seen']
    assert snapshot['progress_sources'] == [0, 1, 2, 3, 4, 5]
    assert snapshot['bytes_read'] > 0
    assert len(snapshot['recent_events']) <= soak.PUMP_RING_CAPACITY
    assert snapshot['stage_progress']['all_six_sources_seen']
    assert snapshot['stage_progress']['records_rejected'] == 0
    assert snapshot['playing_timestamp_source'] == 'native_monotonic_marker'
    assert snapshot['parent_read_receipt_observable']
    assert snapshot['parse_operations'] == len(lines)
    assert snapshot['read_clock_domain'] == 'CLOCK_MONOTONIC'
    assert not snapshot['child_emission_observable']


def test_output_evidence_fails_closed_without_native_playing_boundary():
    snapshot = {'parse_errors': 0, 'oversized_lines': 0, 'partial_lines': 0,
                'playing_timestamp_source': 'host_receipt_fallback',
                'progress_sources': list(range(6))}
    stages = {'complete': True, 'records_rejected': 0,
              'generation_events_dropped': 0}
    lifecycle = {'events_dropped': 0}
    assert not soak.output_pump_evidence_complete(
        snapshot, True, stage_snapshot=stages,
        lifecycle_snapshot=lifecycle, stage_violations=[])


def test_output_evidence_fails_closed_for_partial_or_dropped_records():
    snapshot = {'parse_errors': 0, 'oversized_lines': 0, 'partial_lines': 1,
                'playing_timestamp_source': 'native_monotonic_marker',
                'progress_sources': list(range(6))}
    stages = {'complete': True, 'records_rejected': 0,
              'generation_events_dropped': 0}
    lifecycle = {'events_dropped': 0}
    assert not soak.output_pump_evidence_complete(
        snapshot, True, stage_snapshot=stages,
        lifecycle_snapshot=lifecycle, stage_violations=[])
    snapshot['partial_lines'] = 0
    lifecycle['events_dropped'] = 1
    assert not soak.output_pump_evidence_complete(
        snapshot, True, stage_snapshot=stages,
        lifecycle_snapshot=lifecycle, stage_violations=[])


def _native_progress(source_id, generation, monotonic_ns, counters):
    camera_id = f'CAM-{source_id + 1:02d}'
    return {
        'source_id': source_id,
        'camera_id': camera_id,
        'source_generation': generation,
        'monotonic_ns': monotonic_ns,
        'fatal_metadata': False,
        'stages': [
            {'count': counters[index], 'last_ns': monotonic_ns if counters[index] else 0}
            for index in range(4)
        ],
    }


def test_native_stage_ledger_requires_all_four_stages_for_all_sources():
    ledger = soak.NativeStageProgressLedger()
    start_ns = 1_000_000_000
    ledger.begin_observation(start_ns)
    for source_id in range(6):
        ledger.ingest(_native_progress(source_id, 0, start_ns + 1_000_000_000, [1] * 4),
                      start_ns + 1_000_000_000)
        ledger.ingest(_native_progress(source_id, 0, start_ns + 2_000_000_000, [2] * 4),
                      start_ns + 2_000_000_000)
    snapshot = ledger.snapshot(start_ns + 2_000_000_000)
    assert snapshot['all_six_sources_seen']
    assert snapshot['all_stages_advanced_during_observation']
    assert snapshot['complete']
    assert all(set(source['stages']) == {'decode', 'mux', 'pgie', 'tracker'}
               for source in snapshot['sources'])


def test_one_frozen_source_fails_while_five_advance():
    ledger = soak.NativeStageProgressLedger()
    start_ns = 1_000_000_000
    ledger.begin_observation(start_ns)
    for source_id in range(6):
        ledger.ingest(_native_progress(source_id, 0, start_ns + 1_000_000_000, [1] * 4),
                      start_ns + 1_000_000_000)
    for source_id in range(6):
        counts = [1] * 4 if source_id == 1 else [2] * 4
        ledger.ingest(_native_progress(source_id, 0, start_ns + 5_000_000_000, counts),
                      start_ns + 5_000_000_000)
    violations = ledger.violations(start_ns + 17_000_000_001)
    assert any(row['source_id'] == 1 and row['stage'] == 'decode'
               and row['reason'] == 'stage_never_advanced' for row in violations)
    assert not ledger.snapshot(start_ns + 17_000_000_001)['complete']


def test_fresh_composite_paint_does_not_mask_one_frozen_native_source():
    start_ns = 10_000_000_000
    ledger = soak.NativeStageProgressLedger()
    ledger.begin_observation(start_ns)
    for source_id in range(6):
        ledger.ingest(_native_progress(source_id, 0, start_ns + 1_000_000_000,
                                       [1] * 4), start_ns + 1_000_000_000)
    for source_id in range(6):
        if source_id == 1:
            continue
        ledger.ingest(_native_progress(source_id, 0, start_ns + 5_000_000_000,
                                       [2] * 4), start_ns + 5_000_000_000)
    now_ns = start_ns + 5_000_000_000
    cards = _qt_cards(now_ns)
    # One advancing shared composite can be painted into all six crops; it is
    # not evidence that each crop's underlying source frame advanced.
    assert soak.qt_operational_violations(cards, _qt_heartbeat(now_ns), now_ns) == []
    assert soak.qt_source_identity_verified(cards) is False
    native_violations = ledger.violations(start_ns + 17_000_000_001)
    assert any(item['source_id'] == 1 and item.get('stage') == 'decode'
               for item in native_violations)


def test_pgie_stall_is_detected_even_when_decode_mux_and_tracker_advance():
    ledger = soak.NativeStageProgressLedger()
    start_ns = 2_000_000_000
    ledger.begin_observation(start_ns)
    for source_id in range(6):
        ledger.ingest(_native_progress(source_id, 0, start_ns + 1_000_000_000, [1] * 4),
                      start_ns + 1_000_000_000)
        counts = [2, 2, 1, 2] if source_id == 2 else [2] * 4
        ledger.ingest(_native_progress(source_id, 0, start_ns + 2_000_000_000, counts),
                      start_ns + 2_000_000_000)
    violations = ledger.violations(start_ns + 18_000_000_001)
    assert any(row['source_id'] == 2 and row['stage'] == 'pgie'
               for row in violations)


def test_source_telemetry_gap_and_counter_reset_fail_closed():
    ledger = soak.NativeStageProgressLedger()
    start_ns = 1_000_000_000
    ledger.begin_observation(start_ns)
    for source_id in range(6):
        ledger.ingest(_native_progress(source_id, 0, start_ns + 1_000_000_000, [1] * 4),
                      start_ns + 1_000_000_000)
    assert any(row['source_id'] == 4 and row['reason'] == 'source_telemetry_stale'
               for row in ledger.violations(start_ns + 17_000_000_001))
    reset = _native_progress(0, 0, start_ns + 2_000_000_000, [0] * 4)
    assert not ledger.ingest(reset, start_ns + 2_000_000_000)
    assert ledger.snapshot(start_ns + 2_000_000_000)['records_rejected'] == 1


def test_generation_transition_resets_baselines_without_cross_generation_delta():
    ledger = soak.NativeStageProgressLedger()
    start_ns = 1_000_000_000
    ledger.begin_observation(start_ns)
    ledger.ingest(_native_progress(0, 0, start_ns + 1_000_000_000, [10] * 4),
                  start_ns + 1_000_000_000)
    ledger.ingest(_native_progress(0, 0, start_ns + 2_000_000_000, [11] * 4),
                  start_ns + 2_000_000_000)
    ledger.ingest(_native_progress(0, 1, start_ns + 3_000_000_000, [0] * 4),
                  start_ns + 3_000_000_000)
    after_reconnect = ledger.snapshot(start_ns + 3_000_000_000)['sources'][0]
    assert after_reconnect['source_generation'] == 1
    assert all(stage['observation_advances'] == 1
               for stage in after_reconnect['stages'].values())
    ledger.ingest(_native_progress(0, 1, start_ns + 4_000_000_000, [1] * 4),
                  start_ns + 4_000_000_000)
    after_fresh = ledger.snapshot(start_ns + 4_000_000_000)['sources'][0]
    assert all(stage['observation_advances'] == 2
               for stage in after_fresh['stages'].values())
    stale_generation = _native_progress(0, 0, start_ns + 5_000_000_000, [2] * 4)
    assert not ledger.ingest(stale_generation, start_ns + 5_000_000_000)


def test_lifecycle_events_are_retained_and_overflow_is_visible():
    records = ['SIX_PIPELINE {"status":"playing","monotonic_ns":1000000000}\n']
    for source_id in range(6):
        row = _native_progress(source_id, 0, 2_000_000_000 + source_id, [1] * 4)
        records.append('SIX_PROGRESS ' + json.dumps(row) + '\n')
    records.append('SIX_SOURCE_STATE ' + json.dumps({
        'source_id': 1, 'camera_id': 'CAM-02', 'state': 'reconnecting',
        'source_generation': 1, 'monotonic_ns': 3_000_000_000}) + '\n')
    pump = soak.BoundedOutputPump(io.BytesIO(''.join(records).encode()), ring_capacity=1)
    pump.start()
    assert pump.join(1)
    snapshot = pump.snapshot()
    assert snapshot['source_lifecycle']['events_observed'] == 1
    assert snapshot['source_lifecycle']['reconnect_events_observed'] == 1
    assert snapshot['stage_progress']['records_rejected'] == 0
    assert snapshot['stage_progress']['generation_events_dropped'] == 0


def test_full_duration_synthetic_progress_has_stage_and_qt_interval_evidence():
    ledger = soak.NativeStageProgressLedger()
    start_ns = 10_000_000_000
    ledger.begin_observation(start_ns)
    counts = [0] * 6
    for elapsed in range(5, soak.PLAYING_OBSERVATION_SECONDS + 1, 5):
        now_ns = start_ns + elapsed * 1_000_000_000
        for source_id in range(6):
            counts[source_id] += 1
            row = _native_progress(source_id, 0, now_ns + source_id,
                                   [counts[source_id]] * 4)
            assert ledger.ingest(row, now_ns + source_id)
        if elapsed % soak.SAMPLE_SECONDS == 0:
            assert not ledger.violations(now_ns + 10_000)
    final_ns = start_ns + soak.PLAYING_OBSERVATION_SECONDS * 1_000_000_000 + 6
    summary = ledger.snapshot(final_ns)
    assert summary['complete']
    assert summary['max_native_stage_gap_seconds'] == 5.0
    assert summary['max_host_receipt_stage_gap_seconds'] == 5.0
    assert ledger.records_accepted == 6 * (soak.PLAYING_OBSERVATION_SECONDS // 5)


def test_13h_equivalent_structured_report_fits_32_mib_budget():
    ledger = soak.NativeStageProgressLedger()
    start_ns = 10_000_000_000
    ledger.begin_observation(start_ns)
    for source_id in range(6):
        ledger.ingest(_native_progress(source_id, 0, start_ns + 1_000_000_000,
                                       [10_000] * 4), start_ns + 1_000_000_000)
        ledger.ingest(_native_progress(source_id, 0, start_ns + 2_000_000_000,
                                       [10_001] * 4), start_ns + 2_000_000_000)
    stage = ledger.snapshot(start_ns + 2_000_000_000)
    # Exercise the bounded rings at capacity: full detail is written once in
    # the final record; interval records keep aggregate counts and counters.
    stage['generation_events'] = [
        {'source_id': i % 6, 'camera_id': f'CAM-{i % 6 + 1:02d}',
         'from_generation': i, 'to_generation': i + 1,
         'native_monotonic_ns': start_ns + i, 'host_receipt_monotonic_ns': start_ns + i}
        for i in range(soak.SOURCE_EVENT_RING_CAPACITY)]
    lifecycle_events = [
        {'kind': 'SIX_SOURCE_EVENT', 'event': 'reconnecting',
         'source_id': i % 6, 'camera_id': f'CAM-{i % 6 + 1:02d}',
         'source_generation': i, 'native_monotonic_ns': start_ns + i,
         'host_receipt_monotonic_ns': start_ns + i}
        for i in range(soak.SOURCE_EVENT_RING_CAPACITY)]
    full_pump = {
        'child_emission_observable': False,
        'child_emission_time_boundary': 'UNOBSERVABLE_FROM_PARENT_PIPE',
        'parent_read_started': True, 'parent_read_receipt_observable': True,
        'first_parent_read_monotonic_ns': start_ns,
        'last_parent_read_monotonic_ns': start_ns + 2_000_000_000,
        'last_parse_completed_monotonic_ns': start_ns + 2_000_000_000,
        'parse_operations': 100_000, 'max_parse_ms': 2.345,
        'read_clock_domain': 'CLOCK_MONOTONIC',
        'direct_pipe_queue_depth_observable': False,
        'bytes_read': 450_000_000, 'lines_read': 280_000,
        'progress_records': 280_000, 'parse_errors': 0,
        'oversized_lines': 0, 'partial_lines': 0,
        'raw_output_retained': False, 'evidence_loss_count': 0,
        'rotation_count': 0, 'data_gap_count': 0,
        'max_read_gap_seconds': 1.2, 'progress_sources': list(range(6)),
        'latest_progress': [_native_progress(i, 0, start_ns + 2_000_000_000,
                                             [10_001] * 4) for i in range(6)],
        'stage_progress': {**stage, 'generation_events': stage['generation_events']},
        'source_lifecycle': {'events_observed': 128, 'events_dropped': 0,
                              'reconnect_events_observed': 128,
                              'recent_events': lifecycle_events},
        'playing_seen': True, 'playing_monotonic_ns': start_ns,
        'playing_timestamp_source': 'native_monotonic_marker',
        'recent_events': [{'kind': 'progress_received', 'count': 6,
                           'receipt_monotonic': 12345.678, 'parse_ms': 1.234}
                          for _ in range(soak.PUMP_RING_CAPACITY)],
        'pump_done': False,
    }
    periodic_pump = soak.periodic_output_pump_snapshot(full_pump)
    qt = {'complete': False, 'telemetry_readable': True,
          'cards': soak.compact_qt_cards(_qt_cards(start_ns + 2_000_000_000)),
          'heartbeat_observed': True, 'heartbeat_max_gap_seconds': 61.0,
          'parser_stats': {'malformed_rows': 0, 'oversized_rows': 0,
                           'read_failures': 0},
          'rejected_records': 0,
          'source_frame_identity': soak.MOSAIC_IDENTITY_VERDICT,
          'per_camera_source_freshness': soak.MOSAIC_IDENTITY_VERDICT,
          'presentation_scope': 'qt_tile_paint_of_shared_composite',
          'source_frame_identity_verified': False, 'current_violations': []}
    interval = {
        'type': 'health', 'elapsed_seconds': 1_000,
        'native_progress': full_pump['latest_progress'],
        'native_progress_max_receipt_gap_seconds': 1.2,
        'native_stage_progress': periodic_pump['stage_progress'],
        'source_lifecycle': periodic_pump['source_lifecycle'],
        'output_pump': periodic_pump,
        'delivery': {'max_parse_ms': 2.3, 'max_persist_ms': 4.1,
                     'max_receipt_gap_seconds': 1.2,
                     'recent_events': [{'kind': 'health_persisted',
                                        'persist_started_monotonic': 1.0,
                                        'persist_completed_monotonic': 1.004,
                                        'persist_ms': 4.0}
                                       for _ in range(32)]},
        'qt_presentation': qt,
    }
    line_size = len((json.dumps(interval, separators=(',', ':')) + '\n').encode())
    # 780 one-minute observations plus hourly and one full final event snapshot.
    bytes_used = 780 * line_size + 13 * 128 + len(
        (json.dumps({'type': 'final', 'output_pump': full_pump},
                    separators=(',', ':')) + '\n').encode())
    assert bytes_used < soak.REPORT_MAX_BYTES
    assert 'generation_events' not in periodic_pump['stage_progress']
    assert 'recent_events' not in periodic_pump['source_lifecycle']
    assert len(full_pump['source_lifecycle']['recent_events']) == 128


def _qt_cards(now_ns):
    return {
        source_id: {
            'type': 'qt_card_presentation_summary',
            'camera_id': f'CAM-{source_id + 1:02d}',
            'expected_source_id': source_id,
            'ipc_identity_scope': 'composite_mosaic_v4',
            'sequence_scope': 'shared_composite_ipc_sequence',
            'paint_scope': 'qt_tile_widget_paint',
            'per_camera_source_freshness': 'NOT_OBSERVED_MOSAIC_V4',
            'source_frame_identity': 'NOT_OBSERVED_MOSAIC_V4',
            'latest_painted_sequence': 10,
            'latest_paint_monotonic_ns': now_ns,
            'latest_progress_monotonic_ns': now_ns,
            'new_painted_frames': 10,
            'duplicate_paints': 0,
            'out_of_order_sequences': 0,
            'max_paint_gap_ns': 60_000_000_000,
            'stale_intervals': 0,
            'current_stale_age_ns': 0,
            'max_stale_duration_ns': 0,
        }
        for source_id in range(6)
    }


def _qt_heartbeat(now_ns, *, max_gap_ns=50_000_000):
    return {
        'type': 'qt_ui_heartbeat', 'heartbeat_monotonic_ns': now_ns,
        'event_loop_tick_count': 120, 'max_frame_tick_gap_ns': max_gap_ns,
        'per_camera': {f'CAM-{i:02d}': {} for i in range(1, 7)},
    }


def test_qt_composite_paint_and_heartbeat_are_distinct_and_freshness_checked():
    now_ns = 100_000_000_000
    cards = _qt_cards(now_ns)
    heartbeat = _qt_heartbeat(now_ns)
    assert soak.qt_operational_violations(cards, heartbeat, now_ns) == []
    frozen = soak.qt_operational_violations(
        cards, heartbeat, now_ns + 91_000_000_000)
    assert any(item['reason'] == 'qt_card_paint_stale' for item in frozen)
    assert any(item['reason'] == 'qt_heartbeat_stale' for item in frozen)
    assert not soak.qt_source_identity_verified(cards)


def test_missing_qt_card_wrong_mapping_and_event_loop_gap_fail_closed():
    now_ns = 100_000_000_000
    cards = _qt_cards(now_ns)
    cards.pop(2)
    cards[3]['camera_id'] = 'CAM-03'
    heartbeat = _qt_heartbeat(now_ns, max_gap_ns=91_000_000_000)
    violations = soak.qt_operational_violations(cards, heartbeat, now_ns)
    assert any(item['reason'] == 'qt_card_missing' for item in violations)
    assert any(item['reason'] == 'qt_card_identity_or_paint_invalid' for item in violations)
    assert any(item['reason'] == 'qt_event_loop_gap_exceeded' for item in violations)


def test_qt_ingestion_rejects_duplicate_heartbeat_and_out_of_order_card():
    latest = {}
    heartbeat, last_ns, max_gap, rejected = soak.ingest_qt_rows(
        [_qt_cards(100)[0], _qt_heartbeat(100)], latest, None, None, 0)
    assert rejected == 0 and last_ns == 100 and max_gap == 0
    older_card = _qt_cards(99)[0]
    heartbeat, last_ns, max_gap, rejected = soak.ingest_qt_rows(
        [older_card, _qt_heartbeat(100)], latest, heartbeat, last_ns, max_gap)
    assert rejected == 2
    assert latest[0]['latest_progress_monotonic_ns'] == 100


def test_qt_ingestion_rejects_duplicate_card_sequence_and_timestamp():
    latest = {}
    row = _qt_cards(100)[0]
    _, _, _, rejected = soak.ingest_qt_rows([row], latest, None, None, 0)
    assert rejected == 0
    _, _, _, rejected = soak.ingest_qt_rows([dict(row)], latest, None, None, 0)
    assert rejected == 1
    assert latest[0]['latest_progress_monotonic_ns'] == 100


def test_qt_paint_contract_rejects_ambiguous_or_forged_identity():
    now_ns = 100_000_000_000
    cards = _qt_cards(now_ns)
    cards[1]['source_frame_identity'] = 'VERIFIED_PER_TILE'
    violations = soak.qt_operational_violations(
        cards, _qt_heartbeat(now_ns), now_ns)
    assert any(row.get('source_id') == 1 and
               row['reason'] == 'qt_card_evidence_contract_invalid'
               for row in violations)


def test_qt_per_card_paint_evidence_is_compact_and_keeps_maximum_gaps():
    cards = _qt_cards(123)[0]
    cards.update({'max_paint_gap_ns': 7, 'stale_intervals': 2,
                  'max_stale_duration_ns': 9})
    compact = soak.compact_qt_cards({0: cards})
    assert len(compact) == 6
    assert compact[0]['latest_painted_sequence'] == 10
    assert compact[0]['max_paint_gap_ns'] == 7
    assert compact[0]['stale_intervals'] == 2
    assert compact[0]['source_frame_identity'] == 'NOT_OBSERVED_MOSAIC_V4'
    assert compact[1]['observed'] is False


def test_operational_pass_does_not_claim_tile_identity_or_overlay_correctness():
    result = soak.operational_acceptance(
        pipeline='fix7c', cleanup_ok=True, launcher_exit_code=0,
        planned_completion=True, observation_complete=True,
        stage_progress_complete=True, output_evidence_complete=True,
        qt_composite_complete=True, runtime_image_verified=True)
    assert result['verdict'] == 'PASS'
    assert result['source_to_tile_correlation']['verdict'] == 'NOT_OBSERVED_MOSAIC_V4'
    assert result['detection_overlay_functionality']['verdict'] == \
        'NOT_ASSESSED_SEPARATE_FUNCTIONAL_ACCEPTANCE'


def test_candidate_source_provenance_remains_unknown_without_source_manifest():
    assert soak.binary_source_provenance_verdict(
        artifact_hash_matches=True, build_id_matches=True,
        source_manifest_matches=None) == 'UNKNOWN'


def test_candidate_source_provenance_fails_if_hash_mismatch_is_explicit():
    assert soak.binary_source_provenance_verdict(
        artifact_hash_matches=False, build_id_matches=True,
        source_manifest_matches=True) == 'FAIL'


def test_fix7c_parity_artifact_verification_fails_closed_when_changed(env, monkeypatch):
    viewer = soak.ROOT / 'viewer'
    launcher = soak.ROOT / 'launcher.py'
    viewer.write_text('candidate viewer')
    launcher.write_text('candidate launcher')
    monkeypatch.setattr(soak, 'PARITY_VIEWER', viewer)
    monkeypatch.setattr(soak, 'PARITY_LAUNCHER', launcher)
    monkeypatch.setattr(soak, 'PARITY_VIEWER_HASH', soak.digest(viewer))
    monkeypatch.setattr(soak, 'PARITY_LAUNCHER_HASH', soak.digest(launcher))
    assert soak.verify_parity_artifacts()['build_id'] == soak.PARITY_BUILD_ID
    viewer.write_text('changed candidate viewer')
    with pytest.raises(RuntimeError, match='viewer changed'):
        soak.verify_parity_artifacts()


def _fix7c_image_inspect(*, image_id=None, repo_digests=None, os_name='linux',
                         architecture='amd64', env_rows=None):
    return {
        'Id': image_id or ('sha256:' + 'a' * 64),
        'RepoDigests': [soak.PARITY_IMAGE] if repo_digests is None else repo_digests,
        'Os': os_name,
        'Architecture': architecture,
        'Config': {'Env': env_rows or ['DS_VERSION=9.1', 'CUDA_VERSION=13.2.0']},
    }


def test_fix7c_runtime_preflight_inspects_selected_digest_not_mutable_tag(env, monkeypatch):
    config = soak.ROOT / 'config/deepstream-platform.json'
    config.parent.mkdir(parents=True)
    config.write_text(json.dumps({
        'image': soak.PARITY_IMAGE,
        'image_tag': soak.PARITY_IMAGE_TAG,
        'platform': 'linux/amd64',
        'deepstream': '9.1.0',
        'cuda_runtime': '13.2',
    }))
    image_info = _fix7c_image_inspect(image_id='sha256:' + 'b' * 64)
    calls = []

    def fake_run(args, **kwargs):
        calls.append(args)
        assert args == ['docker', 'image', 'inspect', '--format={{json .}}',
                        soak.PARITY_IMAGE]
        return SimpleNamespace(returncode=0, stdout=json.dumps(image_info), stderr='')

    monkeypatch.setattr(soak, 'run_cmd', fake_run)
    result = soak.verify_parity_runtime_image()
    assert len(calls) == 1
    assert result['selected_repo_digest'] == soak.PARITY_IMAGE
    assert result['image_config_id'] == 'sha256:' + 'b' * 64
    assert result['selection_source'].startswith('platform.image')
    assert result['deepstream_version'] == '9.1'
    assert result['cuda_version'] == '13.2.0'


def test_fix7c_runtime_preflight_fails_for_wrong_repo_digest_or_platform(env, monkeypatch):
    config = soak.ROOT / 'config/deepstream-platform.json'
    config.parent.mkdir(parents=True)
    config.write_text(json.dumps({
        'image': soak.PARITY_IMAGE,
        'image_tag': soak.PARITY_IMAGE_TAG,
        'platform': 'linux/amd64', 'deepstream': '9.1.0', 'cuda_runtime': '13.2',
    }))
    wrong = _fix7c_image_inspect(repo_digests=['nvcr.io/nvidia/deepstream@sha256:' + 'c' * 64])
    monkeypatch.setattr(soak, 'run_cmd', lambda *a, **k: SimpleNamespace(
        returncode=0, stdout=json.dumps(wrong), stderr=''))
    with pytest.raises(RuntimeError, match='exact pinned repository digest'):
        soak.verify_parity_runtime_image()

    wrong_platform = _fix7c_image_inspect(os_name='windows')
    monkeypatch.setattr(soak, 'run_cmd', lambda *a, **k: SimpleNamespace(
        returncode=0, stdout=json.dumps(wrong_platform), stderr=''))
    with pytest.raises(RuntimeError, match='platform'):
        soak.verify_parity_runtime_image()


def test_fix7c_runtime_preflight_missing_image_and_manifest_drift_fail_closed(env, monkeypatch):
    config = soak.ROOT / 'config/deepstream-platform.json'
    config.parent.mkdir(parents=True)
    expected = {'image': soak.PARITY_IMAGE, 'image_tag': soak.PARITY_IMAGE_TAG,
                'platform': 'linux/amd64', 'deepstream': '9.1.0', 'cuda_runtime': '13.2'}
    config.write_text(json.dumps(expected))
    monkeypatch.setattr(soak, 'run_cmd', lambda *a, **k: SimpleNamespace(
        returncode=1, stdout='', stderr='not present locally'))
    with pytest.raises(RuntimeError, match='cannot inspect'):
        soak.verify_parity_runtime_image()

    expected['image'] = 'nvcr.io/nvidia/deepstream@sha256:' + 'd' * 64
    config.write_text(json.dumps(expected))
    with pytest.raises(RuntimeError, match='pins differ'):
        soak.verify_parity_runtime_image()


def test_fix7c_launcher_argv_uses_digest_even_if_tag_points_elsewhere(monkeypatch):
    monkeypatch.setenv('SIX_LIVE_PROJECT_ROOT', str(soak.ROOT))
    if not soak.PARITY_LAUNCHER.is_file():
        pytest.skip('Historical parity launcher is not available in a fresh checkout')
    source = soak.PARITY_LAUNCHER.read_text()
    assert 'image = platform["image"]' in source
    spec = importlib.util.spec_from_file_location('fix7o_isolated_launcher',
                                                   soak.PARITY_LAUNCHER)
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    argv = launcher._docker_args(
        soak.PARITY_IMAGE, models_root=pathlib.Path('/tmp/fix7o-models'),
        network='bridge', display=':99', xauth=pathlib.Path('/tmp/fix7o-xauth'),
        name='fix7o-argv-test', mosaic_viewer_binary=pathlib.Path('/tmp/fix7o-viewer'),
        mosaic_slot_path=pathlib.Path('/tmp/fix7o-slot'))
    assert argv.count(soak.PARITY_IMAGE) == 1
    assert soak.PARITY_IMAGE_TAG not in argv
    assert '--pull=never' in argv


def test_fix7c_viewer_and_launcher_artifact_hashes_match_pins():
    if not soak.PARITY_VIEWER.is_file() or not soak.PARITY_LAUNCHER.is_file():
        pytest.skip('Historical parity assets are not available in a fresh checkout')
    assert soak.digest(soak.PARITY_VIEWER) == soak.PARITY_VIEWER_HASH
    assert soak.digest(soak.PARITY_LAUNCHER) == soak.PARITY_LAUNCHER_HASH


@pytest.mark.parametrize('overrides', [
    {'planned_completion': False, 'observation_complete': False},
    {'cleanup_ok': False},
    {'launcher_exit_code': 2},
    {'stage_progress_complete': False},
    {'output_evidence_complete': False},
    {'qt_composite_complete': False},
])
def test_incomplete_endurance_evidence_cannot_pass(overrides):
    values = dict(pipeline='fix7c', cleanup_ok=True, launcher_exit_code=0,
                  planned_completion=True, observation_complete=True,
                  stage_progress_complete=True, output_evidence_complete=True,
                  qt_composite_complete=True, runtime_image_verified=True)
    values.update(overrides)
    assert soak.operational_acceptance(**values)['verdict'] == 'FAIL'


def test_missing_operational_telemetry_and_wrong_pipeline_are_not_verified():
    missing = soak.operational_acceptance(
        pipeline='fix7c', cleanup_ok=True, launcher_exit_code=0,
        planned_completion=True, observation_complete=True,
        stage_progress_complete=None, output_evidence_complete=None,
        qt_composite_complete=None, runtime_image_verified=None)
    assert missing['verdict'] == 'NOT_VERIFIED'
    wrong_path = soak.operational_acceptance(
        pipeline='production', cleanup_ok=True, launcher_exit_code=0,
        planned_completion=True, observation_complete=True,
        stage_progress_complete=None, output_evidence_complete=None,
        qt_composite_complete=None, runtime_image_verified=None)
    assert wrong_path['verdict'] != 'PASS'


def test_unverified_runtime_image_blocks_operational_pass():
    result = soak.operational_acceptance(
        pipeline='fix7c', cleanup_ok=True, launcher_exit_code=0,
        planned_completion=True, observation_complete=True,
        stage_progress_complete=True, output_evidence_complete=True,
        qt_composite_complete=True, runtime_image_verified=None)
    assert result['verdict'] == 'NOT_VERIFIED'
    assert result['checks']['pinned_runtime_image_verified'] == 'NOT_OBSERVED'


def test_bounded_output_pump_accounts_oversized_and_malformed_lines():
    stream = io.BytesIO(b'SIX_PROGRESS {bad}\n' + b'x' * (soak.PUMP_MAX_LINE_BYTES + 100) + b'\n')
    pump = soak.BoundedOutputPump(stream)
    pump.start()
    assert pump.join(1)
    snapshot = pump.snapshot()
    assert snapshot['parse_errors'] >= 1
    assert snapshot['oversized_lines'] == 1
    assert snapshot['progress_sources'] == []


def test_delivery_ledger_records_synthetic_writer_stall():
    ledger = soak.DeliveryLedger()
    ledger.persisted(1.0, 12000.0)
    snapshot = ledger.snapshot()
    assert snapshot['max_persist_ms'] == 12000.0


def test_status_uses_expanded_overall_budget(env, monkeypatch, capsys):
    report = soak.RUNTIME / 'budget.jsonl'
    soak.append(report, {'type': 'start'})
    soak.save_state({'run_id': 'one', 'report': str(report), 'state': 'starting',
                     'started_epoch': 100})
    monkeypatch.setattr(soak, 'systemd_state', lambda: 'active')
    monkeypatch.setattr(soak.time, 'time', lambda: 100)
    soak.status()
    out = json.loads(capsys.readouterr().out)
    assert out['remaining_seconds'] == soak.OVERALL_LIMIT_SECONDS


def test_absolute_deadline_is_enforced_before_cleanup_reserve(monkeypatch, env):
    report = soak.RUNTIME / 'deadline.jsonl'
    soak.append(report, {'type': 'start'})
    data = {
        'run_id': 'one', 'state': 'starting', 'report': str(report),
        'run_dir': str(soak.RUNTIME), 'started_epoch': 1,
        'deadline_mono': 1000.0,
        'playing_started_mono': -46800.0,
    }
    soak.save_state(data)

    class Child:
        pid = os.getpid()
        def poll(self):
            return None
        def wait(self, timeout):
            return 0

    clock = iter((0.0, 0.0))
    monkeypatch.setattr(soak.time, 'monotonic', lambda: next(clock, 100.0))
    monkeypatch.setattr(soak.subprocess, 'Popen', lambda *a, **kw: Child())
    monkeypatch.setattr(soak, 'snapshot_owner', lambda data: None)
    monkeypatch.setattr(soak, 'cleanup', lambda data, **kw: {'ok': True})
    monkeypatch.setattr(soak, 'session_ready', lambda: (True, ':0', '/tmp/xauth'))
    monkeypatch.setattr(soak, 'SAMPLE_SECONDS', 10_001)
    assert soak.supervise('one') == 1
    assert soak.records(report)[-1]['reason'] == 'automatic_deadline'


def test_completed_status_uses_finished_epoch(env, monkeypatch, capsys):
    report = soak.RUNTIME / 'finished.jsonl'
    soak.append(report, {'type': 'start'})
    soak.save_state({'run_id': 'one', 'report': str(report), 'state': 'stopped',
                     'started_epoch': 100, 'finished_epoch': 160})
    monkeypatch.setattr(soak, 'systemd_state', lambda: 'inactive')
    soak.status()
    assert json.loads(capsys.readouterr().out)['elapsed_seconds'] == 60


def test_report_reads_single_jsonl(env, capsys):
    report = soak.RUNTIME / 'report.jsonl'
    soak.append(report, {'type': 'start'})
    soak.append(report, {'type': 'health', 'ml': {'http': 200}})
    soak.save_state({'run_id': 'one', 'report': str(report), 'state': 'stopped'})
    soak.report()
    assert json.loads(capsys.readouterr().out)['records'] == 2


def test_status_flags_orphaned_unit(env, monkeypatch, capsys):
    report = soak.RUNTIME / 'report.jsonl'
    soak.append(report, {'type': 'start'})
    soak.save_state({'run_id': 'one', 'state': 'running',
                     'report': str(report), 'started_epoch': 1})
    monkeypatch.setattr(soak, 'systemd_state', lambda: 'inactive')
    soak.status()
    assert json.loads(capsys.readouterr().out)['state'] == 'UNVERIFIED_OR_ORPHANED'


def test_monitor_exit_is_failure(env, monkeypatch):
    report = soak.RUNTIME / 'r.jsonl'
    soak.append(report, {'type': 'start'})
    data = {'run_id': 'one', 'state': 'starting', 'report': str(report),
            'run_dir': str(soak.RUNTIME), 'started_epoch': 1}
    soak.save_state(data)
    class Child:
        pid = os.getpid()
        def poll(self): return 3
        def wait(self, timeout): return 3
    monkeypatch.setattr(soak.subprocess, 'Popen', lambda *a, **kw: Child())
    monkeypatch.setattr(soak, 'snapshot_owner', lambda data: None)
    monkeypatch.setattr(soak, 'cleanup', lambda data, **kw: {'ok': True})
    assert soak.supervise('one') == 1
    assert soak.records(report)[-1]['status'] == 'failed'


def test_disposable_real_systemd_user_deadline(tmp_path):
    """Requires local user manager; does not start six-camera launcher."""
    import secrets
    if not pathlib.Path('/usr/bin/systemd-run').exists():
        pytest.skip('systemd-run unavailable')
    check = subprocess.run(['systemctl', '--user', 'show-environment'], capture_output=True)
    if check.returncode:
        pytest.skip('systemd user manager unavailable in this environment')
    unit = 'soak-cpu-probe-' + secrets.token_hex(4) + '.service'
    marker = tmp_path / 'completed.txt'
    command = ['systemd-run', '--user', '--collect', '--unit=' + unit,
               '--property=Type=exec', '--property=Restart=no',
               '--property=RuntimeMaxSec=2s', '--property=TimeoutStopSec=3s',
               '--property=ExecStopPost=/usr/bin/touch ' + str(marker),
               '/usr/bin/sleep', '30']
    started = subprocess.run(command, capture_output=True, text=True, timeout=10)
    assert started.returncode == 0, started.stderr
    try:
        import time
        for _ in range(100):
            if marker.exists():
                break
            time.sleep(0.1)
        assert marker.exists(), 'real systemd deadline or ExecStopPost failed'
    finally:
        subprocess.run(['systemctl', '--user', 'stop', unit], capture_output=True, timeout=10)


def test_reaped_process_is_not_alive():
    import sys
    child = subprocess.Popen([sys.executable, '-c', 'pass'])
    ticks = soak.proc_ticks(child.pid)
    try:
        child.wait(timeout=4)
        assert soak.proc_identity_alive(child.pid, ticks) is False
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()


def test_unreaped_zombie_process_not_running():
    import sys
    import time
    child = subprocess.Popen([sys.executable, '-c', 'pass'])
    ticks = soak.proc_ticks(child.pid)
    assert ticks is not None
    try:
        observed = False
        for _ in range(200):
            try:
                state = pathlib.Path(f'/proc/{child.pid}/stat').read_text().rsplit(')', 1)[1].split()[0]
            except FileNotFoundError:
                break
            if state == 'Z':
                observed = True
                assert soak.proc_identity_alive(child.pid, ticks) is False
                break
            time.sleep(.01)
        assert observed
    finally:
        child.wait(timeout=4)
