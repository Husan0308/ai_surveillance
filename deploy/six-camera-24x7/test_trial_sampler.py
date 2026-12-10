import importlib.util
import json
import sys
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import trial_sampler as sampler
import reliability_summary as summary


def test_health_urls_follow_shared_surveillance_port_settings(monkeypatch):
    monkeypatch.setenv('API_HOST', '127.0.0.1')
    monkeypatch.setenv('ML_HOST', '127.0.0.1')
    monkeypatch.setenv('API_PORT', '18100')
    monkeypatch.setenv('ML_PORT', '18101')
    monkeypatch.delenv('ML_SERVICE_URL', raising=False)
    monkeypatch.delenv('FRONTEND_API_BASE_URL', raising=False)
    assert sampler.local_health_urls() == (
        'http://127.0.0.1:18100/health',
        'http://127.0.0.1:18101/health',
    )


def test_staged_backend_units_use_amc_safe_surveillance_ports():
    api_unit = (HERE / 'ai-surveillance-api.service').read_text()
    ml_unit = (HERE / 'ai-surveillance-ml.service').read_text()
    assert 'API_PORT=8100' in api_unit
    assert 'ML_SERVICE_URL=http://127.0.0.1:8101' in api_unit
    assert 'ML_PORT=8101' in ml_unit
    assert '8001' not in api_unit + ml_unit


def test_gpu_values_and_bad_data():
    assert sampler.parse_gpu('40, 123, 4000')['free_mib'] == 4000
    for value in (None, '', 'nan, 0, 1', '101, 1, 1', '0, -1, 0'):
        assert sampler.parse_gpu(value) is None


def test_container_ownership_fails_closed():
    good = 'ai-surveillance-six-live-123-123456abcdef'
    assert sampler.select_owned_container(good) == (good, 'one')
    assert sampler.select_owned_container('')[1] == 'none'
    assert sampler.select_owned_container(None)[1] == 'docker_unavailable'
    assert sampler.select_owned_container(good + '\n' + good)[1] == 'multiple'
    assert sampler.select_owned_container('ai-surveillance-six-live-unexpected')[1] == 'unrecognized_owned_name'
    assert sampler.select_owned_container('invalid name')[1] == 'malformed_container_listing'


def test_process_cpu_requires_same_process_and_valid_interval():
    previous = {}
    row = {'pid': 10, 'start_ticks': 2, 'cpu_seconds': 3, 'rss_mib': 5}
    with patch.object(sampler, 'read_process', return_value=row.copy()):
        assert sampler.process_sample('ui', 10, previous, 5)['cpu_one_core_percent'] is None
    with patch.object(sampler, 'read_process', return_value={**row, 'cpu_seconds': 4}):
        assert sampler.process_sample('ui', 10, previous, 7)['cpu_one_core_percent'] == 50
    with patch.object(sampler, 'read_process', return_value={**row, 'start_ticks': 3}):
        assert sampler.process_sample('ui', 10, previous, 9)['cpu_one_core_percent'] is None


def test_resource_summary_does_not_fabricate_missing_metrics():
    rows = [json.dumps({'wall_time_us': 1_000_000, 'gpu': {'free_mib': 4000},
                        'processes': {}, 'cameras': [{'camera_id': 'CAM-05', 'source_fps': 19}],
                        'health': {'issues': ['stale']}}), 'bad']
    result = summary.summarize_resources(rows, 0, 100_000_000)
    assert result['samples'] == 1 and result['malformed_samples'] == 1
    assert result['source_fps']['CAM-05']['p50'] == 19
    assert result['source_fps']['CAM-01']['count'] == 0
    assert result['metrics']['camera_wall_cpu_percent']['p95'] is None
    assert result['gaps_over_90_seconds'] == 1
    assert result['issue_sample_counts'] == {'stale': 1}


def test_snapshot_inactive_is_not_reported_healthy():
    api = {'status': 'ok'}
    ml = {'status': 'ok', 'monitoring_status': 'offline', 'cameras': []}
    with patch.object(sampler, 'fetch', side_effect=[api, ml]), \
         patch.object(sampler, 'run_command', return_value=None), \
         patch.object(sampler, 'assess', return_value={'status': 'attention', 'issues': ['monitor_state_unknown']}), \
         patch.object(sampler, 'read_process', return_value=None):
        result = sampler.snapshot(180)
    assert result['health']['status'] == 'attention'
    assert result['container_state'] == 'docker_unavailable'
    assert result['gpu'] is None and result['cameras'] == []
