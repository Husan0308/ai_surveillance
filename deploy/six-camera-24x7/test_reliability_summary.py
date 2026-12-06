import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location('reliability_summary', Path(__file__).with_name('reliability_summary.py'))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def event(seconds, **fields):
    body = {'status': 'ok', 'monitor_state': 'active', 'issues': [],
            'six_camera_readiness': 'ready', 'gpu_free_mib': 5000, **fields}
    return json.dumps({'__REALTIME_TIMESTAMP': str(seconds * 1000000), 'MESSAGE': json.dumps(body)})


def test_summary_reports_gaps_stale_sources_and_failed_monitor():
    lines = [event(10), event(70, status='attention', issues=['camera_offline_or_stale:CAM-05']),
             event(220, status='attention', monitor_state='failed', issues=['monitor_failed_or_restart_limit_reached']),
             json.dumps({'__REALTIME_TIMESTAMP': '1', 'MESSAGE': 'systemd status message'})]
    result = module.summarize(lines, 0, 300000000, max_gap_s=90)
    assert result['health_snapshots'] == 3
    assert result['issue_sample_counts']['camera_offline_or_stale:CAM-05'] == 1
    assert result['monitor_state_counts']['failed'] == 1
    assert result['gaps_over_threshold'][0]['seconds'] == 150
    assert result['gpu_free_mib_min'] == 5000
    assert result['ignored_journal_lines'] == 1


def test_empty_or_malformed_snapshots_do_not_claim_health():
    bad = event(10, status='not-a-status')
    result = module.summarize([bad], 0, 100000000)
    assert result['health_snapshots'] == 0
    assert result['malformed_health_snapshots'] == 1
    assert result['gaps_over_threshold'][0]['seconds'] == 100
    assert result['gpu_free_mib_min'] is None
    with pytest.raises(ValueError):
        module.summarize([], 1, 1)
