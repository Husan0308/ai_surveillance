"""Summarize exported journal health snapshots without inferring unsampled uptime."""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path

MAX_LINES = 100000
MAX_LINE_BYTES = 65536


def summarize(lines, start_us, end_us, max_gap_s=90):
    if not (0 <= start_us < end_us and 1 <= max_gap_s <= 600):
        raise ValueError('invalid observation window or gap threshold')
    snapshots = []
    ignored = malformed = 0
    for number, line in enumerate(lines, 1):
        if number > MAX_LINES:
            raise ValueError('journal export exceeds line limit')
        if len(line.encode('utf-8')) > MAX_LINE_BYTES:
            raise ValueError('journal record exceeds size limit')
        try:
            event = json.loads(line)
            stamp = int(event['__REALTIME_TIMESTAMP'])
            message = event.get('MESSAGE')
            item = json.loads(message) if isinstance(message, str) else None
        except (ValueError, TypeError, KeyError, json.JSONDecodeError):
            ignored += 1
            continue
        if not isinstance(item, dict) or 'monitor_state' not in item:
            ignored += 1
            continue
        if not (start_us <= stamp <= end_us):
            continue
        if (item.get('status') not in ('ok', 'attention') or
                not isinstance(item.get('issues'), list) or
                any(not isinstance(x, str) for x in item['issues'])):
            malformed += 1
            continue
        snapshots.append((stamp, item))
    snapshots.sort(key=lambda x: x[0])
    stamps = [x[0] for x in snapshots]
    boundaries = [start_us] + stamps + [end_us]
    gaps = [{'from_us': a, 'to_us': b, 'seconds': round((b-a)/1e6, 3)}
            for a, b in zip(boundaries, boundaries[1:]) if b-a > max_gap_s*1e6]
    states = Counter(str(x.get('monitor_state')) for _, x in snapshots)
    readiness = Counter(str(x.get('six_camera_readiness')) for _, x in snapshots)
    issues = Counter(issue for _, x in snapshots for issue in x['issues'])
    gpu = [x.get('gpu_free_mib') for _, x in snapshots]
    gpu = [v for v in gpu if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)]
    return {'window_start_us': start_us, 'window_end_us': end_us,
            'health_snapshots': len(snapshots), 'ignored_journal_lines': ignored,
            'malformed_health_snapshots': malformed, 'gaps_over_threshold': gaps,
            'gap_threshold_seconds': max_gap_s, 'monitor_state_counts': dict(states),
            'readiness_counts': dict(readiness), 'issue_sample_counts': dict(issues),
            'gpu_free_mib_min': min(gpu) if gpu else None,
            'gpu_free_samples': len(gpu),
            'limits': ['Snapshots do not establish continuous uptime or exact outage duration.',
                       'Container CPU/memory and GPU utilization require separate sampled evidence.',
                       'Inactive monitor state does not establish operator intent.']}


def summarize_resources(lines, start_us, end_us):
    """Summarize observed samples; missing and malformed observations remain visible."""
    metrics = {'gpu_utilization_percent': [], 'gpu_used_mib': [], 'gpu_free_mib': [],
               'launcher_cpu_percent': [], 'launcher_rss_mib': [],
               'camera_wall_cpu_percent': [], 'camera_wall_rss_mib': []}
    fps = {f'CAM-0{i}': [] for i in range(1, 7)}
    stamps, issues, malformed = [], Counter(), 0

    def add(key, value):
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
            metrics[key].append(value)

    for number, line in enumerate(lines, 1):
        if number > MAX_LINES or len(line.encode('utf-8')) > MAX_LINE_BYTES:
            raise ValueError('resource samples exceed bounded input limits')
        try:
            row = json.loads(line)
            stamp = row['wall_time_us']
            if isinstance(stamp, bool) or not isinstance(stamp, int):
                raise ValueError('invalid timestamp')
            if not start_us <= stamp <= end_us:
                continue
            gpu = row.get('gpu') or {}
            processes = row.get('processes') or {}
            cameras = row.get('cameras') or []
            health = row.get('health') or {}
            if not isinstance(gpu, dict) or not isinstance(processes, dict) or not isinstance(cameras, list) or not isinstance(health, dict):
                raise ValueError('invalid sample')
            stamps.append(stamp)
            for key, field in [('gpu_utilization_percent', 'utilization_percent'), ('gpu_used_mib', 'used_mib'), ('gpu_free_mib', 'free_mib')]:
                add(key, gpu.get(field))
            for role in ('launcher', 'camera_wall'):
                proc = processes.get(role) or {}
                if isinstance(proc, dict):
                    add(role + '_cpu_percent', proc.get('cpu_one_core_percent'))
                    add(role + '_rss_mib', proc.get('rss_mib'))
            for camera in cameras:
                if isinstance(camera, dict) and camera.get('camera_id') in fps:
                    value = camera.get('source_fps')
                    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0:
                        fps[camera['camera_id']].append(value)
            for issue in health.get('issues', []):
                if isinstance(issue, str):
                    issues[issue] += 1
        except (ValueError, TypeError, KeyError, json.JSONDecodeError):
            malformed += 1

    def distribution(values):
        values = sorted(values)
        if not values:
            return {'count': 0, 'min': None, 'p50': None, 'p95': None, 'max': None}
        return {'count': len(values), 'min': values[0], 'p50': values[math.ceil(len(values)*.50)-1],
                'p95': values[math.ceil(len(values)*.95)-1], 'max': values[-1]}

    stamps.sort()
    boundaries = [start_us] + stamps + [end_us]
    return {'samples': len(stamps), 'malformed_samples': malformed,
            'gaps_over_90_seconds': sum(b-a > 90_000_000 for a, b in zip(boundaries, boundaries[1:])),
            'metrics': {k: distribution(v) for k, v in metrics.items()},
            'source_fps': {k: distribution(v) for k, v in fps.items()},
            'issue_sample_counts': dict(issues),
            'limits': ['Missing metric counts are not zero-valued observations.',
                       'Sampling cannot prove continuous operation between observations.']}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('journal_jsonl', type=Path)
    p.add_argument('--start-us', type=int, required=True)
    p.add_argument('--end-us', type=int, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--samples-jsonl', type=Path)
    args = p.parse_args()
    with args.journal_jsonl.open(encoding='utf-8') as stream:
        summary = summarize(stream, args.start_us, args.end_us)
    if args.samples_jsonl:
        with args.samples_jsonl.open(encoding='utf-8') as stream:
            summary['trial_resources'] = summarize_resources(stream, args.start_us, args.end_us)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC | getattr(os, 'O_NOFOLLOW', 0)
    fd = os.open(args.output, flags, 0o600)
    with os.fdopen(fd, 'w', encoding='utf-8') as stream:
        json.dump(summary, stream, indent=2, sort_keys=True)
        stream.write('\n')
    print(args.output)


if __name__ == '__main__':
    main()
