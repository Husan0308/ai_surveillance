"""Bounded, read-only local health/resource sampling for an authorized trial."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from health import assess, fetch, local_health_urls

MAX_OUTPUT_BYTES = 8 * 1024 * 1024
CAMERA_FIELDS = ('camera_id', 'online', 'current_state', 'source_fps',
                 'age_since_last_decoded_frame_ms', 'age_since_last_pgie_frame_ms',
                 'age_since_last_tracker_output_ms', 'age_since_last_preview_ms')


def run_command(args, timeout=3):
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=timeout, check=False)
        return result.stdout.strip() if result.returncode == 0 and len(result.stdout) < 262144 else None
    except (OSError, subprocess.SubprocessError):
        return None


def parse_gpu(output):
    try:
        values = output.splitlines()[0].split(',')
        utilization, used, free = (float(v.strip()) for v in values)
        if not all(math.isfinite(v) for v in (utilization, used, free)) or not 0 <= utilization <= 100 or used < 0 or free < 0:
            return None
        return {'utilization_percent': utilization, 'used_mib': used, 'free_mib': free}
    except (ValueError, IndexError, TypeError, AttributeError):
        return None


def select_owned_container(output):
    if output is None:
        return None, 'docker_unavailable'
    names = output.splitlines()
    if any(not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', name) for name in names):
        return None, 'malformed_container_listing'
    candidates = [name for name in names if name.startswith('ai-surveillance-six-live-')]
    if any(not re.fullmatch(r'ai-surveillance-six-live-[0-9]+-[0-9a-f]{12}', name) for name in candidates):
        return None, 'unrecognized_owned_name'
    owned = candidates
    if len(owned) != 1:
        return None, 'none' if not owned else 'multiple'
    return owned[0], 'one'


def read_process(pid):
    if not isinstance(pid, int) or pid <= 1:
        return None
    try:
        proc = Path(f'/proc/{pid}')
        if proc.stat().st_uid != os.getuid():
            return None
        fields = (proc / 'stat').read_text().rsplit(')', 1)[1].split()
        if fields[0] == 'Z':
            return None
        ticks = int(fields[11]) + int(fields[12])
        return {'pid': pid, 'start_ticks': int(fields[19]),
                'cpu_seconds': ticks / os.sysconf('SC_CLK_TCK'),
                'rss_mib': int(fields[21]) * os.sysconf('SC_PAGE_SIZE') / 1048576}
    except (OSError, ValueError, IndexError):
        return None


def find_ui_pid(parent_pid):
    if not isinstance(parent_pid, int) or parent_pid <= 1:
        return None
    try:
        children = Path(f'/proc/{parent_pid}/task/{parent_pid}/children').read_text().split()
        matches = []
        for value in children:
            pid = int(value)
            argv = Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
            if b'services.frontend.app.main' in argv and read_process(pid):
                matches.append(pid)
        return matches[0] if len(matches) == 1 else None
    except (OSError, ValueError):
        return None


def process_sample(role, pid, previous, now):
    current = read_process(pid)
    if current is None:
        previous.pop(role, None)
        return None
    old = previous.get(role)
    current['cpu_one_core_percent'] = None
    if old and old['pid'] == current['pid'] and old['start_ticks'] == current['start_ticks']:
        elapsed = now - old['sample_monotonic']
        delta = current['cpu_seconds'] - old['cpu_seconds']
        if elapsed > 0 and delta >= 0:
            current['cpu_one_core_percent'] = round(100 * delta / elapsed, 2)
    previous[role] = {**current, 'sample_monotonic': now}
    return current


def snapshot(trial_elapsed, previous=None):
    if previous is None:
        previous = {}
    api_url, ml_url = local_health_urls()
    api, ml = fetch(api_url), fetch(ml_url)
    props_raw = run_command(['systemctl', '--user', 'show', 'ai-surveillance-monitor.service',
                             '--property=ActiveState', '--property=ActiveEnterTimestampMonotonic',
                             '--property=NRestarts', '--property=MainPID'])
    props = dict(line.split('=', 1) for line in (props_raw or '').splitlines() if '=' in line)
    state = props.get('ActiveState')
    entered = props.get('ActiveEnterTimestampMonotonic', '')
    age = max(0.0, time.monotonic() - int(entered) / 1e6) if entered.isdigit() and int(entered) else None
    gpu = parse_gpu(run_command(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.free',
                                 '--format=csv,noheader,nounits']))
    health = assess(api, ml, state, age, gpu['free_mib'] if gpu else None)
    if trial_elapsed >= 120 and state in ('inactive', 'failed', 'deactivating'):
        health['issues'].append('trial_monitor_unexpectedly_inactive')
        health['status'] = 'attention'
    name, container_state = select_owned_container(run_command(['docker', 'ps', '-a', '--format', '{{.Names}}']))
    container_stats = None
    if name:
        raw = run_command(['docker', 'stats', '--no-stream', '--format', '{{json .}}', name], timeout=8)
        try:
            data = json.loads(raw) if raw else {}
            container_stats = {k: data.get(k) for k in ('CPUPerc', 'MemUsage', 'MemPerc', 'PIDs')}
        except (ValueError, TypeError):
            pass
    raw_cameras = (ml or {}).get('cameras', [])
    raw_cameras = raw_cameras if isinstance(raw_cameras, list) else []
    cameras = [{k: row.get(k) for k in CAMERA_FIELDS} for row in raw_cameras[:6]
               if isinstance(row, dict) and re.fullmatch(r'CAM-0[1-6]', str(row.get('camera_id', '')))]
    main_pid = int(props['MainPID']) if props.get('MainPID', '').isdigit() else None
    now = time.monotonic()
    processes = {'launcher': process_sample('launcher', main_pid, previous, now),
                 'camera_wall': process_sample('camera_wall', find_ui_pid(main_pid), previous, now)}
    return {'wall_time_us': time.time_ns() // 1000, 'monotonic_ns': time.monotonic_ns(),
            'trial_elapsed_seconds': round(trial_elapsed, 3), 'health': health,
            'monitor_restarts': int(props['NRestarts']) if props.get('NRestarts', '').isdigit() else None,
            'monitor_main_pid': main_pid, 'processes': processes,
            'gpu': gpu, 'container_state': container_state, 'container_stats': container_stats,
            'camera_row_count': len(raw_cameras), 'cameras': cameras}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--duration-seconds', type=int, default=86400)
    parser.add_argument('--interval-seconds', type=int, default=60)
    args = parser.parse_args()
    if not 1 <= args.duration_seconds <= 86400 or not 60 <= args.interval_seconds <= 600:
        parser.error('duration must be 1..86400 seconds and interval 60..600 seconds')
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC | getattr(os, 'O_NOFOLLOW', 0)
    fd = os.open(args.output, flags, 0o600)
    start = time.monotonic(); deadline = start + args.duration_seconds; next_tick = start; written = 0; previous = {}
    with os.fdopen(fd, 'w', encoding='utf-8') as stream:
        while time.monotonic() < deadline:
            now = time.monotonic()
            if now < next_tick:
                time.sleep(min(next_tick - now, deadline - now))
                continue
            row = json.dumps(snapshot(now - start, previous), separators=(',', ':'), allow_nan=False) + '\n'
            written += len(row.encode('utf-8'))
            if written > MAX_OUTPUT_BYTES:
                print('trial sampler reached its 8 MiB evidence limit', file=sys.stderr)
                return 2
            stream.write(row); stream.flush()
            next_tick += args.interval_seconds
            if next_tick <= time.monotonic():
                next_tick = time.monotonic() + args.interval_seconds
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
