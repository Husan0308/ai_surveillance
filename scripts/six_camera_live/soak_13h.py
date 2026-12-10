#!/usr/bin/env python3
"""Single-run 13-hour DeepStream soak supervisor (no service installation).

systemd transient user service owns the supervisor; ExecStopPost provides an
independent cleanup attempt after supervisor failure. Docker cleanup is only
performed for an exact container proven to belong to the recorded launcher.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import secrets
import shlex
import signal
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ROOT_TEXT = str(ROOT)
if ROOT_TEXT not in sys.path:
    sys.path.insert(0, ROOT_TEXT)
from services.shared.deployment import local_health_urls

RUNTIME = ROOT / '.runtime/six-camera-soak'
MONITOR = ROOT / 'scripts/six_camera_live/monitor.sh'
VIEWER = ROOT / '.runtime/six-camera-person-filter-v1/sources/apps/sample_apps/deepstream-app/deepstream-app'
MONITOR_HASH = '57db7f418185c5f990e80d1b33564229d349af879b02728ef58bae1511f73309'
VIEWER_HASH = 'a145783ea643207196bfade652570ec0f034620d232cd87a87ef87f11f5a9cb6'
PARITY_LAUNCHER = ROOT / '.runtime/deepstream-fix6-upstream-20261031/host/services/gpu/runtime/live_launcher.py'
PARITY_VIEWER = ROOT / '.runtime/deepstream-fix7c-live-20261101/deepstream-app'
PARITY_LAUNCHER_HASH = 'd2ddca7a892c93d69eab53740fdac5ae1334d880f939776a8d26a07dd85bc626'
PARITY_VIEWER_HASH = '4bad12623814d7f89d1c8f57bcc10d9d811b52a24660430305fa9517fcdd5199'
PARITY_BUILD_ID = '9ea54aef38ae05bd064800644f92d953fc9cd46c'
PARITY_ENGINE_HASH = '3b75d51182b9f4679c328ac339e5d063dde681874f83e388792a933f34e9e3d2'
PARITY_IMAGE_TAG = 'nvcr.io/nvidia/deepstream:9.1-samples-multiarch'
PARITY_INFER_CONFIG = ROOT / '.runtime/cam-all-live-fontfix-20261026-r1/infer_config.txt'
PARITY_MODELS_ROOT = ROOT / '.runtime/six-source-recorded-validation-20261024-r1'
PARITY_IMAGE = 'nvcr.io/nvidia/deepstream@sha256:10eca409b3894e91c1bac915c9f1346307e56695e552487cbe8cf2f58a3f998f'
UNIT = 'six-camera-soak-13h.service'
LIMIT = 46800
SYSTEMD_STOP = 240
# A soak is accepted only after a complete native PLAYING observation.  The
# startup allowance is separate from that observation and from shutdown.
PLAYING_OBSERVATION_SECONDS = 46800
STARTUP_ALLOWANCE_SECONDS = 900
OVERALL_LIMIT_SECONDS = (PLAYING_OBSERVATION_SECONDS +
                         STARTUP_ALLOWANCE_SECONDS + SYSTEMD_STOP)
SYSTEMD_RUNTIME = 46500
NORMAL_STOP = 46420
SAMPLE_SECONDS = 60
REPORT_MAX_BYTES = 32 * 1024 * 1024
LAUNCHER_LOG_MAX_BYTES = 128 * 1024 * 1024
PUMP_RING_CAPACITY = 64
PUMP_MAX_LINE_BYTES = 64 * 1024
PUMP_MAX_PROGRESS_SOURCES = 6
NATIVE_STAGE_NAMES = ('decode', 'mux', 'pgie', 'tracker')
NATIVE_PROGRESS_STALE_SECONDS = 15.0
SOURCE_EVENT_RING_CAPACITY = 128
QT_MAX_READ_BYTES = 256 * 1024
QT_MAX_ROW_BYTES = 16 * 1024
# Qt summaries are emitted once per minute.  Three missed summaries (90 s)
# fail closed while allowing normal compositor/event-loop jitter.
QT_PAINT_STALE_SECONDS = 90.0
QT_STARTUP_GRACE_SECONDS = 120.0
MIN_FREE_BYTES = 512 * 1024 * 1024
FD_GROWTH_LIMIT = 1024
EXPECTED_CAMERA_IDS = tuple(f'CAM-{i:02d}' for i in range(1, 7))
MOSAIC_IDENTITY_VERDICT = 'NOT_OBSERVED_MOSAIC_V4'
STATE = RUNTIME / 'active.json'
LOCK = RUNTIME / 'control.lock'
CONTAINER_RE = re.compile(r'^ai-surveillance-six-live-(\d+)-[0-9a-f]{12}$')


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def locked_control():
    RUNTIME.mkdir(parents=True, exist_ok=True, mode=0o700)
    if RUNTIME.is_symlink() or RUNTIME.stat().st_uid != os.getuid():
        raise RuntimeError('unsafe runtime directory ownership')
    os.chmod(RUNTIME, 0o700)
    fd = os.open(LOCK, os.O_CREAT | os.O_RDWR | getattr(os, 'O_NOFOLLOW', 0), 0o600)
    fcntl.flock(fd, fcntl.LOCK_EX)
    return fd


def load_state():
    if not STATE.exists():
        return None
    data = json.loads(STATE.read_text())
    if not isinstance(data, dict) or not isinstance(data.get('run_id'), str):
        raise RuntimeError('invalid active state')
    return data


def save_state(data):
    p = RUNTIME / f'.state-{os.getpid()}-{secrets.token_hex(4)}.tmp'
    try:
        with p.open('x', encoding='utf8') as f:
            os.chmod(p, 0o600)
            json.dump(data, f, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        os.replace(p, STATE)
    finally:
        p.unlink(missing_ok=True)


def append(report, record):
    path = Path(report)
    payload = (json.dumps(record, separators=(',', ':'), allow_nan=False) + '\n').encode()
    with path.open('ab', buffering=0) as f:
        if os.fstat(f.fileno()).st_size + len(payload) > REPORT_MAX_BYTES:
            raise RuntimeError('JSONL report size limit exceeded')
        f.write(payload)
        os.fsync(f.fileno())


def records(report):
    p = Path(report)
    if not p.exists():
        return []
    out = []
    with p.open('rb') as f:
        for line in f:
            if not line.endswith(b'\n'):
                break
            try:
                out.append(json.loads(line))
            except (ValueError, UnicodeDecodeError):
                break
    return out


def run_cmd(args, *, timeout=8):
    return subprocess.run(args, capture_output=True, text=True, timeout=timeout, check=False)


def systemd_state():
    result = run_cmd(['systemctl', '--user', 'show', UNIT, '--property=ActiveState', '--value'], timeout=5)
    if result.returncode != 0:
        if 'not found' in result.stderr.lower() or 'not loaded' in result.stderr.lower():
            return 'inactive'
        raise RuntimeError('cannot inspect systemd user manager')
    return result.stdout.strip()


def proc_ticks(pid):
    if not isinstance(pid, int) or pid <= 1:
        return None
    try:
        return int(Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[19])
    except (OSError, ValueError, IndexError):
        return None



def proc_identity_alive(pid, ticks):
    """A matching zombie/reaped child is not a running monitor process."""
    if not isinstance(pid, int) or not isinstance(ticks, int):
        return False
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        return int(fields[19]) == ticks and fields[0] not in ('Z', 'X', 'x')
    except (OSError, ValueError, IndexError):
        return False

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_parity_runtime_image():
    """Verify the immutable image reference the isolated launcher actually runs.

    ``image_tag`` is retained in the platform manifest for human-readable
    configuration output.  The launcher passes ``platform["image"]`` to
    ``docker run --pull=never``; the mutable tag is not its runtime selector.
    """
    try:
        platform = json.loads((ROOT / 'config/deepstream-platform.json').read_text())
    except (OSError, ValueError, TypeError) as exc:
        raise RuntimeError('cannot verify Fix 7C DeepStream platform manifest') from exc
    if (not isinstance(platform, dict) or platform.get('image') != PARITY_IMAGE or
            platform.get('image_tag') != PARITY_IMAGE_TAG):
        raise RuntimeError('Fix 7C DeepStream platform image pins differ from reviewed values')
    # Inspect only the immutable reference selected by live_launcher.py.
    # Docker .Id is the image-configuration ID; RepoDigests identifies the
    # repository digest.  They can differ, so validate the latter and record
    # the former separately instead of comparing an unrelated tag's .Id.
    result = run_cmd(
        ['docker', 'image', 'inspect', '--format={{json .}}', PARITY_IMAGE],
        timeout=8)
    if result.returncode != 0:
        raise RuntimeError('cannot inspect the pinned Fix 7C runtime image')
    try:
        image_info = json.loads(result.stdout)
    except (ValueError, TypeError) as exc:
        raise RuntimeError('pinned Fix 7C runtime image inspection is malformed') from exc
    if not isinstance(image_info, dict):
        raise RuntimeError('pinned Fix 7C runtime image inspection is malformed')
    image_id = image_info.get('Id')
    repo_digests = image_info.get('RepoDigests')
    if (not isinstance(image_id, str) or
            re.fullmatch(r'sha256:[0-9a-f]{64}', image_id) is None or
            not isinstance(repo_digests, list) or PARITY_IMAGE not in repo_digests):
        raise RuntimeError('local runtime image does not carry the exact pinned repository digest')

    expected_os, expected_arch = str(platform.get('platform', '')).split('/', 1) \
        if '/' in str(platform.get('platform', '')) else ('', '')
    if (image_info.get('Os') != expected_os or
            image_info.get('Architecture') != expected_arch):
        raise RuntimeError('pinned Fix 7C runtime image platform does not match the manifest')

    config = image_info.get('Config')
    env_rows = config.get('Env') if isinstance(config, dict) else None
    if not isinstance(env_rows, list):
        raise RuntimeError('pinned Fix 7C runtime image version metadata is unavailable')
    image_env = {}
    for row in env_rows:
        if isinstance(row, str) and '=' in row:
            key, value = row.split('=', 1)
            if key in {'DS_VERSION', 'CUDA_VERSION'}:
                image_env[key] = value

    def major_minor(value):
        match = re.match(r'^\s*(\d+\.\d+)', str(value))
        return match.group(1) if match else None

    if (major_minor(image_env.get('DS_VERSION')) != major_minor(platform.get('deepstream')) or
            major_minor(image_env.get('CUDA_VERSION')) != major_minor(platform.get('cuda_runtime'))):
        raise RuntimeError('pinned Fix 7C runtime image DeepStream/CUDA metadata mismatch')

    return {
        'selected_image': PARITY_IMAGE,
        'selection_source': 'platform.image (immutable repository digest)',
        'configured_tag_metadata': PARITY_IMAGE_TAG,
        'selected_repo_digest': PARITY_IMAGE,
        'image_config_id': image_id,
        'os': image_info['Os'],
        'architecture': image_info['Architecture'],
        'deepstream_version': image_env['DS_VERSION'],
        'cuda_version': image_env['CUDA_VERSION'],
    }


def health(url):
    try:
        with urllib.request.urlopen(url, timeout=3) as response:
            data = json.load(response)
            return response.status, data if isinstance(data, dict) else {}
    except (OSError, ValueError, TimeoutError):
        return None, {}


def docker_names():
    r = run_cmd(['docker', 'ps', '-a', '--format', '{{.Names}}'], timeout=7)
    if r.returncode != 0:
        raise RuntimeError('Docker inspection failed; cannot assume no containers')
    return r.stdout.splitlines()


def session_ready():
    display = os.environ.get('DISPLAY') or ':0'
    xauth = os.environ.get('XAUTHORITY') or f'/run/user/{os.getuid()}/gdm/Xauthority'
    if not Path(xauth).is_file():
        return False, display, xauth
    try:
        r = run_cmd(['xdpyinfo', '-display', display], timeout=5)
        return r.returncode == 0, display, xauth
    except (OSError, subprocess.TimeoutExpired):
        return False, display, xauth


def preflight(*, parity=False):
    viewer_path, viewer_hash = ((PARITY_VIEWER, PARITY_VIEWER_HASH)
                                if parity else (VIEWER, VIEWER_HASH))
    if (not viewer_path.is_file() or digest(viewer_path) != viewer_hash or
            (not parity and (digest(MONITOR) != MONITOR_HASH))):
        raise RuntimeError('production hashes do not match approved versions')
    if parity and (not PARITY_LAUNCHER.is_file() or
                   digest(PARITY_LAUNCHER) != PARITY_LAUNCHER_HASH):
        raise RuntimeError('Fix 7C launcher hash does not match approved version')
    if parity:
        verify_parity_runtime_image()
    free = disk_free_bytes()
    if free is None or free < MIN_FREE_BYTES:
        raise RuntimeError('insufficient or unavailable disk space')
    if any(CONTAINER_RE.fullmatch(n) for n in docker_names()):
        raise RuntimeError('existing six-camera container found; manual inspection required')
    ready, display, xauth = session_ready()
    if not ready:
        raise RuntimeError('authenticated X11 desktop session required')
    api_url, ml_url = local_health_urls()
    if health(api_url)[0] != 200:
        raise RuntimeError(f'API is not healthy at {api_url}')
    if health(ml_url)[0] != 200:
        raise RuntimeError(f'ML Service is not healthy at {ml_url}')
    return display, xauth


def verify_parity_artifacts():
    """Recheck exact executable and launcher pins immediately before launch."""
    if not PARITY_VIEWER.is_file() or digest(PARITY_VIEWER) != PARITY_VIEWER_HASH:
        raise RuntimeError('Fix 7C viewer changed after preflight')
    if not PARITY_LAUNCHER.is_file() or digest(PARITY_LAUNCHER) != PARITY_LAUNCHER_HASH:
        raise RuntimeError('Fix 7C launcher changed after preflight')
    return {'viewer_sha256': PARITY_VIEWER_HASH,
            'launcher_sha256': PARITY_LAUNCHER_HASH,
            'build_id': PARITY_BUILD_ID}


def parity_command(run_dir=None):
    """Exact Fix 7C/Fix 7F command; opt-in and never used by default."""
    command = [sys.executable, '-B', str(PARITY_LAUNCHER), '--run', '--monitor',
            '--authorize-physical-rtsp', '--network', 'bridge',
            '--infer-config', str(PARITY_INFER_CONFIG), '--models-root', str(PARITY_MODELS_ROOT),
            '--expected-engine-sha256', PARITY_ENGINE_HASH, '--mosaic-preview',
            '--mosaic-viewer-binary', str(PARITY_VIEWER), '--publish-ml-telemetry',
            '--source-stall-diagnostics', '--upstream-progress-diagnostics']
    if run_dir is not None:
        command.extend(['--qt-presentation-telemetry-path',
                        str(Path(run_dir) / 'qt-presentation.jsonl')])
    return command


def stop_command(data):
    if data.get('pipeline') == 'fix7c':
        return [sys.executable, '-B', str(PARITY_LAUNCHER), '--stop-monitoring']
    return ['bash', str(MONITOR), 'stop']


def deadline_contract(requested_mono, requested_epoch, preflight_elapsed):
    """Return separate startup, PLAYING and overall deadline values."""
    runtime_max = int(OVERALL_LIMIT_SECONDS - preflight_elapsed - SYSTEMD_STOP)
    if runtime_max <= SYSTEMD_STOP:
        raise RuntimeError('startup consumed the total runtime reserve')
    return {
        'overall_deadline_mono': requested_mono + OVERALL_LIMIT_SECONDS,
        'deadline_epoch': requested_epoch + OVERALL_LIMIT_SECONDS,
        'startup_deadline_mono': requested_mono + STARTUP_ALLOWANCE_SECONDS,
        'playing_target_seconds': PLAYING_OBSERVATION_SECONDS,
        'runtime_max_seconds': runtime_max,
    }


def owner_from_launcher(data):
    """Require matching PID/start-ticks in the existing monitor ownership lock."""
    lock = ROOT / '.runtime/six-live-preview.lock'
    try:
        with lock.open('r') as f:
            owner = json.load(f)
    except (OSError, ValueError):
        return None
    pid = data.get('monitor_pid')
    ticks = data.get('monitor_ticks')
    if owner.get('mode') != 'daily' or owner.get('pid') != pid or owner.get('start_ticks') != ticks:
        return None
    name = owner.get('container_name')
    if name and (not isinstance(name, str) or not CONTAINER_RE.fullmatch(name)
                 or not name.startswith(f'ai-surveillance-six-live-{pid}-')):
        return None
    return owner


def snapshot_owner(data):
    owner = owner_from_launcher(data)
    if owner is None:
        return None
    name = owner.get('container_name')
    if name and data.get('container_name') not in (None, name):
        raise RuntimeError('owned container identity changed')
    if name and data.get('container_name') is None:
        data['container_name'] = name
        save_state(data)
    return owner


def has_container(name):
    return name in docker_names() if name else False


def cleanup(data, *, reason, fallback=False):
    """Never signal/force-remove by broad image or container prefix alone."""
    verified = owner_from_launcher(data)
    name = data.get('container_name')
    pid, ticks = data.get('monitor_pid'), data.get('monitor_ticks')
    owner_match = verified is not None
    stop_rc = None
    if owner_match and proc_ticks(pid) == ticks:
        try:
            stop_rc = run_cmd(stop_command(data), timeout=38).returncode
        except (OSError, subprocess.TimeoutExpired):
            stop_rc = 2
    elif proc_ticks(pid) == ticks and not owner_match:
        stop_rc = 2
    else:
        stop_rc = 0
    remaining = False
    docker_ok = True
    try:
        remaining = has_container(name)
        if remaining and owner_match:
            rm = run_cmd(['docker', 'rm', '-f', '--', name], timeout=12)
            docker_ok = rm.returncode == 0 and not has_container(name)
            remaining = not docker_ok
        elif remaining:
            docker_ok = False
    except (OSError, subprocess.TimeoutExpired, RuntimeError):
        docker_ok = False
    monitor_alive = proc_identity_alive(pid, ticks)
    try:
        unfamiliar = [n for n in docker_names() if CONTAINER_RE.fullmatch(n) and n != name]
        if unfamiliar:
            docker_ok = False
    except RuntimeError:
        docker_ok = False
    lock_free = True
    lock_path = ROOT / '.runtime/six-live-preview.lock'
    if lock_path.exists():
        try:
            fd = os.open(lock_path, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0))
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(fd, fcntl.LOCK_UN)
            except BlockingIOError:
                lock_free = False
            finally:
                os.close(fd)
        except OSError:
            lock_free = False
    ok = stop_rc in (0, None) and not monitor_alive and not remaining and docker_ok and lock_free
    return {'ok': ok, 'reason': reason, 'fallback': fallback, 'monitor_stop_rc': stop_rc,
            'monitor_alive': monitor_alive, 'owned_container_remaining': remaining,
            'docker_inspection_ok': docker_ok, 'launcher_lock_free': lock_free,
            'ownership_verified': owner_match}


def gpu_stats():
    try:
        r = run_cmd(['nvidia-smi', '--query-gpu=utilization.gpu,temperature.gpu,memory.used,memory.total',
                     '--format=csv,noheader,nounits'], timeout=5)
        if r.returncode != 0:
            return None
        values = [float(x.strip()) for x in r.stdout.splitlines()[0].split(',')]
        return dict(zip(('gpu_percent', 'temperature_c', 'vram_used_mib', 'vram_total_mib'), values))
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return None


def host_stats():
    try:
        fields = {}
        for row in Path('/proc/meminfo').read_text().splitlines():
            key, _, val = row.partition(':')
            if key in ('MemTotal', 'MemAvailable'):
                fields[key] = round(int(val.strip().split()[0]) / 1024, 2)
        load = [float(v) for v in Path('/proc/loadavg').read_text().split()[:3]]
        return {'ram_total_mib': fields.get('MemTotal'),
                'ram_available_mib': fields.get('MemAvailable'), 'loadavg': load}
    except (OSError, ValueError, IndexError):
        return None


def disk_free_bytes(path=ROOT):
    try:
        return int(shutil.disk_usage(path).free)
    except OSError:
        return None


def fd_count(pid):
    try:
        return len(list(Path(f'/proc/{pid}/fd').iterdir()))
    except OSError:
        return None


def log_size(path):
    try:
        return path.stat().st_size
    except OSError:
        return None


def consume_lifecycle_markers(path, offset):
    """Read only newly appended launcher output, without retaining raw logs."""
    try:
        size = path.stat().st_size
        if size < offset:
            offset = 0
        with path.open('rb') as f:
            f.seek(offset)
            chunk = f.read()
        new_offset = offset + len(chunk)
    except OSError:
        return offset, False, False
    playing = False
    for raw in chunk.splitlines():
        # Marker parsing is deliberately conservative; this is not a health
        # assertion and never treats an arbitrary log line as PLAYING.
        try:
            line = raw.decode('utf-8', 'strict')
        except UnicodeDecodeError:
            continue
        if line.startswith('SIX_PIPELINE '):
            try:
                event = json.loads(line[len('SIX_PIPELINE '):])
            except (ValueError, TypeError):
                continue
            if event.get('status') == 'playing':
                playing = True
    return new_offset, playing, True


def consume_progress_records(path, offset, pending=b''):
    """Parse complete SIX_PROGRESS records without retaining child output."""
    try:
        size = path.stat().st_size
        if size < offset:
            offset, pending = 0, b''
        with path.open('rb') as f:
            f.seek(offset)
            chunk = f.read()
        new_offset = offset + len(chunk)
    except OSError:
        return offset, pending, [], False
    data = pending + chunk
    lines = data.splitlines(keepends=True)
    if lines and not lines[-1].endswith((b'\n', b'\r')):
        pending = lines.pop()
    else:
        pending = b''
    parsed = []
    for raw in lines:
        if len(raw) > 16384:
            continue
        try:
            line = raw.decode('utf-8', 'strict').rstrip('\r\n')
            if not line.startswith('SIX_PROGRESS '):
                continue
            record = json.loads(line[len('SIX_PROGRESS '):])
            if isinstance(record, dict) and isinstance(record.get('source_id'), int):
                parsed.append(record)
        except (UnicodeDecodeError, ValueError, TypeError):
            continue
    return new_offset, pending, parsed, True


def compact_progress(record):
    """Keep source/stage evidence bounded and credential-free."""
    stages = record.get('stages')
    compact_stages = []
    if isinstance(stages, list):
        for stage in stages[:8]:
            if isinstance(stage, dict):
                compact_stages.append({k: stage.get(k) for k in
                                       ('count', 'frame', 'last_ns', 'max_gap_ns', 'objects')})
    upstream = record.get('upstream_diagnostics')
    return {'source_id': record.get('source_id'), 'camera_id': record.get('camera_id'),
            'source_generation': record.get('source_generation'),
            'monotonic_ns': record.get('monotonic_ns'), 'stages': compact_stages,
            'upstream_diagnostics': upstream if isinstance(upstream, dict) else None}


def consume_qt_records(path, offset, *, stats=None):
    """Consume only structured Qt summaries; never retain pixels or screenshots."""
    try:
        size = path.stat().st_size
        if size < offset:
            offset = 0
        with path.open('rb') as stream:
            stream.seek(offset)
            payload = stream.read(QT_MAX_READ_BYTES)
        complete_end = payload.rfind(b'\n') + 1
        if complete_end == 0 and len(payload) > QT_MAX_ROW_BYTES:
            # A line which exceeds the bounded parser budget is rejected and
            # consumed; otherwise a malformed writer could pin the reader at
            # the same offset forever.
            complete_end = len(payload)
        new_offset = offset + complete_end
    except OSError:
        if stats is not None:
            stats['read_failures'] = stats.get('read_failures', 0) + 1
        return offset, [], False
    rows = []
    for raw in payload[:complete_end].splitlines():
        if len(raw) > QT_MAX_ROW_BYTES:
            if stats is not None:
                stats['oversized_rows'] = stats.get('oversized_rows', 0) + 1
            continue
        try:
            value = json.loads(raw)
        except (UnicodeDecodeError, ValueError, TypeError):
            if stats is not None:
                stats['malformed_rows'] = stats.get('malformed_rows', 0) + 1
            continue
        if isinstance(value, dict) and value.get('type') in {
                'qt_card_presentation_summary', 'qt_ui_heartbeat'}:
            rows.append(value)
        elif stats is not None and not isinstance(value, dict):
            stats['malformed_rows'] = stats.get('malformed_rows', 0) + 1
    return new_offset, rows, True


def qt_source_identity_verified(qt_latest):
    """Mosaic IPC v4 has no verified per-tile provenance contract.

    Do not accept a status string from a JSON row as proof. A future protocol
    must add a validated producer/consumer contract and tests at the native
    tiler output boundary before this gate can return true.
    """
    del qt_latest
    return False


class DeliveryLedger:
    """Bounded host-side delivery timing; never stores raw child output."""
    def __init__(self, capacity=32):
        self.max_parse_ms = 0.0
        self.max_persist_ms = 0.0
        self.max_receipt_gap = 0.0
        self.last_receipt = None
        self.events = deque(maxlen=capacity)

    def received(self, now, count, parse_ms):
        if self.last_receipt is not None:
            self.max_receipt_gap = max(self.max_receipt_gap, now - self.last_receipt)
        self.last_receipt = now
        self.max_parse_ms = max(self.max_parse_ms, parse_ms)
        self.events.append({'kind': 'progress_received', 'count': count,
                            'receipt_monotonic': round(now, 6),
                            'parse_ms': round(parse_ms, 3)})

    def persisted(self, now, persist_ms, *, started=None):
        self.max_persist_ms = max(self.max_persist_ms, persist_ms)
        completed = round(now, 6)
        started = round(now - (persist_ms / 1000.0) if started is None else started, 6)
        self.events.append({'kind': 'health_persisted',
                            'persist_started_monotonic': started,
                            'persist_completed_monotonic': completed,
                            'persist_ms': round(persist_ms, 3)})

    def snapshot(self):
        return {'max_parse_ms': round(self.max_parse_ms, 3),
                'max_persist_ms': round(self.max_persist_ms, 3),
                'max_receipt_gap_seconds': round(self.max_receipt_gap, 3),
                'recent_events': list(self.events)}


class NativeStageProgressLedger:
    """Bounded per-source/stage progress contract for the observed PLAYING span.

    Records are reduced to counters, timestamps and generation transitions.
    No native log text or media payload is retained.
    """
    def __init__(self, *, max_age_seconds=NATIVE_PROGRESS_STALE_SECONDS,
                 event_capacity=SOURCE_EVENT_RING_CAPACITY):
        self.max_age_ns = int(float(max_age_seconds) * 1_000_000_000)
        self.lock = threading.RLock()
        self.observation_started_ns = None
        self.records_accepted = 0
        self.records_rejected = 0
        self.rejected_by_reason = {}
        self.generation_transitions = 0
        self.generation_events_dropped = 0
        self.events = deque(maxlen=event_capacity)
        self.sources = {
            source_id: {
                'camera_id': EXPECTED_CAMERA_IDS[source_id],
                'generation': None,
                'native_monotonic_ns': None,
                'last_receipt_monotonic_ns': None,
                'generation_started_receipt_ns': None,
                'generation_transitions': 0,
                'stages': {
                    name: {
                        'count': None,
                        'last_ns': None,
                        'observation_advances': 0,
                        'last_advance_receipt_ns': None,
                        'max_native_gap_ns': 0,
                        'max_receipt_gap_ns': 0,
                    }
                    for name in NATIVE_STAGE_NAMES
                },
            }
            for source_id in range(PUMP_MAX_PROGRESS_SOURCES)
        }

    @staticmethod
    def _uint(value):
        return type(value) is int and value >= 0

    def _reject_locked(self, reason):
        self.records_rejected += 1
        self.rejected_by_reason[reason] = self.rejected_by_reason.get(reason, 0) + 1
        return False

    def begin_observation(self, monotonic_ns):
        if not self._uint(monotonic_ns) or monotonic_ns == 0:
            raise ValueError('native PLAYING observation timestamp is invalid')
        with self.lock:
            if self.observation_started_ns is not None:
                if self.observation_started_ns != monotonic_ns:
                    raise RuntimeError('native PLAYING observation already started')
                return
            self.observation_started_ns = monotonic_ns
            for source in self.sources.values():
                source['generation_started_receipt_ns'] = monotonic_ns
                for stage in source['stages'].values():
                    stage['observation_advances'] = 0
                    stage['last_advance_receipt_ns'] = None

    def ingest(self, record, received_monotonic_ns):
        """Accept one exact SIX_PROGRESS record; reject malformed/reset data."""
        with self.lock:
            if not isinstance(record, dict):
                return self._reject_locked('invalid_payload')
            source_id = record.get('source_id')
            if (type(source_id) is not int or
                    not 0 <= source_id < PUMP_MAX_PROGRESS_SOURCES or
                    record.get('camera_id') != EXPECTED_CAMERA_IDS[source_id]):
                return self._reject_locked('source_mapping')
            generation = record.get('source_generation')
            sample_ns = record.get('monotonic_ns')
            if (not self._uint(generation) or not self._uint(sample_ns) or
                    sample_ns == 0 or not self._uint(received_monotonic_ns) or
                    sample_ns > received_monotonic_ns):
                return self._reject_locked('invalid_clock_or_generation')
            stage_rows = record.get('stages')
            if not isinstance(stage_rows, list) or len(stage_rows) < len(NATIVE_STAGE_NAMES):
                return self._reject_locked('stage_schema')

            parsed_stages = {}
            for name, item in zip(NATIVE_STAGE_NAMES, stage_rows):
                if not isinstance(item, dict):
                    return self._reject_locked('stage_schema')
                count, last_ns = item.get('count'), item.get('last_ns')
                if (not self._uint(count) or not self._uint(last_ns) or
                        last_ns > sample_ns or (count > 0 and last_ns == 0)):
                    return self._reject_locked('invalid_stage_counter')
                parsed_stages[name] = (count, last_ns)

            source = self.sources[source_id]
            old_generation = source['generation']
            old_sample_ns = source['native_monotonic_ns']
            if old_generation is not None and generation < old_generation:
                return self._reject_locked('generation_regression')
            if old_generation is not None and generation > old_generation + 1:
                return self._reject_locked('generation_jump')
            if old_sample_ns is not None and sample_ns <= old_sample_ns:
                return self._reject_locked('duplicate_or_out_of_order_sample')
            if (source['last_receipt_monotonic_ns'] is not None and
                    received_monotonic_ns < source['last_receipt_monotonic_ns']):
                return self._reject_locked('host_clock_regression')

            generation_changed = old_generation is not None and generation != old_generation
            if not generation_changed:
                for name, (count, last_ns) in parsed_stages.items():
                    stage = source['stages'][name]
                    previous_count, previous_ns = stage['count'], stage['last_ns']
                    if previous_count is None:
                        continue
                    if count < previous_count:
                        return self._reject_locked('counter_regression')
                    if count == previous_count and last_ns != previous_ns:
                        return self._reject_locked('counter_timestamp_mismatch')
                    if (count > previous_count and previous_ns is not None and
                            last_ns < previous_ns):
                        return self._reject_locked('stage_timestamp_regression')
            if generation_changed:
                source['generation_transitions'] += 1
                self.generation_transitions += 1
                source['generation_started_receipt_ns'] = received_monotonic_ns
                event = {
                    'source_id': source_id,
                    'camera_id': source['camera_id'],
                    'from_generation': old_generation,
                    'to_generation': generation,
                    'native_monotonic_ns': sample_ns,
                    'host_receipt_monotonic_ns': received_monotonic_ns,
                }
                if len(self.events) == self.events.maxlen:
                    self.generation_events_dropped += 1
                self.events.append(event)

            receipt_gap = (None if source['last_receipt_monotonic_ns'] is None else
                           received_monotonic_ns - source['last_receipt_monotonic_ns'])
            for name, (count, last_ns) in parsed_stages.items():
                stage = source['stages'][name]
                previous_count = None if generation_changed else stage['count']
                previous_ns = None if generation_changed else stage['last_ns']
                if generation_changed:
                    stage['last_advance_receipt_ns'] = None
                if previous_count is not None and count > previous_count:
                    if previous_ns is not None:
                        stage['max_native_gap_ns'] = max(
                            stage['max_native_gap_ns'], last_ns - previous_ns)
                    if stage['last_advance_receipt_ns'] is not None:
                        stage['max_receipt_gap_ns'] = max(
                            stage['max_receipt_gap_ns'],
                            received_monotonic_ns - stage['last_advance_receipt_ns'])
                    if self.observation_started_ns is not None:
                        stage['observation_advances'] += 1
                    stage['last_advance_receipt_ns'] = received_monotonic_ns
                stage['count'] = count
                stage['last_ns'] = last_ns
            source['generation'] = generation
            source['native_monotonic_ns'] = sample_ns
            source['last_receipt_monotonic_ns'] = received_monotonic_ns
            self.records_accepted += 1
            return True

    def violations(self, now_monotonic_ns):
        """Return bounded fail-closed violations for the active observation."""
        with self.lock:
            if self.observation_started_ns is None:
                return ['native_playing_not_observed']
            violations = []
            for source_id, source in self.sources.items():
                if source['native_monotonic_ns'] is None:
                    if now_monotonic_ns - self.observation_started_ns > self.max_age_ns:
                        violations.append({
                            'source_id': source_id,
                            'stage': None,
                            'reason': 'source_progress_missing',
                        })
                    continue
                receive_age = now_monotonic_ns - source['last_receipt_monotonic_ns']
                if receive_age < 0 or receive_age > self.max_age_ns:
                    violations.append({
                        'source_id': source_id,
                        'stage': None,
                        'reason': 'source_telemetry_stale',
                        'age_ns': max(0, receive_age),
                    })
                for name, stage in source['stages'].items():
                    last_advance = stage['last_advance_receipt_ns']
                    if last_advance is None:
                        baseline = source['generation_started_receipt_ns']
                        if baseline is None:
                            baseline = self.observation_started_ns
                        age = now_monotonic_ns - baseline
                        if age > self.max_age_ns:
                            violations.append({
                                'source_id': source_id,
                                'stage': name,
                                'reason': 'stage_never_advanced',
                                'age_ns': max(0, age),
                            })
                    else:
                        age = now_monotonic_ns - last_advance
                        if age < 0 or age > self.max_age_ns:
                            violations.append({
                                'source_id': source_id,
                                'stage': name,
                                'reason': 'stage_progress_stale',
                                'age_ns': max(0, age),
                            })
            return violations

    def snapshot(self, now_monotonic_ns=None):
        with self.lock:
            now_ns = now_monotonic_ns or time.monotonic_ns()
            per_source = []
            all_stages_advanced = True
            all_sources_seen = True
            max_native_gap_ns = 0
            max_receipt_gap_ns = 0
            for source_id, source in self.sources.items():
                if source['native_monotonic_ns'] is None:
                    all_sources_seen = False
                stage_rows = {}
                for name, stage in source['stages'].items():
                    if stage['observation_advances'] <= 0:
                        all_stages_advanced = False
                    max_native_gap_ns = max(max_native_gap_ns,
                                            stage['max_native_gap_ns'])
                    max_receipt_gap_ns = max(max_receipt_gap_ns,
                                             stage['max_receipt_gap_ns'])
                    stage_rows[name] = {
                        'count': stage['count'],
                        'last_progress_monotonic_ns': stage['last_ns'],
                        'observation_advances': stage['observation_advances'],
                        'last_advance_receipt_monotonic_ns':
                            stage['last_advance_receipt_ns'],
                        'age_since_advance_seconds': (
                            None if stage['last_advance_receipt_ns'] is None else
                            round(max(0, now_ns - stage['last_advance_receipt_ns']) /
                                  1_000_000_000, 3)),
                        'max_native_gap_seconds': round(
                            stage['max_native_gap_ns'] / 1_000_000_000, 3),
                        'max_receipt_gap_seconds': round(
                            stage['max_receipt_gap_ns'] / 1_000_000_000, 3),
                    }
                per_source.append({
                    'source_id': source_id,
                    'camera_id': source['camera_id'],
                    'source_generation': source['generation'],
                    'generation_transitions': source['generation_transitions'],
                    'native_monotonic_ns': source['native_monotonic_ns'],
                    'host_receipt_monotonic_ns': source['last_receipt_monotonic_ns'],
                    'stages': stage_rows,
                })
            violations = self.violations(now_ns)
            observation_coverage = (self.observation_started_ns is not None and
                                    all_sources_seen and all_stages_advanced and
                                    not violations and self.records_rejected == 0 and
                                    self.generation_events_dropped == 0)
            return {
                'clock_domain': 'CLOCK_MONOTONIC',
                'freshness_limit_seconds': self.max_age_ns / 1_000_000_000,
                'observation_started_monotonic_ns': self.observation_started_ns,
                'records_accepted': self.records_accepted,
                'records_rejected': self.records_rejected,
                'rejected_by_reason': dict(self.rejected_by_reason),
                'generation_transitions': self.generation_transitions,
                'generation_events_dropped': self.generation_events_dropped,
                'generation_events': list(self.events),
                'max_native_stage_gap_seconds': round(
                    max_native_gap_ns / 1_000_000_000, 3),
                'max_host_receipt_stage_gap_seconds': round(
                    max_receipt_gap_ns / 1_000_000_000, 3),
                'all_six_sources_seen': all_sources_seen,
                'all_stages_advanced_during_observation': all_stages_advanced,
                'current_violations': violations,
                'complete': observation_coverage,
                'sources': per_source,
            }


def operational_acceptance(*, pipeline, cleanup_ok, launcher_exit_code,
                            planned_completion, observation_complete,
                            stage_progress_complete, output_evidence_complete,
                            qt_composite_complete, runtime_image_verified=None):
    """Keep operational endurance separate from pixel lineage and overlays."""
    inputs = {
        'fix7c_pipeline_selected': pipeline == 'fix7c',
        'pinned_runtime_image_verified': runtime_image_verified,
        'planned_full_observation': planned_completion and observation_complete,
        'native_six_source_stage_progress': stage_progress_complete,
        'bounded_output_and_persistence_evidence': output_evidence_complete,
        'six_card_qt_composite_paint': qt_composite_complete,
        'launcher_exit_zero': launcher_exit_code == 0,
        'owned_resources_cleaned': cleanup_ok,
    }
    checks = {key: ('PASS' if value is True else 'FAIL' if value is False
                    else 'NOT_OBSERVED') for key, value in inputs.items()}
    verdict = ('PASS' if all(value == 'PASS' for value in checks.values()) else
               'FAIL' if any(value == 'FAIL' for value in checks.values()) else
               'NOT_VERIFIED')
    return {
        'verdict': verdict,
        'checks': checks,
        'source_to_tile_correlation': {
            'verdict': MOSAIC_IDENTITY_VERDICT,
            'source_frame_identity': MOSAIC_IDENTITY_VERDICT,
            'reason': 'Mosaic IPC v4 carries a shared composite sequence; tiler cache pixels are not source-frame-correlated.',
        },
        'detection_overlay_functionality': {
            'verdict': 'NOT_ASSESSED_SEPARATE_FUNCTIONAL_ACCEPTANCE',
            'reason': 'Person-box alignment and tracking-ID visual correctness require a separate functional validation.',
        },
    }


def binary_source_provenance_verdict(*, artifact_hash_matches,
                                    build_id_matches,
                                    source_manifest_matches):
    """Do not infer source provenance from an identified executable alone."""
    evidence = (artifact_hash_matches, build_id_matches, source_manifest_matches)
    if any(value is False for value in evidence):
        return 'FAIL'
    if all(value is True for value in evidence):
        return 'VERIFIED'
    return 'UNKNOWN'


def output_pump_evidence_complete(snapshot, pump_joined, *, stage_snapshot,
                                 lifecycle_snapshot, stage_violations):
    """Require complete records and a native monotonic PLAYING boundary."""
    return bool(
        isinstance(snapshot, dict) and pump_joined and
        snapshot.get('parse_errors') == 0 and
        snapshot.get('oversized_lines') == 0 and
        snapshot.get('partial_lines') == 0 and
        snapshot.get('playing_timestamp_source') == 'native_monotonic_marker' and
        set(snapshot.get('progress_sources', ())) == set(range(6)) and
        isinstance(stage_snapshot, dict) and stage_snapshot.get('complete') is True and
        stage_snapshot.get('records_rejected') == 0 and
        stage_snapshot.get('generation_events_dropped') == 0 and
        isinstance(lifecycle_snapshot, dict) and lifecycle_snapshot.get('events_dropped') == 0 and
        not stage_violations)


def periodic_output_pump_snapshot(snapshot):
    """Persist per-interval counters while reserving event-ring detail for final."""
    if not isinstance(snapshot, dict):
        return None
    scalar_fields = (
        'child_emission_observable', 'child_emission_time_boundary',
        'parent_read_started', 'parent_read_receipt_observable',
        'first_parent_read_monotonic_ns', 'last_parent_read_monotonic_ns',
        'last_parse_completed_monotonic_ns', 'parse_operations', 'max_parse_ms',
        'read_clock_domain', 'direct_pipe_queue_depth_observable',
        'read_gap_semantics', 'bytes_read',
        'lines_read', 'progress_records', 'parse_errors', 'oversized_lines',
        'partial_lines', 'raw_output_retained', 'evidence_loss_count',
        'rotation_count', 'data_gap_count', 'max_read_gap_seconds',
        'max_parent_read_return_gap_seconds',
        'progress_sources', 'playing_seen', 'playing_monotonic_ns',
        'playing_timestamp_source', 'pump_done',
    )
    result = {key: snapshot.get(key) for key in scalar_fields}
    result['latest_progress'] = snapshot.get('latest_progress', [])
    stage = snapshot.get('stage_progress')
    if isinstance(stage, dict):
        result['stage_progress'] = {key: value for key, value in stage.items()
                                    if key != 'generation_events'}
    lifecycle = snapshot.get('source_lifecycle')
    if isinstance(lifecycle, dict):
        result['source_lifecycle'] = {key: value for key, value in lifecycle.items()
                                      if key != 'recent_events'}
    return result


def qt_operational_violations(qt_latest, qt_heartbeat, now_monotonic_ns, *,
                              max_heartbeat_gap_ns=0, rejected_records=0):
    """Validate mosaic reception/paint and UI heartbeat, without source identity."""
    violations = []
    if rejected_records:
        violations.append({'reason': 'qt_telemetry_rejected', 'count': rejected_records})
    for source_id, camera_id in enumerate(EXPECTED_CAMERA_IDS):
        row = qt_latest.get(source_id)
        if not isinstance(row, dict):
            violations.append({'source_id': source_id, 'reason': 'qt_card_missing'})
            continue
        progress_ns = row.get('latest_progress_monotonic_ns')
        sequence = row.get('latest_painted_sequence')
        advances = row.get('new_painted_frames')
        gap_ns = row.get('max_paint_gap_ns')
        if (type(row.get('expected_source_id')) is not int or
                row.get('expected_source_id') != source_id or
                row.get('camera_id') != camera_id or type(sequence) is not int or
                sequence <= 0 or type(progress_ns) is not int or progress_ns <= 0 or
                type(row.get('latest_paint_monotonic_ns')) is not int or
                row.get('latest_paint_monotonic_ns') < progress_ns or
                progress_ns > now_monotonic_ns or type(advances) is not int or
                advances <= 0 or type(gap_ns) is not int or gap_ns < 0):
            violations.append({'source_id': source_id, 'reason': 'qt_card_identity_or_paint_invalid'})
            continue
        if (row.get('paint_scope') != 'qt_tile_widget_paint' or
                row.get('sequence_scope') != 'shared_composite_ipc_sequence' or
                row.get('ipc_identity_scope') != 'composite_mosaic_v4' or
                row.get('source_frame_identity') != MOSAIC_IDENTITY_VERDICT or
                row.get('per_camera_source_freshness') != MOSAIC_IDENTITY_VERDICT):
            violations.append({'source_id': source_id,
                               'reason': 'qt_card_evidence_contract_invalid'})
            continue
        age_ns = now_monotonic_ns - progress_ns
        if age_ns > int(QT_PAINT_STALE_SECONDS * 1_000_000_000):
            violations.append({'source_id': source_id, 'reason': 'qt_card_paint_stale',
                               'age_ns': age_ns})
        if gap_ns > int(QT_PAINT_STALE_SECONDS * 1_000_000_000):
            violations.append({'source_id': source_id, 'reason': 'qt_card_max_paint_gap_exceeded',
                               'gap_ns': gap_ns})
    heartbeat_ns = qt_heartbeat.get('heartbeat_monotonic_ns') if isinstance(qt_heartbeat, dict) else None
    tick_count = qt_heartbeat.get('event_loop_tick_count') if isinstance(qt_heartbeat, dict) else None
    per_camera = qt_heartbeat.get('per_camera') if isinstance(qt_heartbeat, dict) else None
    if (type(heartbeat_ns) is not int or heartbeat_ns <= 0 or
            heartbeat_ns > now_monotonic_ns or type(tick_count) is not int or
            tick_count <= 0 or not isinstance(per_camera, dict) or
            set(per_camera) != set(EXPECTED_CAMERA_IDS)):
        violations.append({'reason': 'qt_heartbeat_missing_or_invalid'})
    else:
        heartbeat_age_ns = now_monotonic_ns - heartbeat_ns
        max_tick_gap_ns = qt_heartbeat.get('max_frame_tick_gap_ns')
        if type(max_tick_gap_ns) is not int or max_tick_gap_ns < 0:
            violations.append({'reason': 'qt_event_loop_gap_invalid'})
        elif max_tick_gap_ns > int(QT_PAINT_STALE_SECONDS * 1_000_000_000):
            violations.append({'reason': 'qt_event_loop_gap_exceeded',
                               'gap_ns': max_tick_gap_ns})
        if heartbeat_age_ns > int(QT_PAINT_STALE_SECONDS * 1_000_000_000):
            violations.append({'reason': 'qt_heartbeat_stale', 'age_ns': heartbeat_age_ns})
    if max_heartbeat_gap_ns > int(QT_PAINT_STALE_SECONDS * 1_000_000_000):
        violations.append({'reason': 'qt_heartbeat_gap_exceeded',
                           'gap_ns': max_heartbeat_gap_ns})
    return violations


def ingest_qt_rows(rows, qt_latest, qt_heartbeat, heartbeat_last_ns,
                   heartbeat_max_gap_ns):
    """Accept ordered, correctly mapped Qt summaries and heartbeat rows."""
    rejected = 0
    for row in rows:
        if row.get('type') == 'qt_card_presentation_summary':
            source_id = row.get('expected_source_id')
            if (type(source_id) is not int or not 0 <= source_id < 6 or
                    row.get('camera_id') != EXPECTED_CAMERA_IDS[source_id]):
                rejected += 1
                continue
            previous = qt_latest.get(source_id)
            if isinstance(previous, dict):
                old_sequence = previous.get('latest_painted_sequence')
                new_sequence = row.get('latest_painted_sequence')
                old_progress = previous.get('latest_progress_monotonic_ns')
                new_progress = row.get('latest_progress_monotonic_ns')
                if (type(old_sequence) is int and type(new_sequence) is int and
                        new_sequence <= old_sequence) or (
                        type(old_progress) is int and type(new_progress) is int and
                        new_progress <= old_progress):
                    rejected += 1
                    continue
            qt_latest[source_id] = row
        elif row.get('type') == 'qt_ui_heartbeat':
            heartbeat_ns = row.get('heartbeat_monotonic_ns')
            tick_count = row.get('event_loop_tick_count')
            max_tick_gap = row.get('max_frame_tick_gap_ns')
            per_camera = row.get('per_camera')
            if (type(heartbeat_ns) is not int or heartbeat_ns <= 0 or
                    type(tick_count) is not int or tick_count <= 0 or
                    type(max_tick_gap) is not int or max_tick_gap < 0 or
                    not isinstance(per_camera, dict) or
                    set(per_camera) != set(EXPECTED_CAMERA_IDS) or
                    (heartbeat_last_ns is not None and heartbeat_ns <= heartbeat_last_ns)):
                rejected += 1
                continue
            if heartbeat_last_ns is not None:
                heartbeat_max_gap_ns = max(heartbeat_max_gap_ns,
                                           heartbeat_ns - heartbeat_last_ns)
            heartbeat_last_ns = heartbeat_ns
            qt_heartbeat = row
    return qt_heartbeat, heartbeat_last_ns, heartbeat_max_gap_ns, rejected


def compact_qt_cards(qt_latest):
    """Persist bounded per-card Qt paint evidence, without image or source claims."""
    numeric_fields = (
        'latest_painted_sequence', 'latest_paint_monotonic_ns',
        'latest_progress_monotonic_ns', 'new_painted_frames', 'duplicate_paints',
        'out_of_order_sequences', 'max_paint_gap_ns', 'stale_intervals',
        'current_stale_age_ns', 'max_stale_duration_ns',
    )
    output = []
    for source_id, camera_id in enumerate(EXPECTED_CAMERA_IDS):
        row = qt_latest.get(source_id)
        if not isinstance(row, dict):
            output.append({'expected_source_id': source_id, 'camera_id': camera_id,
                           'observed': False,
                           'source_frame_identity': MOSAIC_IDENTITY_VERDICT})
            continue
        card = {'expected_source_id': source_id, 'camera_id': camera_id,
                'observed': True, 'paint_scope': 'qt_tile_widget_paint',
                'sequence_scope': 'shared_composite_ipc_sequence',
                'source_frame_identity': MOSAIC_IDENTITY_VERDICT}
        for key in numeric_fields:
            value = row.get(key)
            card[key] = value if type(value) is int and value >= 0 else None
        output.append(card)
    return output


class BoundedOutputPump:
    """Drain a child pipe without retaining raw output or blocking the child."""
    def __init__(self, stream, *, ring_capacity=PUMP_RING_CAPACITY):
        self.stream = stream
        self.lock = threading.Lock()
        self.thread = None
        self.done = threading.Event()
        self.first_read_mono = None
        self.last_read_mono = None
        self.first_read_monotonic_ns = None
        self.last_read_monotonic_ns = None
        self.max_read_gap = 0.0
        self.max_parse_ms = 0.0
        self.last_parse_monotonic_ns = None
        self.parse_operations = 0
        self.bytes_read = 0
        self.lines_read = 0
        self.progress_records = 0
        self.parse_errors = 0
        self.oversized_lines = 0
        self.partial_lines = 0
        self.persistence_failures = 0
        self.latest_progress = {}
        self.first_progress_mono = {}
        self.last_progress_mono = {}
        self.playing_seen = False
        self.playing_monotonic_ns = None
        self.playing_timestamp_source = None
        self.stage_progress = NativeStageProgressLedger()
        self.source_lifecycle_events = deque(maxlen=SOURCE_EVENT_RING_CAPACITY)
        self.source_lifecycle_observed = 0
        self.source_lifecycle_dropped = 0
        self.source_reconnect_events = 0
        self.events = deque(maxlen=ring_capacity)

    def start(self):
        self.thread = threading.Thread(target=self._run, name='six-soak-output-pump', daemon=True)
        self.thread.start()

    def _record(self, event):
        with self.lock:
            self.events.append(event)

    def _progress(self, line, now, now_ns):
        if not line.startswith('SIX_PROGRESS '):
            if line.startswith('SIX_PIPELINE '):
                try:
                    event = json.loads(line[len('SIX_PIPELINE '):])
                except (ValueError, TypeError):
                    self.parse_errors += 1
                    return
                if (isinstance(event, dict) and event.get('status') == 'playing' and
                        not self.playing_seen):
                    self.playing_seen = True
                    event_ns = event.get('monotonic_ns')
                    if type(event_ns) is int and event_ns > 0 and event_ns <= now_ns:
                        self.playing_monotonic_ns = event_ns
                        self.playing_timestamp_source = 'native_monotonic_marker'
                    elif self.playing_monotonic_ns is None:
                        self.playing_monotonic_ns = now_ns
                        self.playing_timestamp_source = 'host_receipt_fallback'
                    self.stage_progress.begin_observation(self.playing_monotonic_ns)
                self._record({'kind': 'pipeline', 'status': event.get('status') if isinstance(event, dict) else None})
            elif line.startswith('SIX_SOURCE_STATE ') or line.startswith('SIX_SOURCE_EVENT '):
                prefix, _, payload = line.partition(' ')
                try:
                    event = json.loads(payload)
                except (ValueError, TypeError):
                    self.parse_errors += 1
                    return
                if not isinstance(event, dict):
                    self.parse_errors += 1
                    return
                source_id = event.get('source_id')
                generation = event.get('source_generation')
                native_ns = event.get('monotonic_ns')
                camera_id = event.get('camera_id')
                value = event.get('state') if prefix == 'SIX_SOURCE_STATE' else event.get('event')
                allowed = ({'online', 'reconnecting', 'offline'} if prefix == 'SIX_SOURCE_STATE'
                           else {'warning', 'error', 'eos', 'timeout', 'reconnecting',
                                 'reconnect_attempt_exceeded'})
                if (type(source_id) is not int or not 0 <= source_id < 6 or
                        camera_id != EXPECTED_CAMERA_IDS[source_id] or
                        type(generation) is not int or generation < 0 or
                        type(native_ns) is not int or native_ns <= 0 or
                        value not in allowed):
                    self.parse_errors += 1
                    return
                safe_event = {
                    'kind': prefix,
                    'event': value,
                    'source_id': source_id,
                    'camera_id': camera_id,
                    'source_generation': generation,
                    'native_monotonic_ns': native_ns,
                    'host_receipt_monotonic_ns': now_ns,
                }
                with self.lock:
                    self.source_lifecycle_observed += 1
                    if len(self.source_lifecycle_events) == self.source_lifecycle_events.maxlen:
                        self.source_lifecycle_dropped += 1
                    self.source_lifecycle_events.append(safe_event)
                    if value == 'reconnecting' or value == 'reconnect_attempt_exceeded':
                        self.source_reconnect_events += 1
            return
        try:
            value = json.loads(line[len('SIX_PROGRESS '):])
        except (ValueError, TypeError):
            self.parse_errors += 1
            return
        source_id = value.get('source_id') if isinstance(value, dict) else None
        if (type(source_id) is not int or not 0 <= source_id < PUMP_MAX_PROGRESS_SOURCES or
                not self.stage_progress.ingest(value, now_ns)):
            self.parse_errors += 1
            return
        compact = compact_progress(value)
        self.progress_records += 1
        self.latest_progress[source_id] = compact
        self.first_progress_mono.setdefault(source_id, now)
        self.last_progress_mono[source_id] = now

    def _run(self):
        try:
            while True:
                raw = self.stream.readline(PUMP_MAX_LINE_BYTES)
                if not raw:
                    break
                now = time.monotonic()
                now_ns = time.monotonic_ns()
                with self.lock:
                    if self.first_read_mono is None:
                        self.first_read_mono = now
                        self.first_read_monotonic_ns = now_ns
                    elif self.last_read_mono is not None:
                        self.max_read_gap = max(self.max_read_gap, now - self.last_read_mono)
                    self.last_read_mono = now
                    self.last_read_monotonic_ns = now_ns
                    self.bytes_read += len(raw)
                    self.lines_read += 1
                if len(raw) >= PUMP_MAX_LINE_BYTES and not raw.endswith(b'\n'):
                    self.oversized_lines += 1
                    while raw and not raw.endswith(b'\n'):
                        raw = self.stream.readline(PUMP_MAX_LINE_BYTES)
                        self.bytes_read += len(raw)
                    continue
                if not raw.endswith(b'\n'):
                    self.partial_lines += 1
                try:
                    line = raw.decode('utf-8', 'strict').rstrip('\r\n')
                except UnicodeDecodeError:
                    self.parse_errors += 1
                    continue
                parse_started_ns = time.monotonic_ns()
                self._progress(line, now, now_ns)
                parse_completed_ns = time.monotonic_ns()
                with self.lock:
                    self.parse_operations += 1
                    self.last_parse_monotonic_ns = parse_completed_ns
                    self.max_parse_ms = max(
                        self.max_parse_ms,
                        (parse_completed_ns - parse_started_ns) / 1_000_000.0)
        except (OSError, ValueError):
            self.parse_errors += 1
        finally:
            self.done.set()

    def snapshot(self):
        with self.lock:
            return {
                'child_emission_observable': False,
                'child_emission_time_boundary': 'UNOBSERVABLE_FROM_PARENT_PIPE',
                'parent_read_started': self.first_read_mono is not None,
                'parent_read_receipt_observable': True,
                'first_parent_read_monotonic_ns': self.first_read_monotonic_ns,
                'last_parent_read_monotonic_ns': self.last_read_monotonic_ns,
                'last_parse_completed_monotonic_ns': self.last_parse_monotonic_ns,
                'parse_operations': self.parse_operations,
                'max_parse_ms': round(self.max_parse_ms, 3),
                'read_clock_domain': 'CLOCK_MONOTONIC',
                'direct_pipe_queue_depth_observable': False,
                'read_gap_semantics': ('gap between parent readline return timestamps; '
                                       'does not distinguish child silence from a blocked read'),
                'bytes_read': self.bytes_read, 'lines_read': self.lines_read,
                'progress_records': self.progress_records,
                'parse_errors': self.parse_errors,
                'oversized_lines': self.oversized_lines,
                'partial_lines': self.partial_lines,
                'raw_output_retained': False,
                'evidence_loss_count': self.parse_errors + self.oversized_lines,
                'rotation_count': 0,
                'data_gap_count': self.parse_errors + self.oversized_lines,
                'max_read_gap_seconds': round(self.max_read_gap, 3),
                'max_parent_read_return_gap_seconds': round(self.max_read_gap, 3),
                'latest_progress': [self.latest_progress[k] for k in sorted(self.latest_progress)],
                'progress_sources': sorted(self.latest_progress),
                'stage_progress': self.stage_progress.snapshot(),
                'source_lifecycle': {
                    'events_observed': self.source_lifecycle_observed,
                    'events_dropped': self.source_lifecycle_dropped,
                    'reconnect_events_observed': self.source_reconnect_events,
                    'recent_events': list(self.source_lifecycle_events),
                },
                'playing_seen': self.playing_seen,
                'playing_monotonic_ns': self.playing_monotonic_ns,
                'playing_timestamp_source': self.playing_timestamp_source,
                'recent_events': list(self.events),
                'pump_done': self.done.is_set(),
            }

    def join(self, timeout):
        if self.thread is not None:
            self.thread.join(timeout)
        return self.done.is_set()


def sample(data, elapsed):
    api_url, ml_url = local_health_urls()
    a_status, a = health(api_url)
    m_status, m = health(ml_url)
    allowed = ('monitoring_status', 'analytics_status', 'six_camera_readiness', 'shared_pipeline_status')
    ml = {k: m.get(k) for k in allowed}
    ml.update(http=m_status)
    permitted = ('camera_id', 'online', 'current_state', 'decode_fps',
                 'tracker_fps', 'decoded_fps', 'source_fps', 'tracking_fps',
                 'age_since_last_decoded_frame_ms', 'age_since_last_pgie_frame_ms',
                 'age_since_last_tracker_output_ms', 'age_since_last_preview_ms')
    raw_cameras = m.get('cameras', [])
    ml['cameras'] = [{key: row[key] for key in permitted if key in row
                      and isinstance(row[key], (str, int, float, bool, type(None)))}
                     for row in raw_cameras if isinstance(row, dict)] if isinstance(raw_cameras, list) else []
    monitor_fd_count = fd_count(data.get('monitor_pid'))
    baseline_fd_count = data.get('monitor_fd_baseline')
    return {'type': 'health', 'utc': timestamp(), 'elapsed_seconds': round(elapsed, 2),
            'api_http': a_status, 'api_ml_accessible': a.get('ml_accessible'),
            'ml': ml, 'gpu': gpu_stats(), 'host': host_stats(),
            'disk_free_bytes': disk_free_bytes(),
            'monitor_fd_count': monitor_fd_count,
            'monitor_fd_growth': (monitor_fd_count - baseline_fd_count
                                  if isinstance(monitor_fd_count, int)
                                  and isinstance(baseline_fd_count, int) else None),
            'launcher_log_bytes': (log_size(Path(data['run_dir']) / 'launcher.log')
                                  if data.get('run_dir') else None),
            'monitor_alive': proc_ticks(data.get('monitor_pid')) == data.get('monitor_ticks')}


def supervise(run_id):
    data = load_state()
    if data is None or data['run_id'] != run_id:
        raise RuntimeError('run identity mismatch')
    if data['state'] != 'starting':
        raise RuntimeError('run not in starting state')
    report = data['report']
    shutdown_requested = {'reason': None}

    def on_signal(signum, _frame):
        shutdown_requested['reason'] = 'systemd_stop' if signum == signal.SIGTERM else 'interrupt'

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, on_signal)
    started = time.monotonic()
    # New runs carry an absolute monotonic deadline established before
    # preflight. Keep the legacy relative fallback for old/incomplete state.
    deadline_mono = data.get('overall_deadline_mono', data.get('deadline_mono'))
    if not isinstance(deadline_mono, (int, float)):
        deadline_mono = started + NORMAL_STOP + SYSTEMD_STOP
    stop_cutoff = deadline_mono - SYSTEMD_STOP
    startup_deadline = data.get('startup_deadline_mono', started + STARTUP_ALLOWANCE_SECONDS)
    playing_started = data.get('playing_started_mono')
    playing_started_ns = (int(playing_started * 1_000_000_000)
                          if isinstance(playing_started, (int, float)) else None)
    log_offset = 0
    progress_offset = 0
    progress_pending = b''
    progress_latest = {}
    progress_last_receipt = None
    progress_max_gap = 0.0
    delivery = DeliveryLedger()
    output_pump = None
    qt_path = Path(data['run_dir']) / 'qt-presentation.jsonl' if data.get('pipeline') == 'fix7c' else None
    qt_offset = 0
    qt_latest = {}
    qt_heartbeat = None
    qt_heartbeat_last_ns = None
    qt_heartbeat_max_gap_ns = 0
    qt_rejected_records = 0
    qt_parser_stats = {'malformed_rows': 0, 'oversized_rows': 0,
                       'read_failures': 0}
    qt_read_failures_after_grace = 0
    qt_readable = qt_path is None
    child = None
    rc = None
    last_sample = -SAMPLE_SECONDS
    last_hour = 0
    final_reason = 'unknown'
    stage_failure_details = []
    qt_failure_details = []
    acceptance_cutoff_ns = None
    acceptance_pump_snapshot = None
    try:
        env = os.environ.copy()
        if data.get('pipeline') == 'fix7c':
            data['candidate_hash_verified'] = False
            data['candidate_hash_rechecked_before_launch'] = False
            data['candidate_build_id_verified'] = False
            data['runtime_image_pin_verified'] = False
            save_state(data)
            verified = verify_parity_artifacts()
            runtime_image = verify_parity_runtime_image()
            data['candidate_hash_verified'] = True
            data['candidate_hash_rechecked_before_launch'] = True
            data['candidate_build_id'] = verified['build_id']
            data['candidate_build_id_verified'] = True
            data['runtime_image_pin_verified'] = True
            data['runtime_image_config_id'] = runtime_image['image_config_id']
            save_state(data)
            append(report, {'type': 'candidate_artifacts_verified', 'utc': timestamp(),
                            **verified,
                            'source_manifest_sha256': None,
                            'source_provenance': 'UNKNOWN',
                            'runtime_image': runtime_image})
            env.update({'SIX_LIVE_PROJECT_ROOT': str(ROOT),
                        'SIX_LIVE_SUPPRESS_SHUTDOWN_PAUSE': '1',
                        'PYTHONPATH': str(ROOT) + (os.pathsep + env['PYTHONPATH']
                                                    if env.get('PYTHONPATH') else '')})
            launch = parity_command(data['run_dir'])
        else:
            launch = ['bash', str(MONITOR), 'start']
        with (Path(data['run_dir']) / 'launcher.log').open('ab', buffering=0) as logfile:
            child = subprocess.Popen(launch, cwd=ROOT, env=env,
                                     stdin=subprocess.DEVNULL,
                                     stdout=subprocess.PIPE if data.get('pipeline') == 'fix7c' else logfile,
                                     stderr=subprocess.STDOUT, start_new_session=True)
            if data.get('pipeline') == 'fix7c':
                output_pump = BoundedOutputPump(child.stdout)
                output_pump.start()
            data.update(state='running', supervisor_pid=os.getpid(),
                        supervisor_ticks=proc_ticks(os.getpid()), monitor_pid=child.pid,
                        monitor_ticks=proc_ticks(child.pid))
            data['monitor_fd_baseline'] = fd_count(child.pid)
            save_state(data)
            append(report, {'type': 'monitor_started', 'utc': timestamp(),
                            'pid': child.pid, 'monitor_ticks': data['monitor_ticks']})
            while True:
                elapsed = time.monotonic() - started
                log_path = Path(data['run_dir']) / 'launcher.log'
                log_offset, saw_playing, log_read_ok = consume_lifecycle_markers(log_path, log_offset)
                parse_started = time.monotonic()
                if output_pump is not None:
                    pump_snapshot = output_pump.snapshot()
                    saw_playing = pump_snapshot['playing_seen']
                    progress_records = []
                    progress_read_ok = True
                else:
                    pump_snapshot = None
                    progress_offset, progress_pending, progress_records, progress_read_ok = consume_progress_records(
                        log_path, progress_offset, progress_pending)
                if output_pump is None:
                    delivery.received(time.monotonic(), len(progress_records),
                                      (time.monotonic() - parse_started) * 1000.0)
                receipt_now = time.monotonic()
                if progress_records:
                    if progress_last_receipt is not None:
                        progress_max_gap = max(progress_max_gap, receipt_now - progress_last_receipt)
                    progress_last_receipt = receipt_now
                    for progress_record in progress_records:
                        progress_latest[progress_record['source_id']] = compact_progress(progress_record)
                if saw_playing and playing_started is None:
                    playing_started_ns = (pump_snapshot.get('playing_monotonic_ns')
                                          if pump_snapshot is not None else None)
                    if type(playing_started_ns) is not int or playing_started_ns <= 0:
                        playing_started_ns = time.monotonic_ns()
                    playing_started = playing_started_ns / 1_000_000_000
                    data['playing_started_mono'] = playing_started
                    data['playing_started_epoch'] = time.time()
                    save_state(data)
                    append(report, {'type': 'native_playing_started', 'utc': timestamp(),
                                    'elapsed_seconds': round(playing_started - started, 3),
                                    'monotonic_ns': playing_started_ns,
                                    'timestamp_source': (pump_snapshot.get('playing_timestamp_source')
                                                         if pump_snapshot is not None else
                                                         'host_log_receipt')})
                if pump_snapshot is not None:
                    progress_latest = {row['source_id']: row for row in pump_snapshot['latest_progress']}
                    progress_max_gap = pump_snapshot['stage_progress'][
                        'max_host_receipt_stage_gap_seconds']
                if qt_path is not None:
                    qt_offset, qt_rows, qt_readable = consume_qt_records(
                        qt_path, qt_offset, stats=qt_parser_stats)
                    qt_heartbeat, qt_heartbeat_last_ns, qt_heartbeat_max_gap_ns, rejected = (
                        ingest_qt_rows(qt_rows, qt_latest, qt_heartbeat,
                                       qt_heartbeat_last_ns, qt_heartbeat_max_gap_ns))
                    qt_rejected_records += rejected
                    if (playing_started is not None and
                            time.monotonic() - playing_started >= QT_STARTUP_GRACE_SECONDS and
                            not qt_readable):
                        qt_read_failures_after_grace += 1
                snapshot_owner(data)
                rc = child.poll()
                if rc is not None:
                    final_reason = 'monitor_exited'
                    break
                if shutdown_requested['reason']:
                    final_reason = shutdown_requested['reason']
                    break
                if elapsed - last_sample >= SAMPLE_SECONDS and not session_ready()[0]:
                    final_reason = 'x11_session_lost'
                    break
                if time.monotonic() >= stop_cutoff:
                    final_reason = ('automatic_deadline' if playing_started is not None
                                    and time.monotonic() - playing_started >= PLAYING_OBSERVATION_SECONDS
                                    else 'overall_deadline_exceeded')
                    break
                if playing_started is None and time.monotonic() >= startup_deadline:
                    final_reason = 'native_playing_not_reached'
                    break
                if (playing_started_ns is not None and output_pump is not None and
                        time.monotonic_ns() - playing_started_ns >=
                        int(NATIVE_PROGRESS_STALE_SECONDS * 1_000_000_000)):
                    stage_failure_details = output_pump.stage_progress.violations(
                        time.monotonic_ns())
                    if stage_failure_details:
                        final_reason = 'native_stage_progress_invalid'
                        break
                if (playing_started is not None and
                        time.monotonic() - playing_started >= QT_STARTUP_GRACE_SECONDS and
                        qt_path is not None):
                    now_ns = time.monotonic_ns()
                    qt_failure_details = qt_operational_violations(
                        qt_latest, qt_heartbeat, now_ns,
                        max_heartbeat_gap_ns=qt_heartbeat_max_gap_ns,
                        rejected_records=(qt_rejected_records +
                                          qt_parser_stats['malformed_rows'] +
                                          qt_parser_stats['oversized_rows'] +
                                          qt_read_failures_after_grace))
                    if qt_failure_details:
                        final_reason = 'qt_presentation_stale'
                        break
                if (playing_started is not None and
                        time.monotonic() - playing_started >= PLAYING_OBSERVATION_SECONDS):
                    final_reason = 'automatic_deadline'
                    break
                if elapsed - last_sample >= SAMPLE_SECONDS:
                    row = sample(data, elapsed)
                    row['native_playing_elapsed_seconds'] = (
                        round(time.monotonic() - playing_started, 2)
                        if playing_started is not None else None)
                    row['launcher_log_readable'] = log_read_ok
                    row['native_progress_readable'] = progress_read_ok
                    row['native_progress_records'] = (pump_snapshot['progress_records']
                                                      if pump_snapshot is not None else len(progress_records))
                    row[('native_stage_advance_host_receipt_gap_seconds'
                         if output_pump is not None else
                         'native_progress_record_host_receipt_gap_seconds')] = round(
                             progress_max_gap, 3)
                    row['native_progress'] = [progress_latest[k] for k in sorted(progress_latest)]
                    row['delivery'] = delivery.snapshot()
                    if pump_snapshot is not None:
                        periodic_pump = periodic_output_pump_snapshot(pump_snapshot)
                        row['output_pump'] = periodic_pump
                        row['native_stage_progress'] = periodic_pump['stage_progress']
                        row['source_lifecycle'] = periodic_pump['source_lifecycle']
                    if qt_path is not None:
                        row['qt_presentation'] = {
                            'telemetry_readable': qt_readable,
                            'cards_observed': sorted(k for k in qt_latest if isinstance(k, int)),
                            'heartbeat_observed': qt_heartbeat is not None,
                            'heartbeat_max_gap_seconds': round(
                                qt_heartbeat_max_gap_ns / 1_000_000_000, 3),
                            'stale_threshold_seconds': QT_PAINT_STALE_SECONDS,
                            'startup_grace_seconds': QT_STARTUP_GRACE_SECONDS,
                            'parser_stats': dict(qt_parser_stats),
                            'rejected_records': qt_rejected_records,
                            'source_frame_identity': MOSAIC_IDENTITY_VERDICT,
                            'per_camera_source_freshness': MOSAIC_IDENTITY_VERDICT,
                            'presentation_scope': 'qt_tile_paint_of_shared_composite',
                            'source_frame_identity_verified': False,
                            'cards': compact_qt_cards(qt_latest),
                            'current_violations': qt_failure_details,
                        }
                    persist_started = time.monotonic()
                    append(report, row)
                    persist_completed = time.monotonic()
                    delivery.persisted(
                        persist_completed,
                        (persist_completed - persist_started) * 1000.0,
                        started=persist_started)
                    last_sample = elapsed
                    hour = int(elapsed // 3600)
                    if hour > last_hour:
                        append(report, {'type': 'hourly', 'utc': timestamp(),
                                        'hour': hour, 'last_readiness': row['ml'].get('six_camera_readiness')})
                        last_hour = hour
                    if row.get('disk_free_bytes') is not None and row['disk_free_bytes'] < MIN_FREE_BYTES:
                        final_reason = 'disk_space_low'
                        break
                    if (row.get('monitor_fd_growth') is not None
                            and row['monitor_fd_growth'] > FD_GROWTH_LIMIT):
                        final_reason = 'monitor_fd_growth_exceeded'
                        break
                    if (row.get('launcher_log_bytes') is not None and
                            row['launcher_log_bytes'] > LAUNCHER_LOG_MAX_BYTES):
                        final_reason = 'launcher_log_size_exceeded'
                        break
                time.sleep(0.5)
    except BaseException as exc:
        final_reason = 'supervisor_exception'
        append(report, {'type': 'error', 'utc': timestamp(), 'kind': type(exc).__name__})
    acceptance_cutoff_ns = time.monotonic_ns()
    acceptance_pump_snapshot = (output_pump.snapshot()
                                if output_pump is not None else None)
    if (output_pump is not None and playing_started_ns is not None and
            not stage_failure_details):
        stage_failure_details = output_pump.stage_progress.violations(
            acceptance_cutoff_ns)
    if qt_path is not None and playing_started_ns is not None:
        qt_failure_details = qt_operational_violations(
            qt_latest, qt_heartbeat, acceptance_cutoff_ns,
            max_heartbeat_gap_ns=qt_heartbeat_max_gap_ns,
            rejected_records=(qt_rejected_records +
                              qt_parser_stats['malformed_rows'] +
                              qt_parser_stats['oversized_rows'] +
                              qt_read_failures_after_grace))
    if child is not None:
        result = cleanup(data, reason=final_reason)
        pump_complete = output_pump.join(5) if output_pump is not None else True
        pump_snapshot = output_pump.snapshot() if output_pump is not None else None
        try:
            rc = child.wait(timeout=12)
        except subprocess.TimeoutExpired:
            result['ok'] = False
    else:
        result = {'ok': False, 'reason': final_reason, 'failure': 'monitor_not_started'}
    observed_playing_seconds = (
        max(0.0, (acceptance_cutoff_ns - playing_started_ns) / 1_000_000_000)
        if playing_started_ns is not None else None)
    observation_complete = (playing_started_ns is not None and
                            final_reason == 'automatic_deadline' and
                            observed_playing_seconds >= PLAYING_OBSERVATION_SECONDS)
    pump_evidence_complete = True
    if data.get('pipeline') == 'fix7c':
        stage_snapshot = (acceptance_pump_snapshot.get('stage_progress')
                          if acceptance_pump_snapshot is not None else None)
        lifecycle_snapshot = (pump_snapshot.get('source_lifecycle')
                              if pump_snapshot is not None else None)
        pump_evidence_complete = output_pump_evidence_complete(
            pump_snapshot, output_pump is not None and pump_complete,
            stage_snapshot=stage_snapshot,
            lifecycle_snapshot=lifecycle_snapshot,
            stage_violations=stage_failure_details)
    qt_complete = False
    if qt_path is not None:
        qt_complete = (qt_readable and not qt_failure_details and
                       qt_rejected_records == 0 and
                       qt_parser_stats['malformed_rows'] == 0 and
                       qt_parser_stats['oversized_rows'] == 0 and
                       qt_read_failures_after_grace == 0)
    operational = operational_acceptance(
        pipeline=data.get('pipeline'),
        cleanup_ok=bool(result.get('ok')),
        launcher_exit_code=rc,
        planned_completion=final_reason == 'automatic_deadline',
        observation_complete=observation_complete,
        stage_progress_complete=(pump_evidence_complete if data.get('pipeline') == 'fix7c'
                                 else None),
        output_evidence_complete=(pump_evidence_complete if data.get('pipeline') == 'fix7c'
                                  else None),
        qt_composite_complete=(qt_complete if qt_path is not None else None),
        runtime_image_verified=(data.get('runtime_image_pin_verified')
                                if data.get('pipeline') == 'fix7c' else None),
    )
    good = operational['verdict'] == 'PASS'
    final_record = {'type': 'final', 'utc': timestamp(), 'reason': final_reason,
                    'monitor_exit': rc, 'cleanup': result,
                    'status': 'clean' if good else 'failed',
                    'observation_complete': observation_complete,
                    'pump_evidence_complete': pump_evidence_complete,
                    'native_playing_elapsed_seconds': (round(observed_playing_seconds, 3)
                                                       if observed_playing_seconds is not None else None),
                    'native_progress_sources_observed': sorted(progress_latest),
                    ('native_stage_advance_host_receipt_gap_seconds'
                     if output_pump is not None else
                     'native_progress_record_host_receipt_gap_seconds'): round(
                         progress_max_gap, 3),
                    'native_stage_progress': (
                        acceptance_pump_snapshot.get('stage_progress')
                        if acceptance_pump_snapshot is not None else None),
                    'native_stage_progress_violations': stage_failure_details,
                    'source_lifecycle': (pump_snapshot.get('source_lifecycle')
                                         if pump_snapshot is not None else None),
                    'delivery': delivery.snapshot(),
                    'qt_presentation_observed': (qt_path is not None and
                                                 qt_heartbeat is not None and
                                                 len(qt_latest) == len(EXPECTED_CAMERA_IDS)),
                    'output_pump_stage_trace_observed': False}
    if output_pump is not None:
        final_record['output_pump'] = pump_snapshot
        final_record['output_pump_complete'] = pump_complete
        final_record['output_pump_stage_trace_observed'] = True
    if qt_path is not None:
        final_record['qt_presentation'] = {
            'complete': qt_complete,
            'cards_observed': sorted(k for k in qt_latest if isinstance(k, int)),
            'heartbeat_observed': qt_heartbeat is not None,
            'heartbeat_max_gap_seconds': round(
                qt_heartbeat_max_gap_ns / 1_000_000_000, 3),
            'parser_stats': dict(qt_parser_stats),
            'rejected_records': qt_rejected_records,
            'violations': qt_failure_details,
            'source_frame_identity': MOSAIC_IDENTITY_VERDICT,
            'per_camera_source_freshness': MOSAIC_IDENTITY_VERDICT,
            'presentation_scope': 'qt_tile_paint_of_shared_composite',
            'source_frame_identity_verified': False,
            'stale_threshold_seconds': QT_PAINT_STALE_SECONDS,
            'startup_grace_seconds': QT_STARTUP_GRACE_SECONDS,
            'cards': compact_qt_cards(qt_latest),
        }
    else:
        qt_complete = False
    final_record['qt_presentation_complete'] = qt_complete
    final_record['qt_composite_presentation_complete'] = qt_complete
    final_record['qt_per_camera_source_freshness'] = MOSAIC_IDENTITY_VERDICT
    final_record['qt_source_frame_identity_verified'] = False
    final_record['source_frame_identity'] = MOSAIC_IDENTITY_VERDICT
    final_record['source_to_tile_correlation'] = operational[
        'source_to_tile_correlation']
    final_record['detection_overlay_functionality'] = operational[
        'detection_overlay_functionality']
    final_record['operational_endurance'] = operational
    final_record['operational_endurance_verdict'] = operational['verdict']
    final_record['binary_source_provenance'] = {
        'verdict': binary_source_provenance_verdict(
            artifact_hash_matches=(data.get('candidate_hash_verified')
                                   if data.get('pipeline') == 'fix7c' else None),
            build_id_matches=data.get('candidate_build_id_verified'),
            source_manifest_matches=data.get('candidate_source_manifest_verified')),
        'artifact_sha256': data.get('viewer_sha256'),
        'artifact_hash_pin_verified': data.get('candidate_hash_verified'),
        'artifact_hash_rechecked_before_launch': data.get(
            'candidate_hash_rechecked_before_launch', False),
        'build_id': data.get('candidate_build_id'),
        'build_id_verification_basis': ('exact pinned artifact SHA256'
                                        if data.get('candidate_hash_verified') is True
                                        else 'not_verified'),
        'source_manifest_sha256': data.get('candidate_source_snapshot_sha256'),
        'source_manifest_verified': data.get('candidate_source_manifest_verified'),
    }
    final_record['runtime_image'] = {
        'selected_image': data.get('runtime_image'),
        'selected_repo_digest': (PARITY_IMAGE if data.get('pipeline') == 'fix7c'
                                 else None),
        'configured_tag_metadata': (PARITY_IMAGE_TAG
                                    if data.get('pipeline') == 'fix7c' else None),
        'image_config_id': data.get('runtime_image_config_id'),
        'selection_source': ('platform.image' if data.get('pipeline') == 'fix7c'
                             else None),
        'verified_before_launch': data.get('runtime_image_pin_verified'),
    }
    append(report, final_record)
    data.update(state='stopped' if good else 'failed', stop_reason=final_reason,
                monitor_exit=rc, finished_epoch=time.time())
    save_state(data)
    return 0 if good else 1


def post_stop(run_id):
    data = load_state()
    if data is None or data['run_id'] != run_id:
        return 2
    rows = records(data['report'])
    if any(r.get('type') == 'final' for r in rows):
        return 0
    result = cleanup(data, reason='supervisor_lost', fallback=True)
    append(data['report'], {'type': 'final', 'utc': timestamp(),
                            'reason': 'supervisor_lost', 'cleanup': result, 'status': 'failed'})
    data.update(state='failed', stop_reason='supervisor_lost', finished_epoch=time.time())
    save_state(data)
    return 0 if result['ok'] else 2


def start(*, parity=False):
    fd = locked_control()
    try:
        pipeline = 'fix7c' if parity else 'production'
        requested_mono = time.monotonic()
        requested_epoch = time.time()
        st = load_state()
        if systemd_state() in ('active', 'activating', 'deactivating', 'reloading'):
            raise RuntimeError('soak systemd unit is already active')
        if st and st.get('state') in ('running', 'starting'):
            raise RuntimeError('previous soak has unresolved state; manual inspection required')
        display, xauth = preflight(parity=True) if parity else preflight()
        preflight_elapsed = time.monotonic() - requested_mono
        contract = deadline_contract(requested_mono, requested_epoch, preflight_elapsed)
        runtime_max = contract['runtime_max_seconds']
        run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + secrets.token_hex(5)
        run_dir = RUNTIME / run_id
        run_dir.mkdir(mode=0o700)
        report = run_dir / 'monitor_13h.jsonl'
        report.touch(mode=0o600, exist_ok=False)
        data = {'run_id': run_id, 'state': 'starting', 'pipeline': pipeline,
                'run_dir': str(run_dir),
                'report': str(report), 'started_epoch': requested_epoch,
                'deadline_epoch': contract['deadline_epoch'],
                'deadline_mono': contract['overall_deadline_mono'],
                **contract,
                'viewer_sha256': PARITY_VIEWER_HASH if parity else VIEWER_HASH,
                'monitor_sha256': MONITOR_HASH,
                'candidate_launcher_sha256': PARITY_LAUNCHER_HASH if parity else None,
                'runtime_image': PARITY_IMAGE if parity else None,
                'runtime_image_tag_metadata': PARITY_IMAGE_TAG if parity else None,
                'candidate_hash_verified': True if parity else None,
                'runtime_image_pin_verified': True if parity else None,
                'candidate_hash_rechecked_before_launch': False,
                'candidate_build_id': PARITY_BUILD_ID if parity else None,
                'candidate_build_id_verified': None,
                'candidate_source_manifest_verified': None,
                'candidate_source_snapshot_sha256': None,
                'unit': UNIT}
        save_state(data)
        append(report, {'type': 'start', 'utc': timestamp(), 'run_id': run_id,
                        'overall_limit_seconds': OVERALL_LIMIT_SECONDS,
                        'playing_observation_seconds': PLAYING_OBSERVATION_SECONDS,
                        'startup_allowance_seconds': STARTUP_ALLOWANCE_SECONDS,
                        'runtime_max_seconds': runtime_max,
                        'shutdown_reserve_seconds': SYSTEMD_STOP,
                        'candidate_hash_verified': True if parity else None,
                        'candidate_build_id': PARITY_BUILD_ID if parity else None,
                        'candidate_source_manifest_verified': None,
                        'candidate_build_id_verified': None,
                        'source_provenance_verdict': 'UNKNOWN' if parity else None,
                        'candidate_source_snapshot_sha256': None,
                        'execution_path': ('Fix 7F launcher -> Fix 7C viewer' if parity else
                                           'scripts/six_camera_live/monitor.sh -> services.gpu.runtime.live_launcher --run --monitor'),
                        'pipeline': pipeline,
                        'execution_path_detail': ('Fix 7C viewer + Fix 7F launcher' if parity else
                                                  'monitor.sh -> production live_launcher'),
                        'native_stage_diagnostics_opt_in': parity,
                        'upstream_progress_diagnostics_opt_in': parity,
                        'qt_presentation_acknowledgments_requested': parity,
                        'qt_presentation_acknowledgments_observed': False,
                        'output_pump_stage_trace_requested': parity,
                        'output_pump_stage_trace_persisted': False,
                        'report_budget_bytes': REPORT_MAX_BYTES,
                        'pump_ring_capacity': PUMP_RING_CAPACITY,
                        'pump_max_line_bytes': PUMP_MAX_LINE_BYTES,
                        'raw_launcher_output_retention': 'structured_only' if parity else 'raw_file',
                        'viewer_sha256': PARITY_VIEWER_HASH if parity else VIEWER_HASH,
                        'monitor_sha256': MONITOR_HASH,
                        'candidate_launcher_sha256': PARITY_LAUNCHER_HASH if parity else None,
                        'runtime_image': PARITY_IMAGE if parity else None})
        exe = sys.executable
        command = [
            'systemd-run', '--user', '--collect', f'--unit={UNIT}',
            '--property=Type=exec', '--property=Restart=no',
            '--property=KillMode=mixed',
            f'--property=RuntimeMaxSec={runtime_max}s',
            f'--property=TimeoutStopSec={SYSTEMD_STOP}s',
            '--property=WorkingDirectory=' + str(ROOT),
            '--property=ExecStopPost=' + ' '.join(shlex.quote(x) for x in
                (exe, '-B', str(Path(__file__).resolve()), 'post-stop', run_id)),
            '--setenv=DISPLAY=' + display, '--setenv=XAUTHORITY=' + xauth,
        ]
        if parity:
            command.extend(['--setenv=PYTHONPATH=' + str(ROOT),
                            '--setenv=SIX_LIVE_PROJECT_ROOT=' + str(ROOT),
                            '--setenv=SIX_LIVE_SUPPRESS_SHUTDOWN_PAUSE=1'])
        command.extend([exe, '-B', str(Path(__file__).resolve()), 'run', run_id])
        result = run_cmd(command, timeout=15)
        if result.returncode != 0:
            append(report, {'type': 'error', 'utc': timestamp(),
                            'kind': 'systemd_start_failed', 'message': result.stderr[-400:]})
            data.update(state='failed', finished_epoch=time.time())
            save_state(data)
            raise RuntimeError('transient systemd service launch failed: ' + result.stderr[-200:])
        print(f'START REQUESTED | unit={UNIT}\nReport: {report}\nUse status to confirm running.')
    finally:
        os.close(fd)


def stop():
    fd = locked_control()
    try:
        data = load_state()
        if not data or data.get('state') not in ('starting', 'running'):
            raise RuntimeError('no active soak run')
        if systemd_state() not in ('active', 'activating'):
            raise RuntimeError('systemd unit not active; inspect orphan ownership manually')
        r = run_cmd(['systemctl', '--user', 'stop', UNIT], timeout=SYSTEMD_STOP + 15)
        if r.returncode != 0:
            raise RuntimeError('systemd stop failed; inspect report and unit journal')
        after = load_state()
        print(f'STOP requested | state={after.get("state")} | report={after.get("report")}')
    finally:
        os.close(fd)


def status():
    data = load_state()
    if not data:
        print('No run has been started')
        return
    try:
        active = systemd_state()
    except (OSError, RuntimeError):
        active = 'unknown'
    end_epoch = data.get('finished_epoch')
    if not isinstance(end_epoch, (int, float)):
        end_epoch = time.time()
    elapsed = max(0, end_epoch - data['started_epoch'])
    state = data.get('state')
    if state in ('running', 'starting') and active not in ('active', 'activating'):
        state = 'UNVERIFIED_OR_ORPHANED'
    rows = records(data['report'])
    latest = next((r for r in reversed(rows) if r.get('type') == 'health'), None)
    print(json.dumps({'state': state, 'unit_state': active, 'elapsed_seconds': int(elapsed),
                      'remaining_seconds': max(0, int(OVERALL_LIMIT_SECONDS - elapsed)),
                      'report': data['report'], 'latest_health': latest}, indent=2))


def report():
    data = load_state()
    if not data:
        print('No saved run')
        return
    rows = records(data['report'])
    kinds = {}
    for row in rows:
        kinds[row.get('type', 'unknown')] = kinds.get(row.get('type', 'unknown'), 0) + 1
    print(json.dumps({'file': data['report'], 'records': len(rows),
                      'kinds': kinds, 'last': rows[-1] if rows else None}, indent=2))


def main():
    if len(sys.argv) < 2:
        raise SystemExit('usage: soak_13h.sh {start [--fix7c]|stop|status|report}')
    mode = sys.argv[1]
    if mode == 'run' and len(sys.argv) == 3:
        return supervise(sys.argv[2])
    if mode == 'post-stop' and len(sys.argv) == 3:
        return post_stop(sys.argv[2])
    if mode == 'start' and len(sys.argv) == 3 and sys.argv[2] == '--fix7c':
        try:
            start(parity=True)
        except (RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
            print(f'SOAK FAILED: {exc}', file=sys.stderr)
            return 2
        return 0
    if len(sys.argv) != 2:
        raise SystemExit('unexpected arguments')
    if mode not in ('start', 'stop', 'status', 'report'):
        raise SystemExit('usage: soak_13h.sh {start [--fix7c]|stop|status|report}')
    try:
        {'start': start, 'stop': stop, 'status': status, 'report': report}[mode]()
    except (RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
        print(f'SOAK FAILED: {exc}', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
