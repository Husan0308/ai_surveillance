"""Container-local, CPU-only bounded GDB supervisor; invoked only by opt-in helper."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def capture(expected_exe, budget=4.0):
    start = time.monotonic()
    matches = []
    for path in Path('/proc').glob('[0-9]*/exe'):
        try:
            if os.readlink(path) == expected_exe:
                matches.append(path.parent)
        except OSError:
            pass
    if len(matches) != 1:
        raise RuntimeError('TARGET_NOT_UNIQUE')
    target = matches[0]
    identity = (target / 'stat').read_text().rsplit(')', 1)[1].split()[19]
    status = (target / 'status').read_text()
    if '\nTracerPid:\t0\n' not in '\n' + status or '\nState:\tT' in '\n' + status:
        raise RuntimeError('TARGET_ALREADY_TRACED_OR_STOPPED')
    cmd = ['/diag/lib/ld-linux-x86-64.so.2', '--library-path', '/diag/lib',
           '/diag/gdb', '--data-directory=/diag/gdb-data', '-nx', '-batch',
           '-iex', 'set auto-load off', '-iex', 'set debuginfod enabled off',
           '-ex', 'set pagination off', '-ex', 'set print frame-arguments none',
           '-ex', 'set print entry-values no', '-ex', 'set backtrace limit 24',
           '-ex', 'set debug-file-directory /diag/symbols',
           '-ex', f'attach {target.name}', '-ex', 'thread apply all bt',
           '-ex', 'python import time; print("SIX_GDB_DETACH_BEGIN %.9f" % time.monotonic())',
           '-ex', 'detach',
           '-ex', 'python print("SIX_GDB_DETACH_DONE %.9f" % time.monotonic())']
    extension = Path('/diag/rtsp_lock_snapshot.py')
    if extension.is_file():
        import hashlib
        manifest = json.loads(Path('/diag/manifest.json').read_text())
        plugin = Path('/usr/lib/x86_64-linux-gnu/gstreamer-1.0/libgstrtsp.so')
        if hashlib.sha256(plugin.read_bytes()).hexdigest() != manifest['rtsp_plugin_sha256']:
            raise RuntimeError('RTSP_PLUGIN_BUILD_MISMATCH')
        mappings = []
        for line in (target / 'maps').read_text().splitlines():
            if line.rstrip().endswith('/gstreamer-1.0/libgstrtsp.so'):
                fields = line.split()
                mappings.append(dict(address_range=fields[0], file_offset=fields[2]))
        print('SIX_RTSP_MODULE ' + json.dumps(dict(build_id=manifest['rtsp_build_id'], mappings=mappings)), flush=True)
        # One existing snapshot, with typed reads while its threads are stopped.
        position = cmd.index('python import time; print("SIX_GDB_DETACH_BEGIN %.9f" % time.monotonic())') - 1
        cmd[position:position] = ['-ex', 'add-symbol-file /diag/rtsp-mutex-types.o 0',
            '-ex', "python exec(compile(open('/diag/rtsp_lock_snapshot.py').read(), '/diag/rtsp_lock_snapshot.py', 'exec'))"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    timed_out = False
    try:
        output, _ = proc.communicate(timeout=max(.1, budget - 1.0))
    except subprocess.TimeoutExpired:
        timed_out = True
        proc.send_signal(signal.SIGINT)  # Give GDB a chance to finish/detach.
        try:
            output, _ = proc.communicate(timeout=.25)
        except subprocess.TimeoutExpired:
            proc.kill()  # Kernel releases ptrace ownership when debugger exits.
            output, _ = proc.communicate(timeout=.25)
    sys.stdout.write(output.decode(errors='replace')[:524288])
    resumed = False
    tracer = None
    try:
        if ((target / 'stat').read_text().rsplit(')', 1)[1].split()[19] != identity
                or os.readlink(target / 'exe') != expected_exe):
            raise RuntimeError('TARGET_IDENTITY_CHANGED')
        state = (target / 'status').read_text()
        tracer = int(next(s.split(':', 1)[1] for s in state.splitlines() if s.startswith('TracerPid:')))
        if tracer == 0:
            if any(s.startswith('State:') and s.split()[1] in ('T', 't') for s in state.splitlines()):
                os.kill(int(target.name), signal.SIGCONT)
            state = (target / 'status').read_text()
            resumed = not any(s.startswith('State:') and s.split()[1] in ('T', 't') for s in state.splitlines())
    except FileNotFoundError:
        resumed = True  # Native shutdown finished after detachment.
    useful = b'shutdown_wait' in output or b'destroy_pipeline' in output
    lock_complete = None
    if extension.is_file():
        lock_complete = False
        for line in output.decode(errors='replace').splitlines():
            if line.startswith('SIX_RTSP_LOCK_SNAPSHOT '):
                records = json.loads(line[len('SIX_RTSP_LOCK_SNAPSHOT '):])
                lock_complete = any(r.get('owner_gdb_threads') and
                    r.get('function', '').startswith(('gst_rtspsrc_stop', 'gst_rtspsrc_change_state')) for r in records)
    result = dict(lock_snapshot_complete=lock_complete, useful_backtrace=useful, native_pid=int(target.name), gdb_exit=proc.returncode,
                  timed_out=timed_out, tracer_pid=tracer, tracee_resumed=resumed,
                  elapsed_seconds=round(time.monotonic() - start, 6))
    print('SIX_GDB_RESULT ' + json.dumps(result, sort_keys=True), flush=True)
    return 0 if useful and resumed and lock_complete is not False and not timed_out and proc.returncode == 0 else 2


if __name__ == '__main__':
    try:
        sys.exit(capture(sys.argv[1]))
    except Exception as error:
        print('SIX_GDB_FAILURE ' + type(error).__name__ + ':' + str(error), flush=True)
        sys.exit(2)
