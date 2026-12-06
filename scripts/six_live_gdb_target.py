"""Per-process Yama opt-in before exec; used only in the isolated GDB container."""
import ctypes
import os
import sys

# Docker clears effective capabilities for its non-root target user. Allow a
# same-UID debugger for this diagnostic process; do not alter host ptrace_scope.
# Normal DAC/UID, PID namespace, AppArmor and seccomp checks remain in force.
if len(sys.argv) < 2 or sys.argv[1] != '/opt/live/deepstream-app-mosaic':
    raise RuntimeError('refusing an unexpected diagnostic target')
libc = ctypes.CDLL(None, use_errno=True)
if libc.prctl(0x59616D61, ctypes.c_ulong(-1), 0, 0, 0) != 0:
    raise OSError(ctypes.get_errno(), 'per-process diagnostic ptrace permission failed')
os.execv(sys.argv[1], sys.argv[1:])
