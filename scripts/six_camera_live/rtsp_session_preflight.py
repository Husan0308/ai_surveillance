"""Read-only, fail-closed check for established outbound RTSP/TCP sessions."""
from __future__ import annotations

import subprocess
import sys
from typing import Callable


# ss filter grammar requires the colon before the service port and spaces
# inside the parenthesized expression. Keep argv elements separate so shell
# quoting cannot change the filter.
SS_RTSP_COMMAND = (
    "ss", "-Htn", "state", "established", "( dport = :554 )",
)


def inspect_established_rtsp_sessions(
        run: Callable = subprocess.run) -> tuple[str, ...]:
    """Return matching socket rows; raise when inspection is not trustworthy.

    The returned rows are intended for the caller's decision only. CLI output
    prints counts, not addresses or process details.
    """
    try:
        result = run(SS_RTSP_COMMAND, capture_output=True, text=True, check=False)
    except OSError as exc:
        raise RuntimeError("SS_COMMAND_UNAVAILABLE") from exc
    if getattr(result, "returncode", None) != 0:
        raise RuntimeError("SS_COMMAND_FAILED")
    stdout = getattr(result, "stdout", None)
    stderr = getattr(result, "stderr", None)
    if not isinstance(stdout, str) or not isinstance(stderr, str):
        raise RuntimeError("SS_OUTPUT_INVALID")
    if stderr.strip():
        raise RuntimeError("SS_REPORTED_ERROR")

    rows = tuple(line.strip() for line in stdout.splitlines() if line.strip())
    for row in rows:
        fields = row.split()
        if len(fields) != 5 or fields[0] not in {"ESTAB", "ESTABLISHED"}:
            raise RuntimeError("SS_OUTPUT_MALFORMED")
        if not fields[1].isdigit() or not fields[2].isdigit():
            raise RuntimeError("SS_OUTPUT_MALFORMED")
        # The socket filter should only return a peer whose destination port
        # is 554. Validate that assumption instead of trusting a malformed or
        # ineffective filter result.
        peer_port = fields[4].rsplit(":", 1)
        if len(peer_port) != 2 or not peer_port[1].isdigit() or peer_port[1] != "554":
            raise RuntimeError("SS_FILTER_RESULT_MISMATCH")
    return rows


def main() -> int:
    try:
        rows = inspect_established_rtsp_sessions()
    except RuntimeError as exc:
        print(f"RTSP_PREFLIGHT_ERROR code={exc}", file=sys.stderr, flush=True)
        return 2
    if rows:
        print(f"RTSP_PREFLIGHT_ACTIVE count={len(rows)}", flush=True)
        return 1
    print("RTSP_PREFLIGHT_CLEAR count=0", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
