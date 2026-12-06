"""Fail closed before restart if a previous owned container still exists."""
import re
import subprocess
import sys


def names_are_clear(output):
    if len(output) > 262144:
        return False
    names = output.splitlines()
    if len(names) > 4096:
        return False
    for name in names:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
            return False
        if name.startswith("ai-surveillance-six-live-"):
            return False
    return True


def main():
    try:
        result = subprocess.run(["docker", "ps", "-a", "--format", "{{.Names}}"],
                                capture_output=True, text=True, timeout=5, check=False)
    except (OSError, subprocess.SubprocessError):
        result = None
    if result is None or result.returncode != 0 or not names_are_clear(result.stdout):
        print("START BLOCKED: Docker state unavailable or a six-camera container remains; inspect the prior owner.",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
