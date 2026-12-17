"""Cooperative stop forwarding, including the check/spawn signal race."""

import os
import math
import signal
import subprocess
import time

from .store import StopRequested


def _terminate_group(child, grace_seconds):
    try:
        os.killpg(child.pid, signal.SIGTERM)
    except ProcessLookupError:
        child.wait()
        return
    deadline = time.monotonic() + grace_seconds
    while time.monotonic() < deadline:
        child.poll()  # reap leader even when a descendant ignores TERM
        try:
            os.killpg(child.pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.02)
    try:
        os.killpg(child.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    child.wait()


def supervise(argv, check=lambda: None, *, grace_seconds=5, cwd=None, env=None):
    """argv only; check raises StopRequested. No implicit retries or shell expansion."""
    if not isinstance(argv, list) or not argv or not all(isinstance(a, str) for a in argv):
        raise ValueError("command must be a nonempty argv array")
    if not math.isfinite(grace_seconds) or grace_seconds < 0:
        raise ValueError("grace_seconds must be nonnegative")
    check()
    child = subprocess.Popen(argv, start_new_session=True, cwd=cwd, env=env)
    try:
        check()  # a stop received before Popen returned must still terminate the child
        while child.poll() is None:
            check()
            time.sleep(0.05)
        check()
        return child.returncode
    finally:
        # Also clean descendants of a command whose leader already exited.
        _terminate_group(child, grace_seconds)
