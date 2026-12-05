#!/usr/bin/env python3
"""ARGUS entry point — `python main.py` starts the live camera window."""

from __future__ import annotations

import signal
import sys


def _exit_now(code: int = 0) -> None:
    """Exit without running interpreter-teardown of native handles.

    MediaPipe registers an mmap cleanup that can segfault after the
    landmarker has already been closed; skipping teardown is the safe,
    standard workaround for mediapipe CLI tools.
    """
    import os
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    finally:
        os._exit(code)


if __name__ == "__main__":
    signal.signal(signal.SIGINT, lambda *_: _exit_now(130))

    from argus.cli import main as cli_main

    try:
        status = cli_main()
    except SystemExit as exc:
        _exit_now(int(getattr(exc, "code", 0) or 0))
    except Exception:
        import traceback
        traceback.print_exc()
        _exit_now(1)
    _exit_now(status)
