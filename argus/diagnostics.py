"""Mesh/frozen-build diagnostics — writes a log file beside the executable.

Why this exists: a packaged build can differ from the Python checkout in
ways that break MediaPipe (a missing native library, a stripped package
data file, an excluded import). Historically those failures were swallowed
by the per-face ``except Exception`` in the engine, so the app "ran" with
no mesh and no message.

Every mesh-path failure now lands in ``argus_diagnostics.log`` in a
*user-writable* location: next to the executable when frozen, in the data
directory when running from source. Nothing here prints to the console or
disturbs the GUI; the first occurrence is also surfaced as an in-app toast.

Set ``ARGUS_DEBUG=1`` to also see the same lines on stderr.
"""

from __future__ import annotations

import os
import sys
import time
import traceback
from pathlib import Path

from .config import DATA_DIR

_LOG_FILE: Path | None = None
_SEEN: dict[str, float] = {}
_DEBUG = bool(os.environ.get("ARGUS_DEBUG"))


def _log_path() -> Path:
    """A writable diagnostics file; falls back gracefully if unwritable."""
    global _LOG_FILE
    if _LOG_FILE is not None:
        return _LOG_FILE
    candidates: list[Path] = []
    if getattr(sys, "frozen", False):
        candidates.append(Path(sys.executable).resolve().parent / "argus_diagnostics.log")
    candidates.append(DATA_DIR / "argus_diagnostics.log")
    candidates.append(Path.home() / "argus_diagnostics.log")
    for candidate in candidates:
        try:
            candidate.parent.mkdir(parents=True, exist_ok=True)
            with candidate.open("a", encoding="utf-8"):
                pass
            _LOG_FILE = candidate
            return candidate
        except OSError:
            continue
    # Last resort: the temp dir. Never raise from a logger.
    _LOG_FILE = Path(os.environ.get("TEMP", "/tmp")) / "argus_diagnostics.log"
    return _LOG_FILE


def _stamp() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log_event(area: str, message: str) -> None:
    """Record an informational diagnostic (once per unique area/message)."""
    key = f"{area}:{message}"
    now = time.time()
    if key in _SEEN and now - _SEEN[key] < 30.0:
        return
    _SEEN[key] = now
    line = f"[{_stamp()}] {area}: {message}"
    try:
        with _log_path().open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
    except OSError:
        pass
    if _DEBUG:
        print(line, file=sys.stderr)


# Once a given failure signature has been written, never repeat it in this
# process. Without this, a per-frame mesh failure floods the log with one
# traceback per frame (216 identical blocks in the original regression test).
_FAILED: set[str] = set()


def log_failure(area: str, error: BaseException, context: str = "") -> bool:
    """Record a failure with traceback. Returns True the first time seen.

    Each unique failure signature is written exactly once per run; the
    return value lets callers raise a single user-visible toast without
    spamming the GUI on every following frame.
    """
    key = f"{area}:{type(error).__name__}:{error}"
    if key in _FAILED:
        return False
    _FAILED.add(key)
    first_time = True
    _SEEN[key] = time.time()
    detail = f"{type(error).__name__}: {error}"
    if context:
        detail = f"{context} — {detail}"
    block = (f"[{_stamp()}] {area}: FAILURE — {detail}\n"
             + traceback.format_exc())
    try:
        with _log_path().open("a", encoding="utf-8") as handle:
            handle.write(block + "\n")
    except OSError:
        pass
    if _DEBUG:
        print(block, file=sys.stderr)
    return first_time


def log_environment(extra: dict[str, str]) -> None:
    """One-shot environment block: versions, frozen state, resolved paths."""
    import platform

    header = [
        f"--- ARGUS diagnostics {_stamp()} ---",
        f"python        : {platform.python_version()} ({platform.system()} {platform.release()})",
        f"frozen        : {getattr(sys, 'frozen', False)}",
        f"executable    : {sys.executable}",
        f"log file      : {_log_path()}",
    ]
    header += [f"{k:<13} : {v}" for k, v in extra.items()]
    try:
        with _log_path().open("a", encoding="utf-8") as handle:
            handle.write("\n".join(header) + "\n")
    except OSError:
        pass


def log_path() -> Path:
    """Public accessor so the CLI can print where diagnostics live."""
    return _log_path()
