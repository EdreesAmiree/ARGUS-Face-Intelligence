"""Native-log hygiene: keep the console clean without hiding real errors.

MediaPipe's C++ core and OpenCV's FFmpeg backend write straight to file
descriptor 2, bypassing Python's logging. The context manager below
temporarily points fd 2 at /dev/null while native objects are created or
torn down — the chatty phases — and restores it immediately after.
Set ARGUS_DEBUG=1 to disable all suppression.
"""

from __future__ import annotations

import contextlib
import os

SUPPRESS = not os.environ.get("ARGUS_DEBUG")


def configure_environment() -> None:
    """Env vars that quiet TFLite / gRPC / ONNX before they load."""
    if not SUPPRESS:
        return
    os.environ.setdefault("GLOG_minloglevel", "2")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("GRPC_VERBOSITY", "ERROR")


@contextlib.contextmanager
def native_quiet():
    """Silence fd-level native logs for the duration of the block."""
    if not SUPPRESS:
        yield
        return
    try:
        saved = os.dup(2)
        devnull = os.open(os.devnull, os.O_WRONLY)
    except OSError:
        yield
        return
    try:
        os.dup2(devnull, 2)
        yield
    finally:
        os.dup2(saved, 2)
        os.close(devnull)
        os.close(saved)


def silence_opencv() -> None:
    """Route OpenCV's own logger to silent (still restorable if needed)."""
    if not SUPPRESS:
        return
    try:
        import cv2
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_SILENT)
    except Exception:
        pass


def release_qt_env() -> None:
    """Undo opencv-python's global Qt plugin hijack.

    Importing cv2 sets QT_QPA_PLATFORM_PLUGIN_PATH to its bundled plugin
    directory, which breaks PySide6 windows in the same process
    ("could not load the Qt platform plugin"). Clear it before Qt loads.
    """
    import os
    plugin_path = os.environ.get("QT_QPA_PLATFORM_PLUGIN_PATH", "")
    if plugin_path and "cv2" in plugin_path.replace("\\", "/"):
        os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)
