"""Screen capture source — point ARGUS at any display region.

Detects and recognizes faces inside video calls, streams or recorded
footage playing on the desktop. Uses `mss` (XDG/Quartz/Win32 backends) and
degrades gracefully with a clear message when no display is available.
"""

from __future__ import annotations

import sys
from typing import Optional

import numpy as np

from .sources import FrameSource

try:
    import mss
    MSS_AVAILABLE = True
except Exception:  # pragma: no cover - import guard
    mss = None
    MSS_AVAILABLE = False


def list_monitors() -> list[dict]:
    """Enumerate displays; index 0 is the virtual 'all displays' one."""
    if not MSS_AVAILABLE:
        return []
    try:
        with mss.mss() as sct:
            return [dict(m) for m in sct.monitors]
    except Exception:
        return []


def _find_window_rect(title_substring: str) -> Optional[dict]:
    """Best-effort window lookup on Windows (pygetwindow not required).

    On other platforms we fall back to the full primary monitor; users can
    still crop with --screen-region or pick the monitor index.
    """
    if not sys.platform.startswith("win"):
        return None
    try:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        rect = wintypes.RECT()

        @ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)
        def enum_proc(hwnd, _):
            length = user32.GetWindowTextLengthW(hwnd)
            if length == 0:
                return True
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            if title_substring.lower() in buf.value.lower():
                if user32.IsWindowVisible(hwnd):
                    user32.GetWindowRect(hwnd, ctypes.byref(rect))
                    size = (rect.right - rect.left, rect.bottom - rect.top)
                    if size[0] > 100 and size[1] > 100:
                        found.append({"left": rect.left, "top": rect.top,
                                      "width": size[0], "height": size[1]})
                        return False
            return True

        found: list[dict] = []
        user32.EnumWindows(enum_proc, 0)
        return found[0] if found else None
    except Exception:
        return None


class ScreenSource(FrameSource):
    """Live screen frames for face finding on calls and streams."""

    label = "SCREEN"

    def __init__(self, monitor: int = 1, region: Optional[tuple[int, int, int, int]] = None,
                 window_title: Optional[str] = None, max_width: int = 1280):
        if not MSS_AVAILABLE:
            raise RuntimeError(
                "Screen capture needs the 'mss' package:  pip install mss")
        self._max_width = max_width
        self._region = region
        self._window_title = window_title
        self._sct = None
        self._bbox = None
        self._monitor = max(0, monitor)
        self.label = f"SCREEN · display {self._monitor}"

    def _resolve_bbox(self) -> dict:
        if self._window_title:
            rect = _find_window_rect(self._window_title)
            if rect:
                self.label = f"SCREEN · window '{self._window_title[:24]}'"
                return rect
        with mss.mss() as sct:
            monitors = sct.monitors
            if self._region:
                left, top, width, height = self._region
                return {"left": left, "top": top, "width": width, "height": height}
            index = min(self._monitor, len(monitors) - 1)
            return dict(monitors[index])

    def _ensure(self) -> None:
        if self._sct is None:
            self._sct = mss.mss()
            self._bbox = self._resolve_bbox()

    def read(self):
        try:
            self._ensure()
            shot = self._sct.grab(self._bbox)
            frame = np.asarray(shot, dtype=np.uint8)[:, :, :3]  # BGRA -> BGR
            frame = np.ascontiguousarray(frame)
            # Downscale wide desktops before analysis: same faces, less work.
            h, w = frame.shape[:2]
            if w > self._max_width:
                import cv2
                scale = self._max_width / w
                frame = cv2.resize(frame, (self._max_width, int(h * scale)),
                                   interpolation=cv2.INTER_AREA)
            return True, frame
        except Exception:
            return False, None

    def release(self) -> None:
        if self._sct is not None:
            try:
                self._sct.close()
            except Exception:
                pass
            self._sct = None
