"""Frame providers: camera, video file, still image, demo asset, synth feed.

Every source implements the same tiny protocol:

    read() -> (ok, frame | None)
    release()

so the engine and UI never care where frames come from.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .config import DEMO_IMAGE, Settings, SourceKind

VIDEO_SUFFIXES = {".mp4", ".mkv", ".avi", ".mov", ".m4v", ".webm", ".mpg", ".mpeg"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


class FrameSource:
    """Base class; subclasses provide frames."""

    label = "SOURCE"

    def read(self) -> tuple[bool, Optional[np.ndarray]]:
        raise NotImplementedError

    def release(self) -> None:
        pass

    @property
    def exhausted(self) -> bool:
        return False


class CameraSource(FrameSource):
    """Webcam with platform-friendly backend selection."""

    def __init__(self, index: int = 0, width: int = 1280, height: int = 720,
                 fps: int = 30):
        self.index = index
        self.label = f"CAM {index}"
        backend = None
        if sys.platform.startswith("win"):
            backend = cv2.CAP_DSHOW
        elif sys.platform.startswith("linux"):
            backend = cv2.CAP_V4L2
        self._cap = cv2.VideoCapture(index, backend) if backend is not None \
            else cv2.VideoCapture(index)
        if not self._cap.isOpened():
            self._cap = cv2.VideoCapture(index)
        if self._cap.isOpened():
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self._cap.set(cv2.CAP_PROP_FPS, fps)
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        else:
            self._cap.release()
            self._cap = None

    @property
    def opened(self) -> bool:
        return self._cap is not None

    def read(self):
        if self._cap is None:
            return False, None
        ok, frame = self._cap.read()
        return (True, frame) if ok and frame is not None else (False, None)

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


def probe_cameras(max_index: int = 4) -> list[int]:
    """Which camera indices deliver frames right now."""
    found = []
    for index in range(max_index):
        source = CameraSource(index)
        if source.opened:
            ok, _ = source.read()
            if ok:
                found.append(index)
        source.release()
    return found


class VideoFileSource(FrameSource):
    def __init__(self, path: Path):
        self.path = Path(path)
        self.label = f"VIDEO · {self.path.name}"
        self._cap = cv2.VideoCapture(str(self.path))
        if not self._cap.isOpened():
            self._cap = None
        self._done = False

    @property
    def opened(self) -> bool:
        return self._cap is not None

    @property
    def exhausted(self) -> bool:
        return self._done

    def read(self):
        if self._cap is None or self._done:
            return False, None
        ok, frame = self._cap.read()
        if not ok:
            self._done = True
            return False, None
        return True, frame

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


class ImageSource(FrameSource):
    """A still image held steady — lets the engine fully converge."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.label = f"IMAGE · {self.path.name}"
        frame = cv2.imread(str(self.path))
        if frame is None:
            raise FileNotFoundError(f"Cannot read image: {self.path}")
        self._frame = frame

    def read(self):
        return True, self._frame.copy()


class DemoSource(ImageSource):
    def __init__(self, path: Path = DEMO_IMAGE):
        if Path(path).is_file():
            super().__init__(path)
            self.label = "DEMO · synthetic portrait"
        else:  # graceful fallback: synthesized scene
            from .testpattern import render_synthetic_scene
            self.path = Path(path)
            self.label = "DEMO · synthetic scene"
            self._frame = render_synthetic_scene(1280, 720)


class VisualPatternSource(FrameSource):
    """Animated, camera-like synthetic feed for testing without hardware."""

    label = "VISUAL TEST PATTERN"

    def __init__(self, width: int = 1280, height: int = 720):
        self._w, self._h = width, height
        self._t0 = time.time()

    def read(self):
        return True, self.render(self._w, self._h, time.time() - self._t0)

    @staticmethod
    def render(width: int, height: int, t: float) -> np.ndarray:
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        u, v = xx / width, yy / height
        base = np.zeros((height, width, 3), dtype=np.float32)
        base[..., 0] = 26 + 40 * u                 # B
        base[..., 1] = 22 + 26 * v                 # G
        base[..., 2] = 20 + 18 * (u + v) / 2       # R

        # drifting grid
        gx = (xx + 40 * math.sin(t * 0.7)) % 80
        gy = (yy + 30 * math.cos(t * 0.5)) % 80
        grid = ((gx < 1.2) | (gy < 1.2)).astype(np.float32)
        base += grid[..., None] * np.array([34, 40, 38], dtype=np.float32)

        # orbiting orbs
        for i in range(5):
            cx = width * (0.5 + 0.34 * math.cos(t * 0.35 + i * 1.4))
            cy = height * (0.5 + 0.30 * math.sin(t * 0.52 + i * 2.1))
            radius = 26 + 16 * (i + 1)
            d2 = (xx - cx) ** 2 + (yy - cy) ** 2
            glow = np.exp(-d2 / (2 * (radius * 1.4) ** 2)) * 150
            col = np.array([180 - i * 22, 170 + i * 10, 90 + i * 30], np.float32)
            base += glow[..., None] * col / 255.0

        # sweeping scan line
        line_y = (t * 160) % (height + 120) - 60
        base += np.exp(-((yy - line_y) ** 2) / (2 * 14 ** 2))[..., None] * \
            np.array([60, 80, 70], np.float32)

        frame = np.clip(base, 0, 255).astype(np.uint8)
        cv2.putText(frame, "SYNTHETIC CAMERA FEED", (28, height - 54),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, (200, 220, 230), 1, cv2.LINE_AA)
        cv2.putText(frame, f"t = {t:7.2f}s", (28, height - 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (140, 150, 165), 1, cv2.LINE_AA)
        return frame


def source_from_settings(cfg: Settings) -> Optional[FrameSource]:
    """Build the configured source, or None if the camera is unavailable."""
    if cfg.source is SourceKind.SCREEN:
        from .screen import ScreenSource
        try:
            return ScreenSource(cfg.screen_monitor, cfg.screen_region,
                                cfg.screen_window, cfg.width)
        except RuntimeError:
            return None
    if cfg.source is SourceKind.CAMERA:
        camera = CameraSource(cfg.camera_index, cfg.width, cfg.height, cfg.fps)
        return camera if camera.opened else None
    if cfg.source is SourceKind.VIDEO and cfg.video_path:
        video = VideoFileSource(cfg.video_path)
        return video if video.opened else None
    if cfg.source is SourceKind.IMAGE and cfg.image_path:
        return ImageSource(cfg.image_path)
    if cfg.source is SourceKind.DEMO:
        return DemoSource(cfg.demo_image)
    return None


def classify_input(path: Path) -> Optional[SourceKind]:
    suffix = path.suffix.lower()
    if suffix in VIDEO_SUFFIXES:
        return SourceKind.VIDEO
    if suffix in IMAGE_SUFFIXES:
        return SourceKind.IMAGE
    return None
