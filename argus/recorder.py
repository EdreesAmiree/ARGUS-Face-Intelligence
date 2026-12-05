"""Session recorder: writes annotated frames to disk with sane codecs."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np


class Recorder:
    """Toggleable VideoWriter with codec selection by container."""

    def __init__(self):
        self._writer: Optional[cv2.VideoWriter] = None
        self.path: Optional[Path] = None
        self.frames_written = 0

    @property
    def active(self) -> bool:
        return self._writer is not None

    def start(self, path: Path, size: tuple[int, int], fps: float,
              fallback_fps: int = 25) -> bool:
        """Begin recording. Returns False if the codec/container fails."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = self._fourcc_for(path.suffix.lower())
        writer = cv2.VideoWriter(str(path), fourcc, float(fps or fallback_fps), size)
        if not writer.isOpened():  # last resort: MP4V
            writer = cv2.VideoWriter(
                str(path.with_suffix(".mkv")), cv2.VideoWriter_fourcc(*"FFV1"),
                float(fps or fallback_fps), size)
            if writer.isOpened():
                path = path.with_suffix(".mkv")
        if not writer.isOpened():
            return False
        self._writer = writer
        self.path = path
        self.frames_written = 0
        return True

    def write(self, frame: np.ndarray,
              size: Optional[tuple[int, int]] = None) -> None:
        if self._writer is None:
            return
        if size and (frame.shape[1], frame.shape[0]) != size:
            frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        self._writer.write(frame)
        self.frames_written += 1

    def stop(self) -> Optional[Path]:
        if self._writer is None:
            return None
        self._writer.release()
        self._writer = None
        finished = self.path
        self.path = None
        return finished

    @staticmethod
    def _fourcc_for(suffix: str) -> int:
        return {
            ".mp4": cv2.VideoWriter_fourcc(*"mp4v"),
            ".mkv": cv2.VideoWriter_fourcc(*"X264"),
            ".avi": cv2.VideoWriter_fourcc(*"MJPG"),
            ".mov": cv2.VideoWriter_fourcc(*"mp4v"),
        }.get(suffix, cv2.VideoWriter_fourcc(*"mp4v"))
