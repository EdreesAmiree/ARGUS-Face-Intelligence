"""Multi-object tracking over detector boxes (IoU association + lifecycle).

Tracks are the single source of truth for per-face display state: they
survive brief detection dropouts, smooth their measurements, and keep
their identity color for their whole lifetime.
"""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .geometry import Gaze, HeadPose
from .inferencers import EMOTIONS

TRACK_COLORS = [
    (235, 210, 90),    # cyan
    (130, 235, 150),   # mint
    (90, 195, 255),    # amber
    (255, 160, 120),   # coral
    (250, 130, 170),   # rose
    (190, 155, 255),   # violet
]


def iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x0, y0 = max(ax, bx), max(ay, by)
    x1 = min(ax + aw, bx + bw)
    y1 = min(ay + ah, by + bh)
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    if inter <= 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / union if union else 0.0


@dataclass
class Observation:
    """Per-pass measurements produced by the intelligence pipeline."""

    age_confidence: float = 0.0
    age_expected: Optional[float] = None
    gender: Optional[str] = None
    gender_confidence: float = 0.0
    emotion_probs: Optional[np.ndarray] = None
    blur_score: Optional[float] = None
    exposure: Optional[str] = None
    blendshapes: dict = field(default_factory=dict)
    transformation: Optional[np.ndarray] = None


@dataclass
class Track:
    """One persistent face. All displayed values are smoothed here."""

    id: int
    box: tuple[int, int, int, int]
    color: tuple[int, int, int]
    first_seen: float = field(default_factory=time.time)
    last_seen: float = field(default_factory=time.time)
    missed: int = 0
    hits: int = 1
    landmarks_px: Optional[np.ndarray] = None
    face_row: Optional[np.ndarray] = None

    # Smoothed identity
    name: Optional[str] = None
    name_confidence: float = 0.0
    last_recognition_frame: int = -10_000
    embedding_cache: Optional[np.ndarray] = None

    # Smoothed state
    obs: Observation = field(default_factory=Observation)
    last_attr_frame: int = -10_000
    gaze: Optional[Gaze] = None
    pose: Optional[HeadPose] = None
    distance_cm: Optional[float] = None
    quality: Optional[float] = None
    looking_frames: int = 0
    total_frames: int = 0

    # ── lifecycle ──────────────────────────────────────────────────────────
    @property
    def visible_seconds(self) -> float:
        return self.last_seen - self.first_seen

    @property
    def attention(self) -> float:
        return self.looking_frames / max(1, self.total_frames)

    @property
    def blinking(self) -> bool:
        return bool(self.gaze and (self.gaze.left_open < 0.35
                                   or self.gaze.right_open < 0.35))

    @property
    def looking(self) -> bool:
        return bool(self.gaze and self.gaze.on_camera)

    @property
    def age_text(self) -> Optional[str]:
        if self.obs.age_expected is None:
            return None
        return f"~{int(round(self.obs.age_expected))}y"

    # ── measurement intake ─────────────────────────────────────────────────
    def absorb(self, obs: Observation, alpha: float = 0.4) -> None:
        """Exponentially blend a fresh attribute pass into the track state."""
        s = self.obs
        if obs.age_expected is not None:
            s.age_expected = obs.age_expected if s.age_expected is None else (
                s.age_expected * (1 - alpha) + obs.age_expected * alpha)
            s.age_confidence = max(s.age_confidence * 0.7, obs.age_confidence)
        if obs.gender:
            if s.gender_confidence == 0.0:
                s.gender = obs.gender
                s.gender_confidence = obs.gender_confidence
            else:
                s.gender = (obs.gender if obs.gender_confidence > s.gender_confidence
                            else s.gender)
                s.gender_confidence = (s.gender_confidence * (1 - alpha)
                                       + obs.gender_confidence * alpha)
        if obs.emotion_probs is not None:
            s.emotion_probs = (obs.emotion_probs if s.emotion_probs is None
                               else s.emotion_probs * (1 - alpha)
                               + obs.emotion_probs * alpha)
        if obs.blur_score is not None:
            s.blur_score = obs.blur_score
        if obs.exposure:
            s.exposure = obs.exposure

    def update_pose(self, pose: HeadPose, alpha: float = 0.45) -> None:
        if self.pose is None:
            self.pose = pose
            return
        self.pose = HeadPose(
            yaw=self.pose.yaw * (1 - alpha) + pose.yaw * alpha,
            pitch=self.pose.pitch * (1 - alpha) + pose.pitch * alpha,
            roll=self.pose.roll * (1 - alpha) + pose.roll * alpha,
            rotation=pose.rotation,
        )

    def record_gaze(self, gaze: Gaze) -> None:
        self.gaze = gaze
        self.total_frames += 1
        if gaze.on_camera:
            self.looking_frames += 1

    def update_distance(self, cm: float, alpha: float = 0.35) -> None:
        self.distance_cm = (cm if self.distance_cm is None
                            else self.distance_cm * (1 - alpha) + cm * alpha)

    @property
    def emotion(self) -> Optional[str]:
        if self.obs.emotion_probs is None:
            return None
        return EMOTIONS[int(np.argmax(self.obs.emotion_probs))]

    @property
    def emotion_confidence(self) -> float:
        if self.obs.emotion_probs is None:
            return 0.0
        return float(np.max(self.obs.emotion_probs))


class Tracker:
    """Greedy IoU association with short-term memory for occlusions."""

    def __init__(self, iou_threshold: float = 0.22, max_missed: int = 18):
        self.iou_threshold = iou_threshold
        self.max_missed = max_missed
        self._tracks: dict[int, Track] = {}
        self._ids = itertools.count(1)
        self._color = itertools.cycle(range(len(TRACK_COLORS)))

    @property
    def tracks(self) -> list[Track]:
        return sorted(self._tracks.values(), key=lambda t: t.id)

    def visible(self) -> list[Track]:
        return [t for t in self.tracks if t.missed == 0]

    def update(self, boxes: list[tuple[int, int, int, int]],
               now: Optional[float] = None) -> dict[int, int]:
        """Associate boxes with tracks. Returns {box_index: track_id}."""
        now = now or time.time()
        active = [t for t in self._tracks.values() if t.missed <= self.max_missed]

        pairs = []
        for ti, track in enumerate(active):
            for bi, box in enumerate(boxes):
                score = iou(track.box, box)
                if score >= self.iou_threshold:
                    pairs.append((score, ti, bi))
        pairs.sort(reverse=True)

        assigned_tracks: set[int] = set()
        assignment: dict[int, int] = {}
        for _, ti, bi in pairs:
            if ti in assigned_tracks or bi in assignment:
                continue
            track = active[ti]
            assigned_tracks.add(ti)
            assignment[bi] = track.id
            track.box = boxes[bi]
            track.last_seen = now
            track.missed = 0
            track.hits += 1

        for ti, track in enumerate(active):
            if ti not in assigned_tracks:
                track.missed += 1

        for bi, box in enumerate(boxes):
            if bi not in assignment:
                track = Track(id=next(self._ids), box=box,
                              color=TRACK_COLORS[next(self._color)])
                self._tracks[track.id] = track
                assignment[bi] = track.id

        expired = [tid for tid, t in self._tracks.items()
                   if t.missed > self.max_missed]
        for tid in expired:
            del self._tracks[tid]
        return assignment

    def bind_frame_data(self, track_id: int, face_row) -> None:
        """Store the raw detector row (alignCrop needs it). The 478-point
        mesh is written separately by the meshing stage."""
        track = self._tracks.get(track_id)
        if track is not None:
            track.face_row = face_row
