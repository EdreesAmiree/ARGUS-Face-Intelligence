"""Camera geometry: pose estimation, gaze, attention and distance.

Pure numpy — no UI or model dependencies, so it is fully unit-testable.

Conventions (MediaPipe):
* The facial transformation matrix maps canonical face coordinates
  (metric, centimetres; X right, Y up, Z out of the face toward the
  viewer) into the camera frame (X right, Y up, Z backwards — the face
  sits at negative Z, i.e. in front of the lens).
* A face looking straight at the camera has its gaze along +Z in the
  camera frame, i.e. the direction from the face to the origin.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

# Iris landmark indices in the MediaPipe 478-point mesh.
LEFT_IRIS = 468      # person's left eye (viewer's right)
RIGHT_IRIS = 473

# Approximate canonical positions of the two eye centres, centimetres.
EYE_CENTRE_CANONICAL = np.array([0.0, 3.3, 6.0])


@dataclass
class HeadPose:
    """Euler orientation of a head in degrees + fitted rotation."""

    yaw: float
    pitch: float
    roll: float
    rotation: np.ndarray      # 3x3, canonical -> camera


@dataclass
class Gaze:
    """Gaze state for one face, all in camera frame."""

    direction: np.ndarray                      # unit vector
    left_open: float                           # 0..1, 1 = wide open
    right_open: float
    on_camera: bool                            # looking into the lens
    target_px: Optional[np.ndarray] = None     # screen point the gaze hits
    h_frac: float = 0.0                        # average horizontal iris offset
    v_frac: float = 0.0                        # average vertical iris offset


def fit_head_pose(transformation: np.ndarray) -> HeadPose:
    """Decompose MediaPipe's 4x4 facial transformation matrix into Euler angles."""
    rotation = np.asarray(transformation, dtype=np.float64)[:3, :3]
    sy = math.hypot(rotation[0, 0], rotation[1, 0])
    if sy > 1e-6:
        pitch = math.atan2(rotation[2, 1], rotation[2, 2])
        yaw = math.atan2(-rotation[2, 0], sy)
        roll = math.atan2(rotation[1, 0], rotation[0, 0])
    else:
        pitch = math.atan2(-rotation[1, 2], rotation[1, 1])
        yaw = math.atan2(-rotation[2, 0], sy)
        roll = 0.0
    return HeadPose(*map(math.degrees, (yaw, pitch, roll)), rotation=rotation)


def estimate_distance_cm(transformation: np.ndarray) -> float:
    """Camera-to-face distance in centimetres from the metric pose fit.

    MediaPipe's transformation matrix is metric: |translation| is the
    distance from the lens to the face centre. Honest ±15% on webcams.
    """
    t = np.asarray(transformation, dtype=np.float64)[:3, 3]
    return float(np.clip(np.linalg.norm(t), 15.0, 500.0))


def eye_aspect_ratio(points: np.ndarray) -> float:
    """Openness of one eye contour (6 points), normalized to ~[0, 1]."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.shape[0] < 6:
        return 0.0
    width = np.linalg.norm(pts[0] - pts[3]) + 1e-9
    height = np.linalg.norm(pts[1] - pts[5]) + np.linalg.norm(pts[2] - pts[4])
    return float(np.clip((height / 2.0) / width / 0.34, 0.0, 1.0))


def iris_offsets(landmarks_px: np.ndarray) -> tuple[float, float]:
    """Average iris displacement relative to the eye frame.

    h_frac: -1 (pupil at the inner corner side) .. +1; 0 = centred.
    v_frac: -1 (looking up) .. +1 (looking down); 0 = centred.
    """
    lm = np.asarray(landmarks_px, dtype=np.float64)
    if lm.shape[0] < 478:
        return 0.0, 0.0
    samples = []
    for outer_i, inner_i, top_i, bottom_i, iris_i in (
        (33, 133, 159, 145, LEFT_IRIS),
        (362, 263, 386, 374, RIGHT_IRIS),
    ):
        outer, inner = lm[outer_i], lm[inner_i]
        top, bottom = lm[top_i], lm[bottom_i]
        iris = lm[iris_i]
        half_w = abs(inner[0] - outer[0]) / 2.0 + 1e-6
        centre_x = (inner[0] + outer[0]) / 2.0
        centre_y = (top[1] + bottom[1]) / 2.0
        half_h = abs(bottom[1] - top[1]) / 2.0 + 1e-6
        h = (iris[0] - centre_x) / half_w
        v = (iris[1] - centre_y) / half_h
        samples.append((np.clip(h, -1.0, 1.0), np.clip(v, -1.0, 1.0)))
    h_avg = float(np.mean([s[0] for s in samples])) * 0.5
    v_avg = float(np.mean([s[1] for s in samples])) * 0.5
    return float(np.clip(h_avg, -1, 1)), float(np.clip(v_avg, -1, 1))


def _project_to_pixels(point: np.ndarray, focal_px: float,
                       frame_w: int, frame_h: int) -> np.ndarray:
    depth = max(1e-3, -float(point[2]))          # distance in front of the lens
    return np.array([
        frame_w / 2.0 + focal_px * point[0] / depth,
        frame_h / 2.0 - focal_px * point[1] / depth,
    ])


def analyze_gaze(
    landmarks_px: np.ndarray,
    transformation: np.ndarray,
    pose: HeadPose,
    left_eye_pts: np.ndarray,
    right_eye_pts: np.ndarray,
    hfov_deg: float,
    frame_w: int,
    frame_h: int,
) -> Gaze:
    """Gaze direction in the camera frame, eye openness and a screen target.

    The ray is built in 3D (eye position from the canonical model, iris
    offsets rotate the gaze direction) and projected back through a
    pinhole model, so the on-screen rays genuinely show *where* the
    person is looking — converging on the lens when they look at you.
    """
    h_frac, v_frac = iris_offsets(landmarks_px)
    rotation = np.asarray(transformation, dtype=np.float64)[:3, :3]
    translation = np.asarray(transformation, dtype=np.float64)[:3, 3]

    # Iris deviation -> gaze direction in canonical axes (+Z = at camera).
    # (gain: a full iris excursion is roughly a 25–30 degree eye rotation)
    local = np.array([1.05 * h_frac, -0.85 * v_frac, 1.0])
    gaze_world = rotation @ (local / np.linalg.norm(local))

    # Where the gaze crosses a plane 30 cm in front of the lens.
    eye_world = translation + rotation @ EYE_CENTRE_CANONICAL
    gz = gaze_world[2] if abs(gaze_world[2]) > 1e-4 else 1e-4
    reach = max(6.0, (-30.0 - float(eye_world[2])) / gz)
    focal_px = (frame_w / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    target_px = _project_to_pixels(eye_world + gaze_world * reach,
                                   focal_px, frame_w, frame_h)

    # Attention heuristic: face-on enough and pupils near their centres.
    facing = abs(pose.yaw) < 22.0 and abs(pose.pitch) < 18.0
    centered = abs(h_frac) < 0.25 and abs(v_frac) < 0.50

    left_open = eye_aspect_ratio(left_eye_pts)
    right_open = eye_aspect_ratio(right_eye_pts)
    return Gaze(
        direction=gaze_world,
        left_open=left_open,
        right_open=right_open,
        on_camera=bool(facing and centered),
        target_px=target_px,
        h_frac=h_frac,
        v_frac=v_frac,
    )


def project_world(point: np.ndarray, hfov_deg: float,
                  frame_w: int, frame_h: int) -> np.ndarray:
    """Project a camera-frame point (cm, Y up, Z back) to pixel coords."""
    focal_px = (frame_w / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    return _project_to_pixels(np.asarray(point, dtype=np.float64),
                              focal_px, frame_w, frame_h)


def face_quality(landmarks_px: np.ndarray, pose: HeadPose,
                 frame_w: int) -> float:
    """0..1 capture-quality score from geometric signal, no extra model.

    Combines face size relative to the frame, frontal-ness and motion
    asymmetry between the eyes (a proxy for blur/occlusion).
    """
    lm = np.asarray(landmarks_px, dtype=np.float64)
    if lm.shape[0] < 478 or frame_w <= 0:
        return 0.0
    face_w = np.linalg.norm(lm[234] - lm[454])
    size_score = float(np.clip(face_w / (frame_w * 0.16), 0.0, 1.0))
    frontal = 1.0 - min(1.0, (abs(pose.yaw) / 45.0 + abs(pose.pitch) / 40.0) / 2.0)
    eye_l = np.linalg.norm(lm[33] - lm[133])
    eye_r = np.linalg.norm(lm[362] - lm[263])
    balance = 1.0 - min(1.0, abs(eye_l - eye_r) / (max(eye_l, eye_r, 1.0)))
    return float(np.clip(0.45 * size_score + 0.4 * frontal + 0.15 * balance, 0, 1))
