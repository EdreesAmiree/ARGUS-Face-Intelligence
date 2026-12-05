"""Synthetic portrait scene — a calibration target for camera-less testing.

Three stylized faces (child, woman, man) are rendered with pure OpenCV so
the full pipeline — detection, age, gender, emotion, mesh — can be
exercised and benchmarked on any machine, camera or not.
"""

from __future__ import annotations

import cv2
import numpy as np

_BG_TOP = np.array([46, 40, 36], np.float32)      # BGR wall gradient
_BG_BOTTOM = np.array([74, 66, 60], np.float32)


def _head(canvas, cx, cy, r, skin, hair, *, phase: str,
          style: str = "short", glasses: bool = False) -> None:
    """One stylized head, phase in {'child','adult_f','adult_m'}."""
    skin_arr = np.asarray(skin, dtype=np.float32)
    # ears
    cv2.ellipse(canvas, (cx - r, cy + r // 6), (r // 7, r // 4), 0, 0, 360, skin, -1, cv2.LINE_AA)
    cv2.ellipse(canvas, (cx + r, cy + r // 6), (r // 7, r // 4), 0, 0, 360, skin, -1, cv2.LINE_AA)
    # face
    cv2.ellipse(canvas, (cx, cy), (int(r * 0.86), r), 0, 0, 360, skin, -1, cv2.LINE_AA)
    # hair cap
    cv2.ellipse(canvas, (cx, cy - r // 3), (int(r * 0.94), int(r * 0.8)), 0, 180, 360, hair, -1, cv2.LINE_AA)
    if style in ("long", "bob"):
        drop = int(r * (1.25 if style == "long" else 0.85))
        cv2.ellipse(canvas, (cx - int(r * 0.78), cy + r // 3), (r // 5, drop // 2), 6, 0, 360, hair, -1, cv2.LINE_AA)
        cv2.ellipse(canvas, (cx + int(r * 0.78), cy + r // 3), (r // 5, drop // 2), -6, 0, 360, hair, -1, cv2.LINE_AA)
    if phase == "adult_m":  # short beard along the jaw
        beard = tuple(int(c) for c in (skin_arr * 0.82))
        cv2.ellipse(canvas, (cx, cy + int(r * 0.42)), (int(r * 0.72), int(r * 0.5)),
                    0, 20, 160, beard, -1, cv2.LINE_AA)
        cv2.ellipse(canvas, (cx, cy + int(r * 0.34)), (int(r * 0.56), int(r * 0.42)),
                    0, 20, 160, skin, -1, cv2.LINE_AA)

    # eyes
    eye_dx, eye_y = int(r * 0.32), cy - int(r * 0.08)
    eye_w, eye_h = int(r * 0.17), int(r * 0.12 if phase == "child" else r * 0.10)
    iris = {"child": (150, 120, 60), "adult_f": (110, 90, 55), "adult_m": (90, 105, 95)}[phase]
    for ex in (cx - eye_dx, cx + eye_dx):
        cv2.ellipse(canvas, (ex, eye_y), (eye_w, eye_h), 0, 0, 360, (242, 244, 246), -1, cv2.LINE_AA)
        cv2.circle(canvas, (ex, eye_y), max(3, eye_h - 3), iris, -1, cv2.LINE_AA)
        cv2.circle(canvas, (ex, eye_y), max(2, int(eye_h * 0.45)), (28, 26, 24), -1, cv2.LINE_AA)
        cv2.circle(canvas, (ex - max(1, eye_h // 3), eye_y - max(1, eye_h // 3)),
                   max(1, eye_h // 5), (250, 250, 250), -1, cv2.LINE_AA)
    # brows
    brow_y = eye_y - int(r * 0.22)
    brow_w = int(eye_w * 1.15)
    for side, ex in ((-1, cx - eye_dx), (1, cx + eye_dx)):
        pts = np.array([[(ex - brow_w, brow_y + 3), (ex, brow_y - 4), (ex + brow_w, brow_y + 1)]])
        cv2.polylines(canvas, pts, False, tuple(int(c) for c in hair), max(2, r // 26), cv2.LINE_AA)

    # nose
    nose_y = cy + int(r * 0.12)
    cv2.line(canvas, (cx, eye_y + eye_h), (cx - int(r * 0.03), nose_y),
             tuple(int(c * 0.78) for c in skin), max(2, r // 30), cv2.LINE_AA)
    cv2.ellipse(canvas, (cx, nose_y), (int(r * 0.10), int(r * 0.055)), 0, 0, 180,
                tuple(int(c * 0.7) for c in skin), max(1, r // 34), cv2.LINE_AA)

    # mouth — gentle open-mouth smile
    mouth_y = cy + int(r * 0.42)
    lip = (96, 84, 168) if phase == "adult_f" else (86, 78, 150)
    cv2.ellipse(canvas, (cx, mouth_y), (int(r * 0.24), int(r * 0.11)), 0, 200, 340,
                lip, -1, cv2.LINE_AA)
    cv2.ellipse(canvas, (cx, mouth_y), (int(r * 0.20), int(r * 0.16)), 0, 15, 165,
                (70, 66, 96), -1, cv2.LINE_AA)
    cv2.ellipse(canvas, (cx, mouth_y + int(r * 0.10)), (int(r * 0.13), int(r * 0.05)),
                0, 200, 340, (110, 110, 190), -1, cv2.LINE_AA)

    if phase == "adult_f":  # subtle blush + earrings
        blush = tuple(int(c) for c in (skin_arr // 2 + np.array([120, 96, 255]) // 2))
        cv2.ellipse(canvas, (cx - int(r * 0.52), cy + int(r * 0.22)), (r // 8, r // 14), 0, 0, 360, blush, -1, cv2.LINE_AA)
        cv2.ellipse(canvas, (cx + int(r * 0.52), cy + int(r * 0.22)), (r // 8, r // 14), 0, 0, 360, blush, -1, cv2.LINE_AA)
        cv2.circle(canvas, (cx - r, cy + r // 3), max(2, r // 16), (80, 200, 235), -1, cv2.LINE_AA)
        cv2.circle(canvas, (cx + r, cy + r // 3), max(2, r // 16), (80, 200, 235), -1, cv2.LINE_AA)

    if glasses:  # round spectacles
        lens = (56, 52, 48)
        cv2.circle(canvas, (cx - eye_dx, eye_y), int(eye_w * 1.35), lens, max(1, r // 40), cv2.LINE_AA)
        cv2.circle(canvas, (cx + eye_dx, eye_y), int(eye_w * 1.35), lens, max(1, r // 40), cv2.LINE_AA)
        cv2.line(canvas, (cx - eye_dx + eye_w, eye_y), (cx + eye_dx - eye_w, eye_y), lens, max(1, r // 40), cv2.LINE_AA)


def _torso(canvas, cx, top_y, half_w, color) -> None:
    pts = np.array([[(cx - half_w, top_y + half_w), (cx - half_w // 2, top_y),
                     (cx + half_w // 2, top_y), (cx + half_w, top_y + half_w)]], np.int32)
    cv2.fillConvexPoly(canvas, pts, color, cv2.LINE_AA)
    cv2.rectangle(canvas, (cx - half_w, top_y + half_w),
                  (cx + half_w, canvas.shape[0]), color, -1, cv2.LINE_AA)


def render_synthetic_scene(width: int = 1280, height: int = 720) -> np.ndarray:
    """The full 3-subject calibration portrait."""
    yy = np.linspace(0, 1, height, dtype=np.float32)[:, None, None]
    canvas = (_BG_TOP * (1 - yy) + _BG_BOTTOM * yy) * np.ones((1, width, 1), np.float32)
    canvas = np.clip(canvas, 0, 255).astype(np.uint8)

    # window light panel
    wx0, wy0 = int(width * 0.60), int(height * 0.10)
    wx1, wy1 = int(width * 0.92), int(height * 0.52)
    panel = canvas[wy0:wy1, wx0:wx1].astype(np.float32)
    panel = np.clip(panel + np.linspace(66, 24, wy1 - wy0)[:, None, None], 0, 255)
    canvas[wy0:wy1, wx0:wx1] = panel.astype(np.uint8)
    cv2.rectangle(canvas, (wx0, wy0), (wx1, wy1), (88, 82, 74), 3, cv2.LINE_AA)
    cv2.line(canvas, ((wx0 + wx1) // 2, wy0), ((wx0 + wx1) // 2, wy1), (88, 82, 74), 3, cv2.LINE_AA)
    cv2.line(canvas, (wx0, (wy0 + wy1) // 2), (wx1, (wy0 + wy1) // 2), (88, 82, 74), 3, cv2.LINE_AA)

    # floor
    cv2.rectangle(canvas, (0, int(height * 0.86)), (width, height), (58, 54, 50), -1)

    base_y = int(height * 0.30)
    specs = [
        (int(width * 0.26), base_y + 10, 84, np.array([176, 196, 226], np.float32),
         np.array([40, 62, 96], np.float32), "child", "bowl", True, (70, 110, 160)),
        (int(width * 0.50), base_y - 4, 100, np.array([168, 190, 220], np.float32),
         np.array([44, 48, 66], np.float32), "adult_f", "long", False, (60, 80, 130)),
        (int(width * 0.74), base_y + 2, 104, np.array([138, 164, 200], np.float32),
         np.array([34, 40, 52], np.float32), "adult_m", "short", False, (52, 58, 74)),
    ]
    for cx, cy, r, skin, hair, phase, style, glasses, cloth in specs:
        _torso(canvas, cx, cy + int(r * 0.95), int(r * 1.35), cloth)
        neck = tuple(int(c * 0.92) for c in skin)
        cv2.rectangle(canvas, (cx - r // 4, cy + int(r * 0.75)),
                      (cx + r // 4, cy + int(r * 1.1)), neck, -1, cv2.LINE_AA)
        _head(canvas, cx, cy, r, tuple(int(c) for c in skin),
              tuple(int(c) for c in hair), phase=phase, style=style,
              glasses=glasses)

    cv2.putText(canvas, "SYNTHETIC CALIBRATION PORTRAIT — three stylized subjects",
                (28, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (200, 208, 220), 1, cv2.LINE_AA)
    return canvas
