"""All on-frame rendering: HUD, boxes, tags, mesh, gaze and overlays.

Everything here (except the Qt window chrome) draws on BGR frames so the
same visual language appears in the live window, headless runs and files.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import cv2
import numpy as np

from . import BANNER
from .geometry import HeadPose

# ── Palette (BGR) ────────────────────────────────���─────────────────────────
WHITE = (255, 255, 255)
INK = (18, 20, 26)
TEXT = (235, 238, 245)
DIM = (150, 158, 172)
FAINT = (90, 96, 110)
VIOLET = (255, 190, 60)
CYAN = (235, 210, 90)
MINT = (150, 235, 130)
AMBER = (90, 195, 255)
CORAL = (110, 110, 255)
ROSE = (170, 130, 250)
BG = (14, 16, 22)
PANEL = (24, 27, 35)

# jawline, brows, nose bridge, eye contours, lips (MediaPipe 478 topology)
_MESH_WIRES = [
    [(10, 338), (338, 297), (297, 332), (332, 284), (284, 251), (251, 389),
     (389, 356), (356, 454), (454, 323), (323, 361), (361, 288), (288, 397),
     (397, 365), (365, 379), (379, 378), (378, 400), (400, 377), (377, 152),
     (152, 148), (148, 176), (176, 149), (149, 150), (150, 136), (136, 172),
     (172, 58), (58, 132), (132, 93), (93, 234), (234, 127), (127, 162),
     (162, 21), (21, 54), (54, 103), (103, 67), (67, 109), (109, 10)],
    [(70, 63), (63, 105), (105, 66), (66, 107), (107, 55), (55, 65), (65, 52),
     (52, 53), (53, 46), (46, 70),
     (300, 293), (293, 334), (334, 296), (296, 336), (336, 285), (285, 295),
     (295, 282), (282, 283), (283, 276), (276, 300)],
    [(168, 6), (6, 197), (197, 195), (195, 5), (5, 4)],
    [(98, 97), (97, 2), (2, 326), (326, 327), (327, 294), (294, 278),
     (278, 344), (344, 440), (440, 275), (275, 4)],
    [(33, 7), (7, 163), (163, 144), (144, 145), (145, 153), (153, 154),
     (154, 155), (155, 133), (33, 246), (246, 161), (161, 160), (160, 159),
     (159, 158), (158, 157), (157, 173), (173, 133),
     (362, 382), (382, 381), (381, 380), (380, 374), (374, 373), (373, 390),
     (390, 249), (362, 263), (263, 466), (466, 388), (388, 387), (387, 386),
     (386, 385), (385, 384), (384, 398), (398, 466)],
    [(61, 185), (185, 40), (40, 39), (39, 37), (37, 0), (0, 267), (267, 269),
     (269, 270), (270, 409), (409, 291), (61, 146), (146, 91), (91, 181),
     (181, 84), (84, 17), (17, 314), (314, 405), (405, 321), (321, 375),
     (375, 291), (78, 95), (95, 88), (88, 178), (178, 87), (87, 14), (14, 317),
     (317, 402), (402, 318), (318, 324), (324, 308)],
]

_FPS_HISTORY: list[float] = []


# ── Small helpers ──────────────────────────────────────────────────────────

def text(
    img: np.ndarray, s: str, org: tuple[int, int], scale: float = 0.5,
    color: tuple[int, int, int] = TEXT, thick: int = 1,
    align: str = "left", shadow: bool = True,
) -> tuple[int, int]:
    """Anti-aliased text with optional drop shadow; returns (w, h)."""
    (w, h), base = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    x, y = org
    if align == "center":
        x -= w // 2
    elif align == "right":
        x -= w
    if shadow:
        cv2.putText(img, s, (x + 1, y + 1), cv2.FONT_HERSHEY_SIMPLEX, scale,
                    INK, thick + 1, cv2.LINE_AA)
    cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)
    return w, h + base


def panel(
    img: np.ndarray, rect: tuple[int, int, int, int], alpha: float = 0.55,
    radius: int = 10, color: tuple[int, int, int] = PANEL,
    border: tuple[int, int, int] | None = None,
) -> None:
    """Rounded translucent panel with optional hairline border."""
    x, y, w, h = rect
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(img.shape[1], x + w), min(img.shape[0], y + h)
    if x1 <= x0 + 2 * radius or y1 <= y0:
        return
    layer = img.copy()
    cv2.rectangle(layer, (x0 + radius, y0), (x1 - radius, y1), color, -1)
    cv2.rectangle(layer, (x0, y0 + radius), (x1, y1 - radius), color, -1)
    for cx, cy in ((x0 + radius, y0 + radius), (x1 - radius, y0 + radius),
                   (x0 + radius, y1 - radius), (x1 - radius, y1 - radius)):
        cv2.circle(layer, (cx, cy), radius, color, -1)
    cv2.addWeighted(layer, alpha, img, 1 - alpha, 0, dst=img)
    if border:
        cv2.rectangle(img, (x0, y0), (x1 - 1, y1 - 1), border, 1, cv2.LINE_AA)


def accent_line(img: np.ndarray, x: int, y: int, w: int, color) -> None:
    cv2.line(img, (x + 14, y), (x + 14 + min(w - 28, 34), y), color, 3, cv2.LINE_AA)


# ── Face box + tag ─────────────────────────────────────────────────────────

@dataclass
class FaceDrawData:
    """Everything the renderer needs to paint one tracked face."""

    track_id: int
    box: tuple[int, int, int, int]          # x, y, w, h in frame pixels
    color: tuple[int, int, int]
    name: str | None = None
    name_conf: float = 0.0
    age: str | None = None
    gender: str | None = None
    emotion: str | None = None
    emotion_score: float = 0.0
    yaw: float | None = None
    pitch: float | None = None
    roll: float | None = None
    distance_cm: float | None = None
    visible_s: float = 0.0
    attention: float | None = None
    landmarks: np.ndarray | None = None      # (478, 2) pixel coords
    rotation: np.ndarray | None = None       # 3x3 canonical -> camera
    gaze_dir: np.ndarray | None = None       # camera-frame unit vector
    gaze_target: np.ndarray | None = None    # 30 cm-plane pixel target
    quality: float | None = None             # 0..1 capture quality
    blinking: bool = False
    looking: bool = False


def corner_box(img: np.ndarray, box: tuple[int, int, int, int],
               color, length: float = 0.22, thick: int = 2) -> None:
    """Detector-style box: corner brackets instead of hard edges."""
    x, y, w, h = box
    lx = max(8, int(w * length))
    ly = max(8, int(h * length))
    for p1, p2 in (
        ((x, y), (x + lx, y)), ((x, y), (x, y + ly)),
        ((x + w, y), (x + w - lx, y)), ((x + w, y), (x + w, y + ly)),
        ((x, y + h), (x + lx, y + h)), ((x, y + h), (x, y + h - ly)),
        ((x + w, y + h), (x + w - lx, y + h)), ((x + w, y + h), (x + w, y + h - ly)),
    ):
        cv2.line(img, p1, p2, color, thick, cv2.LINE_AA)


def face_tag(img: np.ndarray, face: FaceDrawData) -> None:
    """The chip above (or inside) each face: identity, age, gender, state."""
    x, y, w, h = face.box
    s = 0.46
    line1: list[tuple[str, tuple[int, int, int]]] = []
    if face.name:
        line1.append((face.name, face.color))
        if face.name_conf:
            line1.append((f"{face.name_conf:.0%}", DIM))
    else:
        line1.append((f"SUBJECT {face.track_id:02d}", face.color))
    line2: list[tuple[str, tuple[int, int, int]]] = []
    for part in (face.gender, face.age):
        if part:
            line2.append((part, TEXT))
    if face.emotion:
        line2.append((face.emotion.upper(), MINT))
    if face.looking:
        line2.append(("TRACKING", MINT))
    elif face.blinking:
        line2.append(("BLINK", AMBER))

    def _measure(parts):
        return sum(cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, s, 1)[0][0] + 10
                   for t, _ in parts)

    pad = 8
    bw = max(_measure(line1), _measure(line2)) + 2 * pad
    bh = 24 + (20 if line2 else 0)
    bx = int(np.clip(x + w // 2 - bw // 2, 4, max(4, img.shape[1] - bw - 4)))
    by = y - bh - 8
    if by < 4:
        by = y + 4

    panel(img, (bx, by, bw, bh), alpha=0.72, radius=8, color=BG,
          border=face.color if face.name else None)
    cv2.rectangle(img, (bx, by + 5), (bx + 3, by + bh - 5), face.color, -1)

    cx = bx + pad + 4
    for label, color in line1:
        tw, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, s, 1)[0]
        text(img, label, (cx, by + 17), s, color, 1, shadow=False)
        cx += tw + 10
    if line2:
        cx = bx + pad + 4
        for label, color in line2:
            tw, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, s - 0.04, 1)[0]
            text(img, label, (cx, by + 36), s - 0.04, color, 1, shadow=False)
            cx += tw + 10


def attention_ring(img: np.ndarray, box: tuple[int, int, int, int],
                   ratio: float, color, radius: int = 13) -> None:
    """Small circular gauge near the top-right of a face box."""
    x, y, w, _ = box
    center = (x + w - 4, max(16, y + 6))
    cv2.circle(img, center, radius, FAINT, 2, cv2.LINE_AA)
    cv2.ellipse(img, center, (radius, radius), -90, 0,
                max(2.0, 360.0 * float(np.clip(ratio, 0, 1))), color, 2, cv2.LINE_AA)


# ── Mesh, gaze, 3D axis ───────────────────────────────────────────────────

def face_mesh(img: np.ndarray, landmarks: np.ndarray, color, mode: str = "points") -> None:
    """478-vertex facial mesh: topology wireframe plus soft vertices."""
    if landmarks is None or landmarks.shape[0] < 468:
        return
    pts = landmarks.astype(np.int32)
    if mode == "full":
        for wire in _MESH_WIRES:
            for a, b in wire:
                cv2.line(img, tuple(pts[a]), tuple(pts[b]), color, 1, cv2.LINE_AA)
    step = 2 if mode == "full" else 3
    for p in pts[::step]:
        cv2.circle(img, tuple(p), 1, color, -1, cv2.LINE_AA)


def dashed_line(img: np.ndarray, p1, p2, color, dash: float = 7.0,
                gap: float = 6.0, thick: int = 1) -> None:
    """Anti-aliased dashed segment (OpenCV has no dash support)."""
    p1, p2 = np.asarray(p1, np.float64), np.asarray(p2, np.float64)
    span = np.linalg.norm(p2 - p1)
    if span < 1e-3:
        return
    direction = (p2 - p1) / span
    pos = 0.0
    while pos < span:
        end = min(pos + dash, span)
        cv2.line(img, tuple((p1 + direction * pos).astype(int)),
                 tuple((p1 + direction * end).astype(int)), color, thick,
                 cv2.LINE_AA)
        pos = end + gap


def gaze_rays(img: np.ndarray, landmarks: np.ndarray, direction: np.ndarray | None,
              target: np.ndarray | None, color, looking: bool = False,
              length: float = 64.0) -> None:
    """Short eye rays along the 3D gaze vector + an attention reticle.

    Dashed rays show where the eyes point; the reticle sits at the gaze's
    intersection with a plane 30 cm in front of the lens — right at the
    viewer when the person looks into the camera.
    """
    if landmarks is None or landmarks.shape[0] < 478:
        return
    if direction is not None:
        two_d = np.array([direction[0], -direction[1]], dtype=np.float64)
        norm = np.linalg.norm(two_d)
        if norm > 1e-4:
            delta = two_d / norm * length
            for iris in (468, 473):
                origin = landmarks[iris]
                dashed_line(img, origin, origin + delta, color)
    if target is not None:
        tx, ty = int(target[0]), int(target[1])
        if 0 <= tx < img.shape[1] and 0 <= ty < img.shape[0]:
            if looking:
                cv2.circle(img, (tx, ty), 7, color, 1, cv2.LINE_AA)
                cv2.circle(img, (tx, ty), 12, color, 1, cv2.LINE_AA)
            else:
                cv2.drawMarker(img, (tx, ty), color, cv2.MARKER_TILTED_CROSS,
                               11, 1, cv2.LINE_AA)


def face_normal(img: np.ndarray, landmarks: np.ndarray, rotation: np.ndarray,
                color) -> None:
    """Project the face's 3D normal (canonical +Z) as a depth cue from the nose."""
    if landmarks is None or landmarks.shape[0] < 478 or rotation is None:
        return
    nose_tip = landmarks[4]
    bridge = landmarks[168]
    d = np.asarray(rotation, dtype=np.float64)[:3, :3] @ np.array([0.0, 0.0, 1.0])
    d2 = np.array([d[0], d[1]])
    norm = np.linalg.norm(d2)
    if norm < 1e-6:
        return
    d2 = d2 / norm * 46
    anchor = (bridge + (nose_tip - bridge) * 0.62).astype(int)
    tip = (anchor + d2).astype(int)
    cv2.arrowedLine(img, tuple(anchor), tuple(tip), color, 1, cv2.LINE_AA, tipLength=0.28)
    cv2.circle(img, tuple(nose_tip.astype(int)), 2, color, -1, cv2.LINE_AA)


def pitch_gauge(img: np.ndarray, x: int, y: int, value: float, color) -> None:
    """Tiny horizon gauge for head pitch next to the face."""
    w, h = 34, 12
    cv2.rectangle(img, (x, y), (x + w, y + h), FAINT, 1)
    offset = int(np.clip(value, -30, 30) / 30 * (h // 2))
    cv2.line(img, (x + 2, y + h // 2 + offset), (x + w - 2, y + h // 2 + offset),
             color, 1, cv2.LINE_AA)


# ── HUD ────────────────────────────────────────────────────────────────────

def hud(img: np.ndarray, *, fps: float, settings, source_label: str,
        faces: list[FaceDrawData], session_start: float,
        paused: bool, recording: bool, frame_count: int,
        message: str | None = None) -> None:
    """Top bar, live intel sidebar, FPS graph, footer help, alerts."""
    h, w = img.shape[:2]
    now = time.time()

    # Top bar
    panel(img, (0, 0, w, 44), alpha=0.68, radius=0, color=BG)
    cv2.line(img, (0, 44), (w, 44), (48, 52, 64), 1)
    live = MINT if not paused else AMBER
    cv2.circle(img, (22, 22), 6, live, -1, cv2.LINE_AA)
    cv2.circle(img, (22, 22), 10, live, 1, cv2.LINE_AA)
    text(img, "ARGUS", (40, 29), 0.62, WHITE, 2)
    text(img, "FACE INTELLIGENCE", (112, 28), 0.4, DIM, 1)
    text(img, source_label, (w // 2, 28), 0.46, TEXT, 1, align="center")
    text(img, time.strftime("%H:%M:%S"), (w - 16, 28), 0.5, TEXT, 1, align="right")

    # Right intel sidebar
    sw = 252
    sx, sy = w - sw - 14, 58
    rows = [
        ("SUBJECTS", f"{len(faces):02d}", CYAN),
        ("SESSION", time.strftime("%H:%M:%S", time.gmtime(max(0.0, now - session_start))), TEXT),
        ("FRAME", f"{frame_count:06d}", TEXT),
        ("PIPELINE", f"{fps:5.1f} FPS", MINT if fps >= 18 else AMBER),
        ("AGE MODEL", "MORPH · MobileNetV2", DIM),
        ("MESH", settings.mesh_mode.value.upper(), DIM),
    ]
    sh = 30 + 22 * len(rows) + 86 + (30 + 22 * min(len(faces), 5) if faces else 0)
    panel(img, (sx, sy, sw, sh), alpha=0.6, radius=12, color=BG, border=(46, 50, 62))
    accent_line(img, sx, sy + 1, sw, CYAN)
    text(img, "TELEMETRY", (sx + 16, sy + 24), 0.44, WHITE, 1)
    ry = sy + 46
    for label, value, color in rows:
        text(img, label, (sx + 16, ry), 0.4, DIM, 1, shadow=False)
        text(img, value, (sx + sw - 16, ry), 0.46, color, 1, align="right")
        cv2.line(img, (sx + 16, ry + 6), (sx + sw - 16, ry + 6), (36, 40, 50), 1)
        ry += 22

    # FPS sparkline
    gy = ry + 8
    text(img, "THROUGHPUT", (sx + 16, gy), 0.38, DIM, 1, shadow=False)
    gx, gw, gh = sx + 16, sw - 32, 34
    cv2.rectangle(img, (gx, gy + 8), (gx + gw, gy + 8 + gh), (30, 34, 44), -1)
    _FPS_HISTORY.append(fps)
    del _FPS_HISTORY[:-60]
    pts = [(gx + int(i * gw / 60), gy + 8 + gh - int(min(v, 60) / 60 * gh))
           for i, v in enumerate(_FPS_HISTORY)]
    if len(pts) > 1:
        cv2.polylines(img, [np.array(pts)], False, MINT, 1, cv2.LINE_AA)
    ry = gy + 8 + gh + 20

    if faces:
        text(img, "SUBJECT INDEX", (sx + 16, ry), 0.4, WHITE, 1)
        for face in faces[:5]:
            ry += 22
            cv2.circle(img, (sx + 22, ry - 4), 4, face.color, -1, cv2.LINE_AA)
            label = face.name or f"SUBJECT {face.track_id:02d}"
            text(img, label[:16], (sx + 34, ry), 0.4, TEXT, 1, shadow=False)
            bits = []
            if face.gender:
                bits.append(face.gender[0].upper())
            if face.age:
                bits.append(face.age)
            if face.emotion:
                bits.append(face.emotion[:4])
            text(img, " ".join(bits), (sx + sw - 16, ry), 0.4, DIM, 1,
                 align="right", shadow=False)
        if len(faces) > 5:
            text(img, f"+{len(faces) - 5} more", (sx + 34, ry + 18), 0.38, FAINT, 1)

    # Bottom bar
    panel(img, (0, h - 34, w, 34), alpha=0.66, radius=0, color=BG)
    hints = ("P pause · M mesh · S snapshot · G gallery · F fullscreen · "
             "V visual mode · D free data · H help · ESC quit")
    text(img, hints, (16, h - 12), 0.4, DIM, 1, shadow=False)
    if recording:
        blink = int(now * 2) % 2 == 0
        cv2.circle(img, (w - 64, h - 17), 5, CORAL if blink else INK, -1, cv2.LINE_AA)
        text(img, "REC", (w - 52, h - 12), 0.44, CORAL, 1, shadow=False)

    if paused:
        _center_banner(img, "PAUSED", "press P to resume")
    if message:
        _toast(img, message)


def _center_banner(img: np.ndarray, title: str, sub: str) -> None:
    h, w = img.shape[:2]
    bw, bh = 320, 86
    x, y = (w - bw) // 2, (h - bh) // 2
    panel(img, (x, y, bw, bh), alpha=0.82, radius=14, color=BG, border=(70, 76, 92))
    text(img, title, (w // 2, y + 44), 1.1, WHITE, 2, align="center")
    text(img, sub, (w // 2, y + 68), 0.44, DIM, 1, align="center")


def _toast(img: np.ndarray, message: str) -> None:
    h, w = img.shape[:2]
    tw = cv2.getTextSize(message, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0]
    bw = tw + 44
    x, y = (w - bw) // 2, h - 34 - 46
    panel(img, (x, y, bw, 34), alpha=0.85, radius=10, color=BG, border=(70, 76, 92))
    text(img, message, (w // 2, y + 22), 0.5, TEXT, 1, align="center")


# ── Welcome / idle screen ─────────────────────────────────────────────────

def welcome(img: np.ndarray, camera_errors: Sequence[int] = ()) -> None:
    """Shown when no frame source delivers data yet."""
    h, w = img.shape[:2]
    img[:] = BG
    for i, line in enumerate(BANNER.strip("\n").splitlines()):
        text(img, line, (w // 2, 90 + i * 26), 0.62, CYAN, 1, align="center",
             shadow=False)
    y = h // 2 - 10
    text(img, "Waiting for a camera feed…", (w // 2, y), 0.7, WHITE, 1,
         align="center", shadow=False)
    if camera_errors:
        tried = ", ".join(str(i) for i in camera_errors)
        text(img, f"cameras {tried} unavailable — connect one, press R to rescan, "
                  "or drop a video file on this window",
             (w // 2, y + 34), 0.46, DIM, 1, align="center", shadow=False)
    text(img, "Press V for a visual test pattern · T to test the intelligence pipeline",
         (w // 2, y + 66), 0.46, MINT, 1, align="center", shadow=False)


# ── Scene composition ─────────────────────────────────────────────────────

def draw_scene(img: np.ndarray, faces: Iterable[FaceDrawData], settings,
               poses: Mapping[int, HeadPose] | None = None) -> None:
    """Draw mesh, boxes, tags, gaze and gauges for every visible face."""
    for face in faces:
        color = face.color
        has_mesh = face.landmarks is not None and face.landmarks.shape[0] >= 478
        if settings.mesh_mode.value != "off" and has_mesh:
            face_mesh(img, face.landmarks, MINT if face.looking else color,
                      settings.mesh_mode.value)
        if face.gaze_dir is not None and has_mesh:
            gaze_rays(img, face.landmarks, face.gaze_dir, face.gaze_target,
                      MINT if face.looking else AMBER, face.looking)
        if has_mesh and face.rotation is not None:
            face_normal(img, face.landmarks, face.rotation,
                        MINT if face.looking else FAINT)
        corner_box(img, face.box, color, thick=2)
        face_tag(img, face)
        x, y, w, h = face.box
        if face.attention is not None:
            attention_ring(img, face.box, face.attention,
                           MINT if face.looking else FAINT)
        if face.yaw is not None and face.pitch is not None:
            pitch_gauge(img, x, y + h + 10, face.pitch, color)
            text(img, f"Y{face.yaw:+.0f} P{face.pitch:+.0f} R{face.roll:+.0f}",
                 (x + 40, y + h + 20), 0.36, DIM, 1)
        if face.distance_cm is not None:
            text(img, f"~{face.distance_cm / 100:.1f} m", (x, y + h + 34),
                 0.38, color, 1)


def snapshot(img: np.ndarray, faces: Sequence[FaceDrawData], path) -> None:
    """Save a BGR frame with a small footer watermark."""
    out = img.copy()
    h, w = out.shape[:2]
    panel(out, (0, h - 26, w, 26), alpha=0.7, radius=0, color=BG)
    text(out, f"ARGUS · {time.strftime('%Y-%m-%d %H:%M:%S')} · {len(faces)} subject(s)",
         (w - 12, h - 9), 0.4, DIM, 1, align="right", shadow=False)
    cv2.imwrite(str(path), out)
