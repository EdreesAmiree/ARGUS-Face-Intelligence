"""Thin inference wrappers around each model in the stack."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from . import diagnostics, models
from .quiet import native_quiet, silence_opencv

silence_opencv()

EMOTIONS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
GENDERS = ["male", "female"]


def softmax(logits: np.ndarray) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64).ravel()
    z = np.exp(z - z.max())
    return z / z.sum()


def _maybe_softmax(raw: np.ndarray) -> np.ndarray:
    """Accept probabilities as-is; convert logits otherwise."""
    flat = np.asarray(raw, dtype=np.float64).ravel()
    if flat.min() >= 0.0 and abs(float(flat.sum()) - 1.0) < 1e-3:
        return flat
    return softmax(flat)


def fit_to_square(x: int, y: int, w: int, h: int, frame_w: int, frame_h: int,
                  margin: float = 0.12) -> tuple[int, int, int, int]:
    """Square crop around a face with margin, clipped to the frame."""
    side = int(max(w, h) * (1.0 + margin))
    cx, cy = x + w / 2, y + h / 2
    x0 = int(np.clip(cx - side / 2, 0, max(0, frame_w - 1)))
    y0 = int(np.clip(cy - side / 2, 0, max(0, frame_h - 1)))
    return x0, y0, min(side, frame_w - x0), min(side, frame_h - y0)


@dataclass
class Detection:
    """One detected face in full-resolution frame coordinates."""

    x: int
    y: int
    w: int
    h: int
    landmarks: np.ndarray   # (5, 2) right eye, left eye, nose, right mouth, left mouth
    score: float
    face_row: np.ndarray    # raw YuNet row (needed by FaceRecognizerSF.alignCrop)


class FaceDetector:
    """YuNet (2023) — fast, accurate, runs on CPU at video rates."""

    def __init__(self, score_threshold: float = 0.6, nms: float = 0.3, top_k: int = 200):
        self._det = cv2.FaceDetectorYN.create(
            str(models.model_path("detector")), "", (320, 320),
            score_threshold, nms, top_k,
        )
        self._size: tuple[int, int] = (0, 0)

    def detect(self, frame: np.ndarray) -> list[Detection]:
        h, w = frame.shape[:2]
        if (w, h) != self._size:
            self._det.setInputSize((w, h))
            self._size = (w, h)
        _, faces = self._det.detect(frame)
        out: list[Detection] = []
        if faces is None:
            return out
        for row in faces:
            x, y, fw, fh = row[:4]
            out.append(Detection(
                x=int(x), y=int(y), w=int(fw), h=int(fh),
                landmarks=row[4:14].reshape(5, 2).copy(),
                score=float(row[14]),
                face_row=row.copy(),
            ))
        return out


@dataclass
class Mesh:
    landmarks: np.ndarray              # (478, 3) crop-pixel coordinates
    transformation: np.ndarray         # (4, 4) canonical -> camera
    bbox: tuple[float, float, float, float]
    blendshapes: dict[str, float]


class FaceMesher:
    """MediaPipe FaceLandmarker: 478-point mesh, head pose and blendshapes.

    Imports target the *specific* task modules, never the ``vision``
    package: its ``__init__`` pulls in ``drawing_styles``, which imports
    matplotlib — an excluded dependency in the packaged build, where it
    made every mesh pass fail with ModuleNotFoundError.
    """

    def __init__(self, max_faces: int):
        self._max_faces = max_faces
        self._landmarker = None

    def _lazy(self):
        if self._landmarker is None:
            import mediapipe as mp
            from mediapipe.tasks.python.core.base_options import BaseOptions
            from mediapipe.tasks.python.vision import face_landmarker
            from mediapipe.tasks.python.vision.core.vision_task_running_mode import (
                VisionTaskRunningMode)

            model_file = models.model_path("mesher")
            if not model_file.is_file():
                raise FileNotFoundError(
                    f"mesh model missing: {model_file} "
                    f"(frozen={getattr(__import__('sys'), 'frozen', False)})")

            options = face_landmarker.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(model_file)),
                running_mode=VisionTaskRunningMode.IMAGE,   # stateless per-crop pass
                num_faces=1,
                min_face_detection_confidence=0.3,
                min_face_presence_confidence=0.3,
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=True,
            )
            mp_version = getattr(mp, "__version__", "?")
            diagnostics.log_event("mesh", f"initializing FaceLandmarker "
                                          f"(mediapipe {mp_version}, model={model_file})")
            with native_quiet():
                self._landmarker = face_landmarker.FaceLandmarker.create_from_options(options)
            diagnostics.log_event("mesh", "FaceLandmarker ready")
        return self._landmarker

    def close(self) -> None:
        """Close the native landmarker (and silence its noisy __del__)."""
        landmarker, self._landmarker = self._landmarker, None
        if landmarker is not None:
            with native_quiet():
                try:
                    landmarker.close()
                except Exception:
                    pass

    def detect_crop(self, crop: np.ndarray) -> list[Mesh]:
        """Single-face pass on a tight crop.

        Running the landmarker per face gives precision landmarks (the
        face fills the frame), recovers faces a whole-frame pass misses,
        and shrinks each pass to a fraction of the pixels. Landmarks are
        returned in crop-pixel coordinates; the caller maps them back.
        """
        import mediapipe as mp
        rgb = np.ascontiguousarray(crop[:, :, ::-1])
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        try:
            result = self._lazy().detect(image)
        except Exception as error:      # surfaced by the engine, logged here
            diagnostics.log_failure("mesh", error, "landmark inference failed")
            raise
        return self._collect(result, source_size=(crop.shape[1], crop.shape[0]))

    @staticmethod
    def _collect(result, source_size: tuple[int, int]) -> list["Mesh"]:
        meshes: list[Mesh] = []
        for i, lm in enumerate(result.face_landmarks or []):
            pts = np.array([(p.x * source_size[0], p.y * source_size[1], p.z)
                            for p in lm], dtype=np.float32)
            xs, ys = pts[:, 0], pts[:, 1]
            bbox = (float(xs.min()), float(ys.min()),
                    float(xs.max() - xs.min()), float(ys.max() - ys.min()))
            transform = np.asarray(
                result.facial_transformation_matrixes[i], dtype=np.float64)
            blends: dict[str, float] = {}
            if result.face_blendshapes:
                for cat in result.face_blendshapes[i]:
                    blends[cat.category_name] = float(cat.score)
            meshes.append(Mesh(landmarks=pts, transformation=transform,
                               bbox=bbox, blendshapes=blends))
        return meshes


class FaceEmbedder:
    """SFace embeddings + certified alignment for recognition."""

    def __init__(self):
        self._rec = cv2.FaceRecognizerSF_create(str(models.model_path("recognizer")), "")

    def align(self, frame: np.ndarray, detection: Detection) -> np.ndarray:
        """112x112 aligned face crop in BGR."""
        return self._rec.alignCrop(frame, detection.face_row)

    def embed(self, aligned: np.ndarray) -> np.ndarray:
        feat = self._rec.feature(aligned).ravel().astype(np.float32)
        return feat / (np.linalg.norm(feat) + 1e-9)


@dataclass
class DemographicEstimate:
    """One gender-age pass: gender, confidence and estimated age in years."""

    gender: str
    gender_confidence: float
    age: float
    age_confidence: float


class GenderAgeAnalyzer:
    """InsightFace gender-age regressor (MORPH-trained, MobileNetV2).

    A single 96x96 pass replaces a pair of 224x224 classifiers: ~4x fewer
    pixels to push through the network means far higher throughput, and the
    MORPH-trained head regresses a real age instead of snapping into wide
    brackets — the difference between "~28y" for a 14-year-old and the truth.

    Output layout (verified against ground-truth portraits):
        out[0], out[1] : symmetric gender margins; male  <=> out[1] > out[0]
        out[2]         : age / 100
    """

    INPUT = 96
    AGE_MIN, AGE_MAX = 1.0, 95.0

    def __init__(self):
        self._session = models.session("genderage")
        self._input = self._session.get_inputs()[0].name

    def analyze(self, face_bgr: np.ndarray) -> DemographicEstimate:
        rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
        rgb = cv2.resize(rgb, (self.INPUT, self.INPUT), interpolation=cv2.INTER_AREA)
        blob = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])
        out = self._session.run(None, {self._input: blob})[0].ravel().astype(np.float32)

        margin = float(out[1] - out[0])
        p_male = float(1.0 / (1.0 + math.exp(-2.0 * margin)))
        gender = "male" if p_male >= 0.5 else "female"
        confidence = p_male if gender == "male" else 1.0 - p_male

        raw_age = float(out[2]) * 100.0
        age = float(np.clip(raw_age, self.AGE_MIN, self.AGE_MAX))
        # Regressor confidence: peers lean on the age head's own certainty —
        # extreme margins indicate a clear signal, mid margins mean uncertain.
        age_conf = float(np.clip(1.0 - abs(margin) / 12.0, 0.05, 0.98))
        return DemographicEstimate(gender, confidence, age, age_conf)


class EmotionRecognizer:
    """MobileFaceNet (Progressive Teacher): 7-class expression probabilities."""

    def __init__(self):
        self._session = models.session("emotion")
        self._input = self._session.get_inputs()[0].name

    def predict(self, aligned_bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb = (rgb - 0.5) / 0.5
        blob = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])
        raw = self._session.run(None, {self._input: blob})[0]
        return _maybe_softmax(raw).astype(np.float32)

    @staticmethod
    def refine_with_blendshapes(probs: np.ndarray,
                                blends: dict[str, float]) -> np.ndarray:
        """Fuse expression logits with mesh blendshapes for stabler emotion."""
        if not blends:
            return probs
        smile = blends.get("mouthSmileLeft", 0.0) + blends.get("mouthSmileRight", 0.0)
        frown = blends.get("mouthFrownLeft", 0.0) + blends.get("mouthFrownRight", 0.0)
        jaw = blends.get("jawOpen", 0.0)
        brow = blends.get("browDownLeft", 0.0) + blends.get("browDownRight", 0.0)
        boosted = probs.copy()
        boosted[EMOTIONS.index("happy")] += 0.55 * max(0.0, smile - 0.35)
        boosted[EMOTIONS.index("sad")] += 0.25 * max(0.0, frown - 0.3)
        boosted[EMOTIONS.index("surprise")] += 0.35 * max(0.0, jaw - 0.5) * (1.0 - smile)
        boosted[EMOTIONS.index("angry")] += 0.18 * max(0.0, brow - 0.45)
        total = boosted.sum()
        return boosted / total if total > 0 else probs


def focus_score(aligned_bgr: np.ndarray) -> float:
    """0..1 sharpness score from Laplacian variance (blur detection)."""
    gray = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2GRAY)
    var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return float(np.clip(var / 140.0, 0.0, 1.0))


def exposure_level(crop_bgr: np.ndarray) -> str:
    mean = float(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY).mean())
    if mean < 55:
        return "dim"
    if mean > 185:
        return "bright"
    return "ok"


def ema(old: Optional[np.ndarray | float], new, alpha: float):
    if old is None:
        return new
    return old * (1 - alpha) + new * alpha
