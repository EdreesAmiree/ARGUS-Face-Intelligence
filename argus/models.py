"""ONNX runtime plumbing: providers, sessions, and the model registry."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import onnxruntime as ort

from .config import MODELS_DIR

# Silence benign graph-migration warnings from classifier models.
ort.set_default_logger_severity(3)


@dataclass(frozen=True)
class ModelSpec:
    filename: str
    title: str
    sha256: str
    url: str


MODELS: dict[str, ModelSpec] = {
    "detector": ModelSpec(
        "face_detection_yunet_2023mar.onnx",
        "YuNet face detector (OpenCV Zoo)",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    ),
    "mesher": ModelSpec(
        "face_landmarker.task",
        "MediaPipe FaceLandmarker 478-point mesh",
        "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
    ),
    "recognizer": ModelSpec(
        "face_recognition_sface_2021dec.onnx",
        "SFace face recognition (OpenCV Zoo)",
        "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
    ),
    "genderage": ModelSpec(
        "genderage.onnx",
        "InsightFace gender-age regressor (MORPH, MobileNetV2)",
        "4fde69b1c810857b88c64a335084f1c3fe8f01246c9a191b48c7bb756d6652fb",
        "https://huggingface.co/fofr/comfyui/resolve/main/insightface/models/antelopev2/genderage.onnx",
    ),
    "emotion": ModelSpec(
        "facial_expression_recognition_mobilefacenet_2022july.onnx",
        "MobileFaceNet expression recognizer (OpenCV Zoo)",
        "4f61307602fc089ce20488a31d4e4614e3c9753a7d6c41578c854858b183e1a9",
        "https://github.com/opencv/opencv_zoo/raw/main/models/facial_expression_recognition/facial_expression_recognition_mobilefacenet_2022july.onnx",
    ),
}


class ModelMissingError(RuntimeError):
    pass


def model_path(key: str) -> Path:
    return MODELS_DIR / MODELS[key].filename


def models_available() -> bool:
    return all((MODELS_DIR / m.filename).is_file() for m in MODELS.values())


def ensure_models() -> None:
    missing = [m for m in MODELS.values() if not (MODELS_DIR / m.filename).is_file()]
    if missing:
        lines = [f"  ✗ {m.filename}  ({m.title})" for m in missing]
        raise ModelMissingError(
            "Missing model files:\n" + "\n".join(lines) +
            "\n\nRun  ./scripts/download_models.sh  (or  python scripts/download_models.py  on Windows)."
        )


def providers() -> list[str]:
    """Best available execution providers, GPU first."""
    available = ort.get_available_providers()
    prefs = [p for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CoreMLExecutionProvider")
             if p in available]
    return prefs + ["CPUExecutionProvider"]


def session(key: str) -> ort.InferenceSession:
    """Create an optimized ONNX session for a registered model."""
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = 0
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.log_severity_level = 3
    return ort.InferenceSession(str(model_path(key)), sess_options=opts, providers=providers())
