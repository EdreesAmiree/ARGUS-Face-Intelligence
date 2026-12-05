"""Integration tests: real models through the full engine (no GUI).

These run the actual ONNX / MediaPipe stack on the bundled demo portrait,
so they need the models downloaded (~90 MB) and take a few seconds.
Skip automatically if models are missing.

Run:  python -m pytest tests/ -q     (or directly: python tests/test_pipeline.py)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from argus.config import DEMO_IMAGE, Settings, SourceKind
from argus.models import MODELS, MODELS_DIR
from argus.testpattern import render_synthetic_scene

MODELS_PRESENT = all((MODELS_DIR / m.filename).is_file() for m in MODELS.values())
DEMO_PRESENT = DEMO_IMAGE.is_file()


def _engine():
    from argus.engine import ArgusEngine
    return ArgusEngine(Settings(source=SourceKind.DEMO))


def _warm(engine, frame, frames: int = 40):
    result = None
    for _ in range(frames):
        result = engine.process(frame, mirror=False)
    return result


def test_demo_detects_and_labels_faces():
    if not (MODELS_PRESENT and DEMO_PRESENT):
        print("  (skipped: models or demo asset missing)")
        return
    import cv2
    frame = cv2.imread(str(DEMO_IMAGE))
    assert frame is not None
    engine = _engine()
    try:
        result = _warm(engine, frame)
        assert len(result.faces) == 3, f"expected 3 faces, got {len(result.faces)}"
        for face in result.faces:
            assert face.gender in ("male", "female"), face.gender
            assert face.age is not None and face.age.endswith("y")
            assert face.emotion in ("angry", "disgust", "fear", "happy",
                                    "neutral", "sad", "surprise")
            assert face.landmarks is not None and face.landmarks.shape[0] == 478
            assert face.yaw is not None
            assert face.distance_cm is not None
        report = engine.report()
        assert report["subjects"] == 3
        assert all(f["box"][2] > 40 for f in report["faces"])
    finally:
        engine.shutdown()


def test_synthetic_scene_detected():
    if not MODELS_PRESENT:
        print("  (skipped: models missing)")
        return
    frame = render_synthetic_scene(1280, 720)
    engine = _engine()
    try:
        result = _warm(engine, frame, frames=40)
        assert len(result.faces) >= 2, f"expected ≥2 faces, got {len(result.faces)}"
    finally:
        engine.shutdown()


def test_blank_frame_no_faces():
    if not MODELS_PRESENT:
        print("  (skipped: models missing)")
        return
    frame = np.full((720, 1280, 3), 90, np.uint8)
    engine = _engine()
    try:
        result = _warm(engine, frame, frames=6)
        assert result.faces == []
    finally:
        engine.shutdown()


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"✓ {name}")
            except AssertionError as exc:
                failures += 1
                print(f"✗ {name}: {exc}")
            except Exception as exc:  # noqa: BLE001
                failures += 1
                print(f"✗ {name}: {type(exc).__name__}: {exc}")
    print("\nall pipeline tests passed" if not failures else f"\n{failures} failed")
    sys.exit(1 if failures else 0)
