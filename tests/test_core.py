"""Fast unit tests for the model-free core (no camera, no GUI needed).

Run:  python -m pytest tests/ -q     (or directly: python tests/test_core.py)
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from argus.geometry import (eye_aspect_ratio, fit_head_pose, face_quality,
                            iris_offsets)
from argus.identity import FaceGallery
from argus.inferencers import EMOTIONS, GenderAgeAnalyzer, softmax
from argus.security import (SecurityLedger, ThreatMonitor, embed_fingerprint,
                            face_fingerprint)
from argus.tracker import Tracker, iou


# ── geometry ──────────────────────────────────────────────────────────────
def test_iou_basics():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (20, 20, 10, 10)) == 0.0
    assert 0.3 < iou((0, 0, 10, 10), (5, 0, 10, 10)) < 0.4


def test_head_pose_identity():
    pose = fit_head_pose(np.eye(4))
    assert abs(pose.yaw) < 1e-6 and abs(pose.pitch) < 1e-6 and abs(pose.roll) < 1e-6


def test_head_pose_yaw_rotation():
    angle = math.radians(30)
    matrix = np.eye(4)
    # rotate about canonical Y (vertical axis) -> yaw
    matrix[0, 0], matrix[0, 2] = math.cos(angle), math.sin(angle)
    matrix[2, 0], matrix[2, 2] = -math.sin(angle), math.cos(angle)
    pose = fit_head_pose(matrix)
    assert 29 < abs(pose.yaw) < 31


def test_eye_aspect_ratio_range():
    open_eye = np.array([[0, 0], [3, -2], [7, -2], [10, 0], [7, 2], [3, 2]], float)
    shut_eye = np.array([[0, 0], [3, -0.1], [7, -0.1], [10, 0], [7, 0.1], [3, 0.1]], float)
    assert eye_aspect_ratio(open_eye) > 0.6
    assert eye_aspect_ratio(shut_eye) < 0.15


def test_iris_offsets_centred():
    lm = np.zeros((478, 2), np.float32)
    # left eye frame
    lm[33] = (100, 100); lm[133] = (140, 100)
    lm[159] = (120, 96); lm[145] = (120, 104)
    lm[468] = (120, 100)
    # right eye frame
    lm[362] = (200, 100); lm[263] = (240, 100)
    lm[386] = (220, 96); lm[374] = (220, 104)
    lm[473] = (220, 100)
    h, v = iris_offsets(lm)
    assert abs(h) < 0.05 and abs(v) < 0.05


# ── attributes ────────────────────────────────────────────────────────────
def test_softmax_normalizes():
    raw = softmax(np.array([1.0, 2.0, 3.0]))
    assert abs(raw.sum() - 1.0) < 1e-9
    assert raw.argmax() == 2


def test_genderage_output_decoding():
    """The regressor's output layout is pinned: male => out[1] > out[0], age = out[2]*100."""

    class _FakeSession:
        def __init__(self, payload):
            self._payload = np.asarray(payload, np.float32).reshape(1, 3)

        def run(self, *_args, **_kwargs):
            return [self._payload]

        def get_inputs(self):
            class _In:
                name = "data"

            return [_In()]

    analyzer = GenderAgeAnalyzer.__new__(GenderAgeAnalyzer)
    analyzer._session = _FakeSession([-4.0, 4.0, 0.14])   # male margin, 14 years
    analyzer._input = "data"

    face = np.zeros((96, 96, 3), np.uint8)
    result = analyzer.analyze(face)
    assert result.gender == "male"
    assert 13.5 <= result.age <= 14.5
    assert 0.0 < result.gender_confidence <= 1.0

    analyzer._session = _FakeSession([4.0, -4.0, 0.28])   # female margin, 28 years
    result = analyzer.analyze(face)
    assert result.gender == "female"
    assert 27.5 <= result.age <= 28.5


def test_emotion_table():
    assert EMOTIONS[3] == "happy" and len(EMOTIONS) == 7


# ── tracker ───────────────────────────────────────────────────────────────
def test_tracker_assigns_and_survives_dropout():
    tracker = Tracker(max_missed=3)
    first = tracker.update([(0, 0, 50, 50)])
    track_id = first[0]
    # jittered detection, same face
    tracker.update([(4, 3, 50, 50)])
    assert tracker.visible()[0].id == track_id
    # detection dropout — track survives its memory window
    tracker.update([])
    tracker.update([])
    assert not tracker.visible()
    assert len(tracker.tracks) == 1
    # reappears nearby — same identity
    again = tracker.update([(6, 4, 50, 50)])
    assert again[0] == track_id
    # vanishes long enough to expire
    for _ in range(6):
        tracker.update([])
    assert tracker.tracks == []


def test_tracker_two_people():
    tracker = Tracker()
    ids = tracker.update([(0, 0, 50, 50), (400, 0, 50, 50)])
    assert len(set(ids.values())) == 2
    swapped = tracker.update([(402, 0, 50, 50), (2, 0, 50, 50)])
    by_position = {box: tid for box, tid in swapped.items()}
    assert by_position[0] == ids[1]      # left box now matches the right person
    assert by_position[1] == ids[0]


# ── identity gallery ──────────────────────────────────────────────────────
def _embedding(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vec = rng.normal(size=128).astype(np.float32)
    return vec / np.linalg.norm(vec)


def test_gallery_roundtrip_and_match():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "gallery.json"
        gallery = FaceGallery(path)
        alice = _embedding(1)
        gallery.register("Alice", alice)
        assert gallery.names == ["Alice"]

        match, score = gallery.match(alice * 0.99 + 0.01, threshold=0.36)
        assert match == "Alice" and score > 0.9

        nobody, _ = gallery.match(_embedding(7), threshold=0.36)
        assert nobody is None

        reloaded = FaceGallery(path)
        assert reloaded.names == ["Alice"]
        assert reloaded.match(alice, threshold=0.36)[0] == "Alice"
        data = json.loads(path.read_text())
        assert data["people"][0]["name"] == "Alice"
        assert len(data["people"][0]["embeddings"]) == 1


def test_gallery_caps_embeddings():
    with tempfile.TemporaryDirectory() as tmp:
        gallery = FaceGallery(Path(tmp) / "g.json", max_per_person=3)
        for seed in range(6):
            gallery.register("Bob", _embedding(seed))
        assert len(gallery.person("Bob").embeddings) == 3


# ── quality ───────────────────────────────────────────────────────────────
def test_face_quality_bounds():
    lm = np.zeros((478, 2), np.float32)
    lm[234] = (300, 200); lm[454] = (440, 200)
    lm[33] = (330, 180); lm[133] = (360, 180)
    lm[362] = (390, 180); lm[263] = (420, 180)
    pose = fit_head_pose(np.eye(4))
    score = face_quality(lm, pose, 1280)
    assert 0.0 <= score <= 1.0
    assert score > 0.4                   # big, frontal face scores well


# ── security ──────────────────────────────────────────────────────────────
def test_ledger_chain_and_tamper_detection():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "audit.jsonl"
        ledger = SecurityLedger(path=path)
        for i in range(6):
            ledger.append("FACE_SEEN", f"S{i:02d}", {"n": i})
        report = ledger.verify()
        assert report["valid"] and report["entries"] == 6

        lines = path.read_text().splitlines()
        record = json.loads(lines[3])
        record["subject"] = "MALLORY"
        lines[3] = json.dumps(record)
        path.write_text("\n".join(lines) + "\n")
        tampered = ledger.verify()
        assert not tampered["valid"]
        assert tampered["broken_at"] == 4          # 1-based sequence position

        lines = path.read_text().splitlines()
        path.write_text("\n".join(lines[:1] + lines[2:]) + "\n")
        assert not ledger.verify()["valid"]          # deletion breaks the chain too


def test_ledger_not_replayable_across_instances():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "audit.jsonl"
        first = SecurityLedger(path=path)
        first.append("A", "x")
        second = SecurityLedger(path=path)          # reloads the tail
        second.append("B", "y")
        recomputed = SecurityLedger(path=path).verify()
        assert recomputed["valid"] and recomputed["entries"] == 2


def test_fingerprints_stable_and_distinct():
    assert face_fingerprint("Alice") == face_fingerprint("Alice")
    assert face_fingerprint("Alice") != face_fingerprint("Bob")
    assert face_fingerprint(None) == "UNKNOWN"
    rng = np.random.default_rng(3)
    emb = rng.normal(size=128).astype(np.float32)
    assert len(embed_fingerprint(emb)) == 16
    assert embed_fingerprint(emb) != embed_fingerprint(rng.normal(size=128))


def test_threat_monitor_crowd_alert():
    monitor = ThreatMonitor(crowd_limit=3, window_seconds=10.0)
    alerts = []
    for i, now in enumerate((100.0, 101.0, 102.0)):
        alerts = monitor.observe(f"FP{i}", identified=False, now=now)
    kinds = {a["kind"] for a in alerts}
    assert "CROWD_SURGE" in kinds


# ── packaging regression guards ──────────────────────────────────────────
def test_mesher_does_not_import_vision_package():
    """Importing the `vision` package pulls in matplotlib via drawing_utils.

    FaceMesher must import concrete task submodules so that a frozen build
    without matplotlib in the import path can still create a landmarker.
    """
    import inspect
    from argus import inferencers
    source = inspect.getsource(inferencers.FaceMesher)
    assert "from mediapipe.tasks.python import vision" not in source
    assert "face_landmarker" in source


def test_spec_bundles_mediapipe_native_lib():
    """The ctypes-loaded core must be collected as a binary, and matplotlib
    must NOT be excluded (mediapipe imports it unconditionally)."""
    import ast
    from pathlib import Path

    spec_path = Path(__file__).resolve().parent.parent / "argus.spec"
    spec = spec_path.read_text()
    assert 'binaries = collect_dynamic_libs("mediapipe")' in spec

    # Parse the excludes list properly (comments carry apostrophes).
    stripped = "\n".join(line for line in spec.splitlines()
                         if not line.strip().startswith("#"))
    tree = ast.parse(stripped)
    excludes: list[str] = []
    for node in ast.walk(tree):
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and getattr(node.targets[0], "id", "") == "excludes"):
            excludes = [e.value for e in node.value.elts]
    assert excludes, "could not locate the excludes list in argus.spec"
    assert "matplotlib" not in excludes, (
        "matplotlib must be bundled: mediapipe imports it unconditionally")
    assert all(e.startswith("matplotlib.") or "matplotlib" not in e
               for e in excludes)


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
    print("\nall tests passed" if not failures else f"\n{failures} test(s) failed")
    sys.exit(1 if failures else 0)
