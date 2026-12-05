"""ArgusEngine — the real-time analysis pipeline for a single video frame.

Per frame:
  1. detect faces           (YuNet, downscaled for speed)
  2. associate & track      (IoU tracker with occlusion memory)
  3. dense mesh + pose      (MediaPipe 478 landmarks, every frame)
  4. attributes             (age, gender, emotion, focus — time-sliced)
  5. identity               (SFace embedding vs. local gallery — time-sliced)
  6. compose                (HUD + per-face overlays -> annotated frame)

Heavy passes are time-sliced per track so the live loop never stalls:
the mesh refreshes every frame, attributes every few frames, and
recognition every couple of dozen frames — trickling toward certainty.
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from . import diagnostics
from .config import Settings
from .drawing import FaceDrawData, draw_scene, hud, snapshot
from .geometry import (HeadPose, analyze_gaze, face_quality, fit_head_pose)
from .identity import FaceGallery
from .security import (SecurityLedger, ThreatMonitor, embed_fingerprint,
                       redact_frame)
from .inferencers import (Detection, EmotionRecognizer, FaceDetector,
                          FaceEmbedder, FaceMesher, GenderAgeAnalyzer,
                          exposure_level, fit_to_square, focus_score)
from .tracker import Observation, Track, Tracker

LEFT_EYE = np.array([33, 160, 158, 133, 153, 144])
RIGHT_EYE = np.array([362, 385, 387, 263, 373, 380])


@dataclass
class FrameResult:
    annotated: np.ndarray
    faces: list[FaceDrawData]
    poses: dict[int, HeadPose] = field(default_factory=dict)


class ArgusEngine:
    """Owns the models, the tracker and the gallery; stateless about I/O."""

    def __init__(self, cfg: Settings):
        self.cfg = cfg
        self.gallery = FaceGallery()
        self.tracker = Tracker()
        self.detector = FaceDetector(cfg.det_threshold)
        self.mesher = FaceMesher(cfg.max_faces)
        self.demographics = GenderAgeAnalyzer()
        self.emotion = EmotionRecognizer()
        self.embedder = FaceEmbedder()

        self._fps_window: deque[float] = deque(maxlen=90)
        self.frame_count = 0
        self.session_start = time.time()
        self.message: Optional[str] = None
        self._message_time = 0.0
        self._slow_frames = 0
        self._interval_boost = 1     # 1 = full cadence; rises when frames get heavy
        self._pending_crops: dict[int, np.ndarray] = {}
        self._last_result: Optional[FrameResult] = None

        diagnostics.log_environment({
            "models dir": str(__import__("argus.models", fromlist=["MODELS_DIR"]).MODELS_DIR),
            "data dir": str(__import__("argus.config", fromlist=["DATA_DIR"]).DATA_DIR),
            "mesh mode": cfg.mesh_mode.value,
        })

        # security layer
        self.ledger = SecurityLedger()
        self.threats = ThreatMonitor()
        self.alerts: list[dict] = []
        self._last_sighting: dict[int, float] = {}
        self._ledger_boot()

    # ── public API ──────────────────────────────────────────────────────────
    @property
    def fps(self) -> float:
        if len(self._fps_window) < 2:
            return 0.0
        span = self._fps_window[-1] - self._fps_window[0]
        return (len(self._fps_window) - 1) / span if span > 0 else 0.0

    @property
    def last_result(self) -> Optional[FrameResult]:
        return self._last_result

    def toast(self, message: str) -> None:
        self.message = message
        self._message_time = time.time()

    def visible_tracks(self) -> list[Track]:
        return self.tracker.visible()

    def enroll(self, track_id: int, name: str) -> bool:
        """Register the current embedding of a track under a name."""
        track = self._find_track(track_id)
        if track is None or track.embedding_cache is None:
            self.toast("No embedding yet — hold still a moment")
            return False
        self.gallery.register(name, track.embedding_cache)
        crop = self._pending_crops.get(track_id)
        if crop is not None:
            self.gallery.save_thumbnail(name, crop)
        track.name = name
        track.name_confidence = 1.0
        try:
            self.ledger.append("IDENTITY_ENROLLED", name, {
                "fingerprint": self.gallery.fingerprint_of(name),
                "commitment": __import__("argus.security", fromlist=["embedding_commitment"])
                .embedding_commitment(track.embedding_cache),
            })
        except Exception:
            pass
        self.toast(f"Enrolled {name}")
        return True

    def known_people(self) -> list[str]:
        return self.gallery.names

    # ── security ────────────────────────────────────────────────────────────
    def _ledger_boot(self) -> None:
        """Record session start and any gallery tampering since last run."""
        try:
            self.ledger.append("SESSION_START", "argus", {
                "source": self.cfg.source.value,
                "known_identities": len(self.gallery.names),
                "device": self.ledger.identity.fingerprint,
            })
            for name in self.gallery.names:
                fp = self.gallery.fingerprint_of(name)
                self.ledger.append("IDENTITY_LOADED", name, {"fingerprint": fp})
        except Exception:
            pass

    def fingerprint_for(self, name: Optional[str]) -> str:
        """Stable fingerprint for a known identity; UNKNOWN otherwise."""
        if not name:
            return "UNKNOWN"
        return self.gallery.fingerprint_of(name) or "UNKNOWN"

    def audit_verify(self) -> dict:
        return self.ledger.verify()

    def record_sighting(self, track: Track) -> None:
        """Ledger + threat-heuristic bookkeeping, once every few seconds/track."""
        now = time.time()
        if track.obs.age_expected is None and track.obs.gender is None:
            return  # wait for the first attribute pass — richer, honest events
        interval = 8.0 if track.name else 20.0
        if now - self._last_sighting.get(track.id, 0.0) < interval:
            return
        self._last_sighting[track.id] = now
        fp = (self.fingerprint_for(track.name) if track.name
              else embed_fingerprint(track.embedding_cache)
              if track.embedding_cache is not None else "UNKNOWN")
        try:
            self.ledger.append("FACE_SEEN", track.name or f"SUBJECT-{track.id:02d}", {
                "track": track.id,
                "fingerprint": fp,
                "identified": bool(track.name),
                "age": round(track.obs.age_expected, 1) if track.obs.age_expected else None,
                "gender": track.obs.gender,
                "looking": track.looking,
            })
            for alert in self.threats.observe(fp, bool(track.name), now):
                if not alert["throttled"]:
                    self.ledger.append("THREAT_ALERT", alert["kind"],
                                       {"message": alert["message"]})
                    self.alerts.append({"time": now, **alert})
                    self.toast(f"⚠ SECURITY · {alert['kind'].replace('_', ' ')}")
        except Exception:
            pass

    def shutdown(self) -> None:
        """Release native handles before the interpreter tears down."""
        self.mesher.close()
        self.tracker = Tracker()

    def forget(self, name: str) -> bool:
        ok = self.gallery.remove(name)
        if ok:
            try:
                self.ledger.append("IDENTITY_REMOVED", name, {})
            except Exception:
                pass
            self.toast(f"Forgot {name}")
        return ok

    def save_snapshot(self, directory: Path, redact: bool = False) -> Path | None:
        if self._last_result is None:
            return None
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / time.strftime("argus_%Y%m%d_%H%M%S.jpg")
        frame = self._last_result.annotated
        if redact:
            frame = redact_frame(
                frame, [f.box for f in self._last_result.faces], self.cfg.redact_blur)
        snapshot(frame, self._last_result.faces, path)
        try:
            self.ledger.append("SNAPSHOT_SAVED", path.name,
                               {"redacted": redact, "subjects": len(self._last_result.faces)})
        except Exception:
            pass
        self.toast(f"Snapshot saved → {path.name}")
        return path

    def report(self) -> dict:
        """Structured intel about the latest frame (logs / JSON export)."""
        faces = []
        for face in (self._last_result.faces if self._last_result else []):
            faces.append({
                "track_id": face.track_id,
                "identity": face.name,
                "identity_confidence": round(face.name_conf, 3),
                "age": face.age,
                "gender": face.gender,
                "emotion": face.emotion,
                "emotion_confidence": round(face.emotion_score, 3),
                "yaw_deg": round(face.yaw, 1) if face.yaw is not None else None,
                "pitch_deg": round(face.pitch, 1) if face.pitch is not None else None,
                "roll_deg": round(face.roll, 1) if face.roll is not None else None,
                "distance_cm": round(face.distance_cm, 1) if face.distance_cm is not None else None,
                "looking_at_camera": face.looking,
                "attention": round(face.attention, 3) if face.attention is not None else None,
                "visible_seconds": round(face.visible_s, 2),
                "box": list(face.box),
            })
        return {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "frame": self.frame_count,
            "fps": round(self.fps, 2),
            "subjects": len(faces),
            "faces": faces,
        }

    # ── pipeline ────────────────────────────────────────────────────────────
    def process(self, frame: np.ndarray, *, mirror: bool = True) -> FrameResult:
        started = time.perf_counter()
        if mirror:
            frame = cv2.flip(frame, 1)
        self.frame_count += 1
        now = time.time()

        height, width = frame.shape[:2]
        scaled, scale = self._downscale(frame)
        detections = self._detect(scaled, scale)
        assignment = self.tracker.update(
            [(d.x, d.y, d.w, d.h) for d in detections], now)
        for box_index, det in enumerate(detections):
            self.tracker.bind_frame_data(assignment[box_index], det.face_row)

        active = self.tracker.visible()
        self._mesh_faces(frame, active)

        poses: dict[int, HeadPose] = {}
        for track in active:
            self._update_geometry(track, poses, width, height)
        # At most one heavy attribute pass per frame (round-robin): keeps the
        # loop smooth with many faces while labels converge in a few hundred ms.
        track = self._next_attribute_track(active)
        if track is not None:
            self._run_attributes(track, frame)
        for track in active:
            self._maybe_identify(track, frame)
            self.record_sighting(track)

        faces = [self._decorate(track) for track in active]

        annotated = frame.copy()
        draw_scene(annotated, faces, self.cfg, poses)
        if self.cfg.hud:
            hud(
                annotated,
                fps=self.fps, settings=self.cfg,
                source_label=self._source_label(),
                faces=faces, session_start=self.session_start,
                paused=False, recording=self.cfg.record_path is not None,
                frame_count=self.frame_count,
                message=self.message if now - self._message_time < 2.6 else None,
            )

        self._fps_window.append(time.perf_counter())
        self._last_result = FrameResult(annotated=annotated, faces=faces, poses=poses)
        self._adapt(time.perf_counter() - started, len(faces))
        return self._last_result

    # ── stages ─────────────────────────────────────────────────────────────
    def _downscale(self, frame: np.ndarray) -> tuple[np.ndarray, float]:
        h, w = frame.shape[:2]
        scale = min(1.0, self.cfg.det_max_side / max(h, w))
        if scale >= 0.999:
            return frame, 1.0
        return cv2.resize(frame, (int(w * scale), int(h * scale)),
                          interpolation=cv2.INTER_AREA), scale

    def _detect(self, small: np.ndarray, scale: float) -> list[Detection]:
        detections = self.detector.detect(small)
        if scale < 0.999:
            inverse = 1.0 / scale
            for det in detections:
                det.x = int(det.x * inverse)
                det.y = int(det.y * inverse)
                det.w = int(det.w * inverse)
                det.h = int(det.h * inverse)
                det.landmarks = det.landmarks * inverse
                row = det.face_row.copy()
                row[:14] *= inverse
                det.face_row = row
        return detections

    def _mesh_faces(self, frame: np.ndarray, active: list[Track]) -> None:
        """Per-face mesh pass on a comfortable square crop of each track.

        A face that fills the crop yields its most accurate landmarks,
        and a smaller face is still resolvable after upscaling — which
        recovers most of the faces a whole-frame pass would drop. With
        more than two faces the pass runs on alternating frames per
        track; pose and gaze smoothing hide the difference.
        """
        h, w = frame.shape[:2]
        # One mesh pass per face is ~10 ms; with several faces we stagger them
        # across frames (smoothed pose/gaze hide the cadence) while the
        # largest subject — the one a user is looking at — stays fresh.
        if not active:
            return
        primary = max(active, key=lambda t: t.box[2] * t.box[3])
        stride = 1 if len(active) <= 2 else 2
        for track in active:
            if (track is not primary
                    and (self.frame_count + track.id) % stride
                    and track.landmarks_px is not None):
                continue
            tx, ty, tw, th = track.box
            mx, my, mw, mh = fit_to_square(tx, ty, tw, th, w, h, margin=0.45)
            if mw < 16 or mh < 16:
                track.landmarks_px = None
                continue
            # Normalize crop size: small faces are upscaled for landmark
            # stability, large ones downscaled (the mesh needs far less
            # resolution than full-frame pixels — same precision, ~2x speed).
            longest = max(mw, mh)
            if longest < 224:
                factor = 224 / longest
            elif longest > 320:
                factor = 320 / longest
            else:
                factor = 1.0
            crop = frame[my:my + mh, mx:mx + mw]
            if factor != 1.0:
                crop = cv2.resize(crop, (max(16, int(mw * factor)),
                                         max(16, int(mh * factor))),
                                  interpolation=cv2.INTER_CUBIC if factor > 1
                                  else cv2.INTER_AREA)
            scale_back = 1.0 / factor
            try:
                meshes = self.mesher.detect_crop(crop)
            except Exception as error:
                track.landmarks_px = None
                first = diagnostics.log_failure(
                    "mesh", error,
                    f"face mesh pass failed (crop {crop.shape[1]}x{crop.shape[0]}, "
                    f"frozen={getattr(__import__('sys'), 'frozen', False)})")
                if first:
                    self.toast("Mesh module failed — see argus_diagnostics.log")
                continue
            if not meshes:
                track.landmarks_px = None
                diagnostics.log_event(
                    "mesh", f"no landmarks returned for crop "
                            f"{crop.shape[1]}x{crop.shape[0]}")
                continue
            mesh = max(meshes, key=lambda m: m.bbox[2] * m.bbox[3])
            pts = mesh.landmarks[:, :2].astype(np.float32) * scale_back
            pts[:, 0] += mx
            pts[:, 1] += my
            track.landmarks_px = pts
            track.obs.transformation = mesh.transformation
            track.obs.blendshapes = mesh.blendshapes

    def _update_geometry(self, track: Track, poses: dict[int, HeadPose],
                         width: int, height: int) -> None:
        """Pose, gaze, open-eye ratios and distance from the current mesh."""
        if track.obs.transformation is None or track.landmarks_px is None:
            return
        try:
            pose = fit_head_pose(track.obs.transformation)
            track.update_pose(pose)
            poses[track.id] = track.pose
            gaze = analyze_gaze(
                track.landmarks_px, track.obs.transformation, track.pose,
                track.landmarks_px[LEFT_EYE], track.landmarks_px[RIGHT_EYE],
                self.cfg.hfov_deg, width, height)
            track.record_gaze(gaze)
            track.update_distance(self._face_distance_cm(track, width))
            track.quality = face_quality(track.landmarks_px, track.pose, width)
        except Exception:
            pass

    def _face_distance_cm(self, track: Track, frame_width: int) -> float:
        """Pinhole distance from the eye-to-ear face width.

        The landmarker runs on crops, so translation magnitude is in
        crop units; this estimate is crop-independent and honest for
        webcams (±20%). Calibrate with --hfov if you know your lens.
        """
        pts = track.landmarks_px
        if pts is None or pts.shape[0] < 454:
            return track.distance_cm or 60.0
        face_width_px = float(np.linalg.norm(pts[234] - pts[454]))  # cheek to cheek
        focal_px = (frame_width / 2.0) / math.tan(math.radians(self.cfg.hfov_deg) / 2.0)
        return float(np.clip(focal_px * 14.0 / max(face_width_px, 1.0), 20.0, 400.0))

    def _next_attribute_track(self, active: list[Track]) -> Optional[Track]:
        """Round-robin pick of the single track due for attribute inference."""
        interval = self.cfg.attr_interval * self._interval_boost
        due = [t for t in active
               if self.frame_count - t.last_attr_frame >= interval
               and min(t.box[2], t.box[3]) >= self.cfg.min_attr_size]
        if not due:
            return None
        due.sort(key=lambda t: t.last_attr_frame)
        return due[0]

    def _run_attributes(self, track: Track, frame: np.ndarray) -> None:
        track.last_attr_frame = self.frame_count
        h, w = frame.shape[:2]
        x, y, bw, bh = track.box
        cx, cy, cw, ch = fit_to_square(x, y, bw, bh, w, h, margin=0.18)
        if cw < 24 or ch < 24:
            return
        crop = frame[cy:cy + ch, cx:cx + cw]

        demo = self.demographics.analyze(crop)

        aligned = self._aligned_crop(frame, track)
        if aligned is None:
            aligned = cv2.resize(crop, (112, 112), interpolation=cv2.INTER_AREA)
        emotion_probs = self.emotion.predict(aligned)
        emotion_probs = EmotionRecognizer.refine_with_blendshapes(
            emotion_probs, track.obs.blendshapes or {})

        track.absorb(Observation(
            age_confidence=demo.age_confidence, age_expected=demo.age,
            gender=demo.gender, gender_confidence=demo.gender_confidence,
            emotion_probs=emotion_probs,
            blur_score=focus_score(aligned),
            exposure=exposure_level(crop),
        ))

    def _maybe_identify(self, track: Track, frame: np.ndarray) -> None:
        interval = self.cfg.identity_interval * self._interval_boost
        if self.frame_count - track.last_recognition_frame < interval:
            return
        if min(track.box[2], track.box[3]) < self.cfg.min_id_size:
            return
        aligned = self._aligned_crop(frame, track)
        if aligned is None:
            return
        track.last_recognition_frame = self.frame_count
        try:
            embedding = self.embedder.embed(aligned)
        except Exception:
            return
        track.embedding_cache = embedding
        self._pending_crops[track.id] = cv2.resize(aligned, (192, 192))
        name, score = self.gallery.match(embedding, self.cfg.match_threshold)
        if name:
            if track.name != name:
                self.toast(f"Identity match: {name} ✓")
            track.name = name
            track.name_confidence = score
        elif track.name is not None:
            track.name = None
            track.name_confidence = 0.0

    # ── helpers ─────────────────────────────────────────────────────────────
    def _aligned_crop(self, frame: np.ndarray, track: Track,
                      ) -> Optional[np.ndarray]:
        if track.face_row is None:
            return None
        try:
            return self.embedder.align(frame, Detection(
                x=track.box[0], y=track.box[1], w=track.box[2], h=track.box[3],
                landmarks=track.face_row[4:14].reshape(5, 2),
                score=float(track.face_row[14]), face_row=track.face_row))
        except Exception:
            return None

    def _find_track(self, track_id: int) -> Optional[Track]:
        for track in self.tracker.tracks:
            if track.id == track_id:
                return track
        return None

    def _source_label(self) -> str:
        cfg = self.cfg
        if cfg.source.value == "camera":
            return f"CAM {cfg.camera_index} · {cfg.width}×{cfg.height}"
        if cfg.source.value == "video":
            name = Path(cfg.video_path).name if cfg.video_path else "—"
            return f"VIDEO · {name}"
        if cfg.source.value == "image":
            name = Path(cfg.image_path).name if cfg.image_path else "—"
            return f"IMAGE · {name}"
        return "DEMO · assets/demo.jpg"

    def _adapt(self, elapsed: float, n_faces: int) -> None:
        """Coarsen the attribute cadence when frames get genuinely heavy."""
        if elapsed > 0.120 and n_faces > 0:
            self._slow_frames += 1
            if self._slow_frames > 15 and self._interval_boost < 3:
                self._interval_boost += 1
                self._slow_frames = 0
                if self._interval_boost == 2:
                    self.toast("Adaptive quality engaged · cadence eased")
        elif elapsed < 0.060:
            self._slow_frames = max(0, self._slow_frames - 1)

    def _decorate(self, track: Track) -> FaceDrawData:
        pose = track.pose
        return FaceDrawData(
            track_id=track.id,
            box=track.box,
            color=track.color,
            name=track.name,
            name_conf=track.name_confidence,
            age=track.age_text,
            gender=track.obs.gender,
            emotion=track.emotion,
            emotion_score=track.emotion_confidence,
            yaw=pose.yaw if pose else None,
            pitch=pose.pitch if pose else None,
            roll=pose.roll if pose else None,
            distance_cm=track.distance_cm,
            visible_s=track.visible_seconds,
            attention=track.attention if track.total_frames else None,
            landmarks=track.landmarks_px,
            rotation=(track.obs.transformation[:3, :3]
                      if track.obs.transformation is not None else None),
            gaze_dir=track.gaze.direction if track.gaze is not None else None,
            gaze_target=track.gaze.target_px if track.gaze is not None else None,
            quality=track.quality,
            blinking=track.blinking,
            looking=track.looking,
        )
