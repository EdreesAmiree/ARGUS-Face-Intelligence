"""Qt front-end: video wall, live overlay canvas, controls and dialogs."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap, QBrush
from PySide6.QtWidgets import (QApplication, QDialog, QFileDialog, QHBoxLayout,
                               QInputDialog, QLabel, QListWidget,
                               QListWidgetItem, QMainWindow, QMessageBox,
                               QPushButton, QSizePolicy, QVBoxLayout, QWidget)

from . import __app_name__, __tagline__, __version__
from .config import CAPTURES_DIR, PEOPLE_DIR, Settings, SourceKind
from .drawing import welcome
from .engine import ArgusEngine, FrameResult
from .recorder import Recorder
from .screen import ScreenSource, list_monitors
from .sources import (CameraSource, DemoSource, FrameSource, ImageSource,
                      VideoFileSource, VisualPatternSource, classify_input,
                      probe_cameras)

# ── Style ──────────────────────────────────────────────────────────────────
STYLE = """
QMainWindow, QWidget#root { background: #0b0d12; }
QLabel#brand { color: #e9edf5; letter-spacing: 2px; }
QLabel#status { color: #7d8798; }
QPushButton {
    background: #171b26; color: #d9dee9; border: 1px solid #262d3d;
    border-radius: 8px; padding: 7px 14px; font-size: 12px;
}
QPushButton:hover { background: #1e2432; border-color: #37415a; }
QPushButton:pressed { background: #12151d; }
QPushButton[active="true"] { background: #12303f; border-color: #2f83a8; color: #7fd4f2; }
QPushButton#accent { background: #16303c; border-color: #2f7f97; color: #86d8ec; }
QPushButton#accent:hover { background: #1a3a49; }
QListWidget { background: #10131b; color: #d9dee9; border: 1px solid #242b3a;
              border-radius: 8px; font-size: 12px; }
QListWidget::item { padding: 6px; }
QListWidget::item:selected { background: #15303f; color: #ffffff; }
QInputDialog, QMessageBox, QDialog { background: #10131b; color: #d9dee9; }
QMessageBox QLabel { color: #d9dee9; font-size: 12px; }
QInputDialog QLabel { color: #d9dee9; }
QLineEdit { background: #171b26; color: #e9edf5; border: 1px solid #2a3145;
            border-radius: 6px; padding: 6px; selection-background-color: #2f7f97; }
"""


class FrameGrabber(QThread):
    """Pulls frames from a source at a fixed cadence into a latest-slot."""

    failed = Signal(str)

    def __init__(self, source: FrameSource, target_fps: float = 30.0,
                 loop_video: bool = True, parent=None):
        super().__init__(parent)
        self._source = source
        self._target_fps = max(1.0, target_fps)
        self._loop_video = loop_video
        self._running = True
        self._latest: Optional[np.ndarray] = None
        self._lock = None
        import threading
        self._lock = threading.Lock()

    def latest(self) -> Optional[np.ndarray]:
        with self._lock:
            return self._latest

    def run(self) -> None:
        interval = 1.0 / self._target_fps
        while self._running:
            started = time.perf_counter()
            ok, frame = self._source.read()
            if not ok:
                if (self._loop_video and isinstance(self._source, VideoFileSource)
                        and self._source.exhausted):
                    self._source.release()
                    self._source = VideoFileSource(self._source.path)
                    continue
                self.msleep(int(interval * 500))
                continue
            with self._lock:
                self._latest = frame
            elapsed = time.perf_counter() - started
            remaining = interval - elapsed
            if remaining > 0:
                self.msleep(int(remaining * 1000))

    def stop(self) -> None:
        self._running = False
        self.wait(1200)
        self._source.release()


class ViewCanvas(QWidget):
    """Renders the annotated frame letterboxed, plus selection/targeting UI."""

    clicked_face = Signal(object)   # None or FaceDrawData

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(640, 360)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.setMouseTracking(True)
        self._pixmap: Optional[QPixmap] = None
        self._faces = []
        self._selected: Optional[int] = None
        self._map = (1.0, 0.0, 0.0)   # scale, ox, oy
        self._frame_w = self._frame_h = 0

    def set_frame(self, frame: np.ndarray, faces, selected: Optional[int]) -> None:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        image = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()
        self._pixmap = QPixmap.fromImage(image)
        self._faces = faces
        self._selected = selected
        self._frame_w, self._frame_h = w, h
        self.update()

    def _geometry_map(self):
        if self._pixmap is None:
            return 1.0, 0.0, 0.0
        vw, vh = self.width(), self.height()
        fw, fh = self._frame_w, self._frame_h
        scale = min(vw / fw, vh / fh)
        return scale, (vw - fw * scale) / 2, (vh - fh * scale) / 2

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#07080c"))
        if self._pixmap is None:
            painter.end()
            return
        scale, ox, oy = self._geometry_map()
        self._map = (scale, ox, oy)
        target = self.rect().adjusted(int(ox), int(oy), -int(ox), -int(oy))
        painter.setRenderHint(QPainter.SmoothPixmapTransform, True)
        painter.drawPixmap(target, self._pixmap)

        if self._selected is None:
            painter.end()
            return
        for face in self._faces:
            if face.track_id != self._selected:
                continue
            x, y, w, h = face.box
            rx, ry = x * scale + ox, y * scale + oy
            rw, rh = w * scale, h * scale
            pen = QPen(QColor(130, 220, 255), 2)
            painter.setPen(pen)
            painter.setBrush(Qt.NoBrush)
            painter.drawRect(rx - 4, ry - 4, rw + 8, rh + 8)
            painter.setBrush(QBrush(QColor(130, 220, 255)))
            for cx, cy in ((rx - 4, ry - 4), (rx + rw + 4, ry - 4),
                           (rx - 4, ry + rh + 4), (rx + rw + 4, ry + rh + 4)):
                painter.drawEllipse(int(cx) - 3, int(cy) - 3, 6, 6)
            # reticle label
            painter.setFont(QFont("Helvetica", 9, QFont.Bold))
            painter.setPen(QPen(QColor(130, 220, 255)))
            painter.drawText(int(rx + rw + 10), int(ry + 12),
                             f"TARGET {face.track_id:02d}")
        painter.end()

    def mousePressEvent(self, event) -> None:
        if not self._faces:
            self.clicked_face.emit(None)
            return
        scale, ox, oy = self._geometry_map()
        fx = (event.position().x() - ox) / scale
        fy = (event.position().y() - oy) / scale
        best, best_d = None, 1e18
        for face in self._faces:
            x, y, w, h = face.box
            cx, cy = x + w / 2, y + h / 2
            d = (cx - fx) ** 2 + (cy - fy) ** 2
            if d < best_d:
                best, best_d = face.track_id, d
        self.clicked_face.emit(best)


class GalleryDialog(QDialog):
    """Manage enrolled identities."""

    def __init__(self, window: "HUDWindow"):
        super().__init__(window)
        self._window = window
        self.setWindowTitle("Known faces")
        self.resize(420, 460)
        layout = QVBoxLayout(self)
        title = QLabel("KNOWN FACES")
        title.setObjectName("brand")
        layout.addWidget(title)
        self.list = QListWidget()
        layout.addWidget(self.list, 1)
        row = QHBoxLayout()
        forget_btn = QPushButton("Forget selected")
        forget_btn.clicked.connect(self._forget)
        rename_btn = QPushButton("Rename…")
        rename_btn.clicked.connect(self._rename)
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.accept)
        row.addWidget(forget_btn)
        row.addWidget(rename_btn)
        row.addStretch(1)
        row.addWidget(close_btn)
        layout.addLayout(row)
        self._refresh()

    def _refresh(self) -> None:
        self.list.clear()
        gallery = self._window.engine.gallery
        for name in gallery.names:
            person = gallery.person(name)
            count = len(person.embeddings) if person else 0
            item = QListWidgetItem(f"{name}   ·   {count} embedding{'s' if count != 1 else ''}")
            thumb = PEOPLE_DIR / f"{name.replace(' ', '_')}.jpg"
            if thumb.is_file():
                pix = QPixmap(str(thumb))
                if not pix.isNull():
                    item.setIcon(pix.scaled(48, 48, Qt.KeepAspectRatio,
                                            Qt.SmoothTransformation))
            self.list.addItem(item)

    def _forget(self) -> None:
        item = self.list.currentItem()
        if item is None:
            return
        name = item.text().split("   ·   ")[0]
        self._window.engine.forget(name)
        thumb = PEOPLE_DIR / f"{name.replace(' ', '_')}.jpg"
        if thumb.is_file():
            thumb.unlink(missing_ok=True)
        self._refresh()

    def _rename(self) -> None:
        item = self.list.currentItem()
        if item is None:
            return
        old = item.text().split("   ·   ")[0]
        new, ok = QInputDialog.getText(self, "Rename", f"New name for {old}:")
        if ok and new.strip():
            self._window.engine.gallery.rename(old, new.strip())
            old_thumb = PEOPLE_DIR / f"{old.replace(' ', '_')}.jpg"
            if old_thumb.is_file():
                old_thumb.rename(PEOPLE_DIR / f"{new.strip().replace(' ', '_')}.jpg")
            self._refresh()


class HUDWindow(QMainWindow):
    """Main application window: canvas + command bar + hotkeys."""

    TICK_MS = 12   # UI poll cadence; processing is throttled independently

    def __init__(self, cfg: Settings, source: Optional[FrameSource]):
        super().__init__()
        self.cfg = cfg
        self.engine = ArgusEngine(cfg)
        self.recorder = Recorder()
        self.source: Optional[FrameSource] = source
        self._grabber: Optional[FrameGrabber] = None
        self._result: Optional[FrameResult] = None
        self._selected: Optional[int] = None
        self._paused = False
        self._mesh = cfg.mesh_mode
        self._last_process = 0.0
        # render cadence: as fast as the pipeline allows; never faster than
        # the display needs (target fps + jitter headroom)
        self._process_interval = 1.0 / max(12.0, min(60.0, cfg.fps or 30))
        self._last_camera_errors: list[int] = []

        self.setWindowTitle(f"{__app_name__} · {__tagline__} v{__version__}")
        self.resize(1440, 860)
        self._build_ui()
        self._start_source(source)

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(self.TICK_MS)

    # ── UI construction ────────────────────────────────────────────────────
    def _build_ui(self) -> None:
        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        self.setStyleSheet(STYLE)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # Header strip
        header = QWidget()
        header.setFixedHeight(44)
        header.setStyleSheet("background:#0e1119; border-bottom:1px solid #1c2230;")
        hl = QHBoxLayout(header)
        hl.setContentsMargins(16, 0, 16, 0)
        brand = QLabel("◉  ARGUS")
        brand.setObjectName("brand")
        brand.setFont(QFont("Helvetica", 13, QFont.Bold))
        sub = QLabel(__tagline__.upper())
        sub.setObjectName("status")
        sub.setFont(QFont("Helvetica", 9))
        self.status_label = QLabel("INITIALIZING")
        self.status_label.setObjectName("status")
        self.status_label.setFont(QFont("Helvetica", 9))
        self.audit_pill = QLabel("✓ AUDIT CHAIN INTACT")
        self.audit_pill.setFont(QFont("Helvetica", 8))
        self.audit_pill.setStyleSheet(
            "color:#8ee98e;border:1px solid #1e4030;border-radius:9px;padding:3px 10px;"
            "background:#0c1812;")
        hl.addWidget(brand)
        hl.addSpacing(8)
        hl.addWidget(sub)
        hl.addStretch(1)
        hl.addWidget(self.audit_pill)
        hl.addSpacing(10)
        hl.addWidget(self.status_label)
        outer.addWidget(header)

        # Canvas stack (frame + transparent overlay is drawn in-canvas)
        self.canvas = ViewCanvas()
        self.canvas.clicked_face.connect(self._select_face)
        outer.addWidget(self.canvas, 1)

        # Command bar
        bar = QWidget()
        bar.setFixedHeight(56)
        bar.setStyleSheet("background:#0e1119; border-top:1px solid #1c2230;")
        bl = QHBoxLayout(bar)
        bl.setContentsMargins(14, 8, 14, 8)
        bl.setSpacing(8)

        def button(label: str, slot, accent: bool = False, tip: str = "") -> QPushButton:
            btn = QPushButton(label)
            btn.clicked.connect(slot)
            if accent:
                btn.setObjectName("accent")
            if tip:
                btn.setToolTip(tip)
            bl.addWidget(btn)
            return btn

        bl.addWidget(QLabel(""))  # spacer start
        self.enroll_btn = button("Enroll target", self._enroll_dialog, True,
                                 "Click a face, then enroll it by name (E)")
        self.forget_btn = button("Forget…", self._forget_dialog, False,
                                 "Remove a known identity (G opens list)")
        bl.addSpacing(10)
        self.snap_btn = button("Snapshot", self._snapshot, False, "Save annotated frame (S)")
        self.rec_btn = button("Record", self._toggle_record, False,
                              "Record annotated session (R in menu — Shift+R)")
        bl.addSpacing(10)
        self.pause_btn = button("Pause", self._toggle_pause, False, "Freeze analysis (P)")
        self.mesh_btn = button("Mesh", self._cycle_mesh, False,
                               "Cycle mesh overlay: off / points / full (M)")
        self.gallery_btn = button("Known faces", self._gallery, False,
                                  "Manage enrolled identities (G)")
        self.screen_btn = button("Screen capture", self._toggle_screen, False,
                                 "Analyse faces on this display — calls, streams (C)")
        self.audit_btn = button("Audit log", self._audit_dialog, False,
                                "Tamper-evident security ledger (A)")
        bl.addStretch(1)
        button("Help", self._help, False, "Hotkeys & about (H)")
        self.fs_btn = button("Fullscreen", self._fullscreen, False,
                             "Toggle fullscreen (F)")
        outer.addWidget(bar)

    # ── source management ─────────────────────────────────────────────────
    def _start_source(self, source: Optional[FrameSource]) -> None:
        if self._grabber is not None:
            self._grabber.stop()
            self._grabber = None
        if source is None:
            self.source = None
            self._last_camera_errors = probe_cameras()
            return
        self.source = source
        fps = 30.0
        if isinstance(source, VideoFileSource):
            fps = 30.0
        elif isinstance(source, CameraSource):
            fps = float(self.cfg.fps or 30)
        self._grabber = FrameGrabber(source, fps)
        self._grabber.start()

    def _replace_source(self, source: Optional[FrameSource], note: str = "") -> None:
        self._start_source(source)
        if note:
            self.engine.toast(note)

    def _retry_camera(self) -> None:
        cameras = probe_cameras()
        if not cameras:
            self._last_camera_errors = cameras
            self.engine.toast("No camera found — press V for test pattern, D for demo")
            self._start_source(None)
            return
        self.cfg.camera_index = cameras[0]
        self.cfg.source = SourceKind.CAMERA
        self._replace_source(CameraSource(self.cfg.camera_index, self.cfg.width,
                                          self.cfg.height, self.cfg.fps),
                             f"Camera {cameras[0]} live")

    def _open_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open video or image", str(Path.home()),
            "Media (*.mp4 *.mkv *.avi *.mov *.webm *.jpg *.jpeg *.png *.bmp *.webp);;All files (*)")
        if path:
            self._load_path(Path(path))

    def _load_path(self, path: Path) -> None:
        kind = classify_input(path)
        if kind is SourceKind.VIDEO:
            video = VideoFileSource(path)
            if video.opened:
                self.cfg.source, self.cfg.video_path = SourceKind.VIDEO, path
                self._replace_source(video, f"Playing {path.name}")
                return
            self.engine.toast(f"Could not open {path.name}")
        elif kind is SourceKind.IMAGE:
            self.cfg.source, self.cfg.image_path = SourceKind.IMAGE, path
            self._replace_source(ImageSource(path), f"Still image {path.name}")
        else:
            self.engine.toast("Unsupported file type")

    # ── main tick ──────────────────────────────────────────────────────────
    def _tick(self) -> None:
        if self._paused:
            return
        if self.source is None or self._grabber is None:
            placeholder = np.zeros((720, 1280, 3), np.uint8)
            welcome(placeholder, self._last_camera_errors)
            self.canvas.set_frame(placeholder, [], None)
            self.status_label.setText("NO SOURCE · press R to scan cameras")
            return

        frame = self._grabber.latest()
        if frame is None:
            return
        now = time.perf_counter()
        if now - self._last_process < self._process_interval:
            return
        self._last_process = now

        mirror = isinstance(self.source, CameraSource) and self.cfg.mirror
        self._result = self.engine.process(frame, mirror=mirror)
        if self.recorder.active:
            size = (self._result.annotated.shape[1], self._result.annotated.shape[0])
            self.recorder.write(self._result.annotated, size)

        if self._selected is not None and all(
                f.track_id != self._selected for f in self._result.faces):
            self._selected = None

        self.canvas.set_frame(self._result.annotated, self._result.faces,
                              self._selected)
        self._update_status()

    def _update_status(self) -> None:
        result = self._result
        if result is None:
            return
        n = len(result.faces)
        fps = self.engine.fps
        label = self.source.label if self.source else "NO SOURCE"
        rec = " · ● REC" if self.recorder.active else ""
        self.status_label.setText(f"{label} · {n} SUBJECT{'S' if n != 1 else ''} · "
                                  f"{fps:4.1f} FPS{rec}")

    # ── command actions ────────────────────────────────────────────────────
    def _select_face(self, track_id) -> None:
        self._selected = track_id

    def _selected_face(self):
        for face in (self._result.faces if self._result else []):
            if face.track_id == self._selected:
                return face
        return None

    def _enroll_dialog(self) -> None:
        face = self._selected_face()
        if face is None:
            self.engine.toast("Click a face on screen first, then press Enroll")
            return
        name, ok = QInputDialog.getText(
            self, "Enroll identity",
            f"Name for target {face.track_id:02d}:\n(the gallery adds one embedding per enrollment)")
        if ok and name.strip():
            self.engine.enroll(face.track_id, name.strip())

    def _forget_dialog(self) -> None:
        self._gallery()

    def _snapshot(self) -> None:
        path = self.engine.save_snapshot(CAPTURES_DIR)
        if path:
            self.status_label.setText(f"SNAPSHOT SAVED → {path.name}")

    def _toggle_record(self) -> None:
        if self.recorder.active:
            path = self.recorder.stop()
            self._set_button_active(self.rec_btn, False, "Record")
            if path:
                self.engine.toast(f"Recording saved → {path.name}")
            return
        if self._result is None:
            self.engine.toast("Nothing to record yet")
            return
        h, w = self._result.annotated.shape[:2]
        stamp = time.strftime("%Y%m%d_%H%M%S")
        ok = self.recorder.start(CAPTURES_DIR / f"session_{stamp}.mp4", (w, h),
                                 self.engine.fps or 25)
        if ok:
            self._set_button_active(self.rec_btn, True, "Stop · REC")
            self.engine.toast(f"Recording → {self.recorder.path.name}")
        else:
            self.engine.toast("Recording unavailable (codec)")

    def _toggle_pause(self) -> None:
        self._paused = not self._paused
        self._set_button_active(self.pause_btn, self._paused,
                                "Resume" if self._paused else "Pause")
        self.engine.toast("Analysis paused" if self._paused else "Analysis resumed")

    def _cycle_mesh(self) -> None:
        self._mesh = self._mesh.cycle()
        self.cfg.mesh_mode = self._mesh
        self._set_button_active(self.mesh_btn, self._mesh.value != "off",
                                f"Mesh: {self._mesh.value}")
        self.engine.toast(f"Mesh overlay: {self._mesh.value}")

    def _fullscreen(self) -> None:
        if self.isFullScreen():
            self.showNormal()
            self.fs_btn.setText("Fullscreen")
        else:
            self.showFullScreen()
            self.fs_btn.setText("Exit fullscreen")

    def _toggle_screen(self) -> None:
        """Switch between the camera and live screen capture."""
        if isinstance(self.source, ScreenSource):
            self.cfg.source = SourceKind.CAMERA
            self._retry_camera()
            self._set_button_active(self.screen_btn, False, "Screen capture")
            self.engine.toast("Back to camera")
            return
        monitors = list_monitors()
        if not monitors:
            self.engine.toast("Screen capture unavailable — pip install mss")
            return
        self.cfg.source = SourceKind.SCREEN
        try:
            source = ScreenSource(self.cfg.screen_monitor, self.cfg.screen_region,
                                  self.cfg.screen_window, self.cfg.width)
        except RuntimeError as exc:
            self.engine.toast(str(exc))
            return
        self._replace_source(source, f"Screen capture · display {self.cfg.screen_monitor}")
        self._set_button_active(self.screen_btn, True, "Camera mode")
        self.engine.ledger.append("SCREEN_CAPTURE", "display",
                                  {"monitor": self.cfg.screen_monitor})
        if isinstance(source, ScreenSource):
            self.engine.toast("Screen analysis live — sensitive mode: identities "
                              "withheld from exports unless unlocked")

    def _audit_dialog(self) -> None:
        report = self.engine.audit_verify()
        state = "✓ CHAIN INTACT" if report["valid"] else "✗ CHAIN BROKEN"
        lines = [
            f"<b>Device identity</b>: {self.engine.ledger.identity.fingerprint} "
            f"({self.engine.ledger.identity.algorithm})",
            f"<b>Audit records</b>: {report['entries']}",
            f"<b>Chain integrity</b>: {state}",
            f"<b>Detail</b>: {report['message']}",
        ]
        if self.engine.alerts:
            lines.append("<br><b>Recent security alerts</b>:")
            for alert in self.engine.alerts[-6:]:
                lines.append(f"• {alert['kind']} — {alert['message']}")
        lines.append("<br>Run <code>python main.py security show</code> for the full ledger.")
        QMessageBox.information(self, "Security audit", "<br>".join(lines))
        self.audit_pill.setText(state if report["valid"] else state)
        self.audit_pill.setStyleSheet(
            "color:#8ee98e;border:1px solid #1e4030;border-radius:9px;padding:3px 10px;background:#0c1812;"
            if report["valid"] else
            "color:#ff7fa8;border:1px solid #4a1e2c;border-radius:9px;padding:3px 10px;background:#1a0c12;")

    def _gallery(self) -> None:
        GalleryDialog(self).exec()

    def _help(self) -> None:
        QMessageBox.information(
            self, "ARGUS — hotkeys & about",
            "<b>HOTKEYS</b><br>"
            "P &nbsp;pause/resume analysis<br>"
            "M &nbsp;cycle mesh: off / points / full<br>"
            "S &nbsp;save annotated snapshot → data/captures<br>"
            "E &nbsp;enroll selected face as a known identity<br>"
            "G &nbsp;known faces manager<br>"
            "F &nbsp;fullscreen<br>"
            "R &nbsp;rescan cameras<br>"
            "V &nbsp;synthetic camera test pattern<br>"
            "D &nbsp;demo portrait (synthetic, if no camera)<br>"
            "O &nbsp;open video / image file<br>"
            "C &nbsp;toggle screen capture (calls/streams)<br>"
            "A &nbsp;security audit ledger<br>"
            "Ctrl+R &nbsp;toggle recording<br>"
            "ESC &nbsp;exit fullscreen / quit<br><br>"
            f"<b>{__app_name__} v{__version__}</b> — {__tagline__}.<br>"
            "Everything runs locally: no network calls, no cloud, no frame leaves this machine. "
            "Age/gender are statistical estimates from the MORPH-trained InsightFace model; treat them as "
            "hints, not facts.")

    # ── key handling ───────────────────────────────────────────────────────
    def keyPressEvent(self, event) -> None:
        key = event.key()
        mods = event.modifiers()
        if key == Qt.Key_Escape:
            if self.isFullScreen():
                self.showNormal()
                self.fs_btn.setText("Fullscreen")
            else:
                self.close()
        elif key == Qt.Key_P:
            self._toggle_pause()
        elif key == Qt.Key_M:
            self._cycle_mesh()
        elif key == Qt.Key_S:
            self._snapshot()
        elif key == Qt.Key_E:
            self._enroll_dialog()
        elif key == Qt.Key_G:
            self._gallery()
        elif key == Qt.Key_F:
            self._fullscreen()
        elif key == Qt.Key_R and mods & Qt.ControlModifier:
            self._toggle_record()
        elif key == Qt.Key_R:
            self._retry_camera()
        elif key == Qt.Key_V:
            self.cfg.source = SourceKind.CAMERA
            self._replace_source(VisualPatternSource(self.cfg.width, self.cfg.height),
                                 "Synthetic camera feed — visual test pattern")
        elif key == Qt.Key_D:
            self.cfg.source = SourceKind.DEMO
            self._replace_source(DemoSource(), "Demo portrait — synthetic scene")
        elif key == Qt.Key_O:
            self._open_file()
        elif key == Qt.Key_C:
            self._toggle_screen()
        elif key == Qt.Key_A:
            self._audit_dialog()
        elif key == Qt.Key_T:
            self._teach_pipeline()
        else:
            super().keyPressEvent(event)

    def _teach_pipeline(self) -> None:
        """Run the full pipeline on the demo portrait and report what it sees."""
        self.cfg.source = SourceKind.DEMO
        self._replace_source(DemoSource(), "Analysing demo portrait…")
        for _ in range(48):
            frame = self._grabber.latest() if self._grabber else None
            if frame is None:
                time.sleep(0.02)
                continue
            self.engine.process(frame, mirror=False)
        import json
        report = self.engine.report()
        print(json.dumps(report, indent=2))
        self.engine.toast("Pipeline test complete — intel report printed to console")

    # ── window plumbing ────────────────────────────────────────────────────
    def _set_button_active(self, button: QPushButton, active: bool, label: str) -> None:
        button.setText(label)
        button.setProperty("active", "true" if active else "false")
        button.style().unpolish(button)
        button.style().polish(button)

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        for url in event.mimeData().urls():
            path = Path(url.toLocalFile())
            if path.is_file():
                self._load_path(path)
                break

    def closeEvent(self, event) -> None:
        if self.recorder.active:
            self.recorder.stop()
        if self._grabber is not None:
            self._grabber.stop()
        event.accept()


def launch(cfg: Settings, source: Optional[FrameSource]) -> int:
    """Create the Qt application and run the main loop.

    ARGUS_GUI_SHOT=<path>[:seconds] saves a frame of the live window after
    warming up, then quits — a self-verification hook for packaged builds
    where the mesh can otherwise only be confirmed by eye.
    """
    import os

    app = QApplication.instance() or QApplication([])
    window = HUDWindow(cfg, source)
    window.show()

    shot = os.environ.get("ARGUS_GUI_SHOT")
    if shot:
        from PySide6.QtCore import QTimer

        path, _, raw = shot.partition(":")
        delay_ms = int(float(raw or 8.0) * 1000)

        def _capture() -> None:
            window.grab().save(path)
            faces = window._result.faces if window._result else []
            with_mesh = sum(1 for f in faces if f.landmarks is not None
                            and getattr(f.landmarks, "shape", (0,))[0] >= 478)
            from . import diagnostics
            diagnostics.log_event(
                "gui", f"capture saved → {path} | faces={len(faces)} "
                       f"with_mesh={with_mesh} | mesh_mode={cfg.mesh_mode.value}")
            app.quit()

        QTimer.singleShot(delay_ms, _capture)

    return app.exec()
