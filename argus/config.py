"""Application settings and path layout."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path
from typing import Optional

import sys


def _bundle_root() -> Path:
    """Directory holding bundled read-only assets (models, assets).

    Source checkout  -> repository root.
    PyInstaller      -> the temporary unpack dir (onefile) or the app
                        folder's _internal (onedir), both on sys._MEIPASS.
    """
    frozen = getattr(sys, "_MEIPASS", None)
    return Path(frozen) if frozen else Path(__file__).resolve().parent.parent


def _writable_root() -> Path:
    """Directory for user data: gallery, captures, security ledger.

    Frozen apps live in read-only Program Files territory, so all
    mutable state goes next to the executable (or beside it when built
    as onefile). A source checkout keeps everything inside the repo.
    """
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        return exe_dir / "argus_data"
    return Path(__file__).resolve().parent.parent / "data"


PROJECT_ROOT = _bundle_root()
MODELS_DIR = PROJECT_ROOT / "models"
ASSETS_DIR = PROJECT_ROOT / "assets"
DATA_DIR = _writable_root()
PEOPLE_DIR = DATA_DIR / "people"
CAPTURES_DIR = DATA_DIR / "captures"
GALLERY_FILE = DATA_DIR / "gallery.json"
DEMO_IMAGE = ASSETS_DIR / "demo.jpg"


class SourceKind(str, Enum):
    """Where frames come from."""

    CAMERA = "camera"
    VIDEO = "video"
    IMAGE = "image"
    DEMO = "demo"
    SCREEN = "screen"


class MeshMode(str, Enum):
    """How much of the 478-point facial mesh to draw."""

    OFF = "off"
    POINTS = "points"
    FULL = "full"

    def cycle(self) -> "MeshMode":
        order = [MeshMode.OFF, MeshMode.POINTS, MeshMode.FULL]
        return order[(order.index(self) + 1) % len(order)]


@dataclass
class Settings:
    """All user-facing knobs, populated from the CLI and mutated by the UI."""

    source: SourceKind = SourceKind.CAMERA
    camera_index: int = 0
    video_path: Optional[Path] = None
    image_path: Optional[Path] = None
    demo_image: Path = DEMO_IMAGE
    screen_monitor: int = 1
    screen_region: Optional[tuple[int, int, int, int]] = None
    screen_window: Optional[str] = None

    # Capture
    width: int = 1280
    height: int = 720
    fps: int = 30
    mirror: bool = True

    # Display
    hud: bool = True
    mesh_mode: MeshMode = MeshMode.POINTS
    fullscreen: bool = False

    # Pipeline
    max_faces: int = 8
    det_threshold: float = 0.6
    det_max_side: int = 512          # frames are downscaled to this before detection
    attr_interval: int = 4           # frames between age/gender/emotion passes per face
    identity_interval: int = 24      # frames between recognition passes per face
    min_attr_size: int = 44          # px; smaller faces skip attribute inference
    min_id_size: int = 56            # px; smaller faces skip recognition
    match_threshold: float = 0.363   # SFace cosine threshold (official LFW operating point)
    hfov_deg: float = 60.0           # assumed horizontal FOV for distance estimation

    # Security / privacy
    sensitive_mode: bool = True      # redact labels when a screen source is live
    redact_blur: int = 25            # gaussian kernel for redaction blur

    # Output
    record_path: Optional[Path] = None
    output_path: Optional[Path] = None
    duration: Optional[float] = None
    verbose: bool = False

    def fast_preset(self) -> "Settings":
        """Lower latency for weak machines, at some accuracy cost."""
        return replace(
            self,
            det_max_side=640,
            attr_interval=15,
            identity_interval=60,
            max_faces=min(self.max_faces, 4),
        )

    @property
    def fps_is_estimate(self) -> bool:
        return self.fps <= 0
