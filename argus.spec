# ARGUS — PyInstaller build specification
#
# Produces a single self-contained executable with models, assets and the
# Qt runtime bundled. Build:
#     pip install pyinstaller
#     pyinstaller argus.spec            (Windows / macOS / Linux)
#
# Output: dist/ARGUS(.exe)
#
# Note: bundling MediaPipe into onefile executables can be slow to unpack
# while analyzing nothing at all. ONEDIR mode is enabled by default here
# (dist/ARGUS/ folder) because startup is 3-5x faster and antivirus tools
# treat it far more kindly for a security product. Flip ONEFILE = True if
# you really want a single .exe to publish on GitHub releases.

import sys
from pathlib import Path

ONEFILE = False

ROOT = Path(SPECPATH)

datas = [
    (str(ROOT / "models"), "models"),
    (str(ROOT / "assets"), "assets"),
]
if (ROOT / "docs" / "showcase.html").is_file():
    datas.append((str(ROOT / "docs" / "showcase.html"), "docs"))

hiddenimports = [
    # mediapipe task bindings load native libs lazily
    "mediapipe.tasks.python.vision",
    "mediapipe.tasks.python.core.base_options",
    "mediapipe.tasks.python.vision.face_landmarker",
    "mediapipe.tasks.python.components.containers.category",
    "mediapipe.tasks.python.components.containers.landmark",
    # onnxruntime providers resolved dynamically
    "onnxruntime.capi.onnxruntime_pybind11_state",
    # Qt bits pulled in at runtime by the UI
    "PySide6.QtCore", "PySide6.QtGui", "PySide6.QtWidgets",
    # our optional integrations
    "mss", "cryptography.hazmat.primitives.asymmetric.ed25519",
    "cryptography.hazmat.primitives.serialization",
]

excludes = [
    "tkinter", "matplotlib", "scipy", "pandas", "PIL",
    "PyQt5", "PyQt6", "PySide2", "torch", "tensorflow",
]

a = Analysis(
    [str(ROOT / "main.py")],
    pathex=[str(ROOT)],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)

pyz = PYZ(a.pure)

if ONEFILE:
    exe = EXE(
        pyz,
        a.scripts,
        a.binaries,
        a.datas,
        [],
        name="ARGUS",
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        console=False,           # GUI app — no console window
        icon="assets/icon.ico" if (ROOT / "assets" / "icon.ico").is_file() else None,
    )
else:
    exe = EXE(
        pyz,
        a.scripts,
        [],
        exclude_binaries=True,
        name="ARGUS",
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        console=False,
        icon="assets/icon.ico" if (ROOT / "assets" / "icon.ico").is_file() else None,
    )
    coll = COLLECT(
        exe,
        a.binaries,
        a.datas,
        strip=False,
        upx=False,
        name="ARGUS",
    )
