# ARGUS — PyInstaller build specification
#
# Build:   python scripts/build_exe.py            (onedir, default)
#          python scripts/build_exe.py --onefile  (single exe)
#
# Output:  dist/ARGUS/  (onedir)  or  dist/ARGUS[.exe] (onefile)
#
# ── MediaPipe packaging notes (this is where frozen builds broke) ──────────
# 1. The native core is a *data* library, not an extension module:
#    mediapipe/tasks/c/libmediapipe.{dll,so,dylib} loaded via
#    importlib.resources + ctypes.CDLL. PyInstaller has no hook for it
#    (neither does pyinstaller-hooks-contrib), so it must be collected
#    explicitly with collect_dynamic_libs("mediapipe") into `binaries`.
# 2. matplotlib is a HARD dependency of mediapipe: mediapipe/__init__ imports
#    mediapipe.tasks.python, whose vision/__init__ imports drawing_utils,
#    which does `import matplotlib.pyplot` at module level. Excluding
#    matplotlib therefore breaks EVERY mediapipe import at runtime — the
#    app "runs" only because mesh failures were historically swallowed.
#    matplotlib must be bundled. Keep it lean: no sample data, no tests.
# 3. .fbs schema files under mediapipe/tasks/metadata and modules/*
#    label maps are package data.

import sys
from pathlib import Path

from PyInstaller.utils.hooks import (collect_data_files, collect_dynamic_libs,
                                     collect_submodules)

ONEFILE = False

ROOT = Path(SPECPATH)

# ── application data ───────────────────────────────────────────────────────
datas = [
    (str(ROOT / "models"), "models"),
    (str(ROOT / "assets"), "assets"),
]
if (ROOT / "docs" / "showcase.html").is_file():
    datas.append((str(ROOT / "docs" / "showcase.html"), "docs"))

# ── mediapipe native core + package data (required at runtime) ─────────────
# The core is a dynamic library loaded by ctypes, so it belongs in
# `binaries` (collect_dynamic_libs), NOT `datas` — collect_data_files skips
# shared libraries outright, which is exactly why it went missing before.
# It must land at mediapipe/tasks/c/libmediapipe.* so that
# importlib.resources.files('mediapipe.tasks.c') resolves it in the bundle.
binaries = collect_dynamic_libs("mediapipe")          # → mediapipe/tasks/c/

# .fbs metadata schemas and the modules/ graph data are genuine data files.
datas += collect_data_files(
    "mediapipe",
    includes=["tasks/metadata/*.fbs", "modules/**"],
)

hiddenimports = [
    # MediaPipe task modules actually used. Import the concrete submodules —
    # NOT the `vision` package (its __init__ drags in matplotlib).
    "mediapipe",
    "mediapipe.tasks",
    "mediapipe.tasks.python",
    "mediapipe.tasks.python.core.base_options",
    "mediapipe.tasks.python.core.mediapipe_c_bindings",
    "mediapipe.tasks.python.core.mediapipe_c_utils",
    "mediapipe.tasks.python.core.serial_dispatcher",
    "mediapipe.tasks.python.vision.core.vision_task_running_mode",
    "mediapipe.tasks.python.vision.core.image",
    "mediapipe.tasks.python.vision.core.image_processing_options",
    "mediapipe.tasks.python.vision.face_landmarker",
    "mediapipe.tasks.python.components.containers.category",
    "mediapipe.tasks.python.components.containers.landmark",
    "mediapipe.tasks.python.components.containers.detections",
    # onnxruntime provider resolved dynamically
    "onnxruntime.capi.onnxruntime_pybind11_state",
    # Qt bits resolved at runtime
    "PySide6.QtCore", "PySide6.QtGui", "PySide6.QtWidgets",
    # optional integrations
    "mss", "cryptography.hazmat.primitives.asymmetric.ed25519",
    "cryptography.hazmat.primitives.serialization",
]

# Pull in every mediapipe.tasks.python submodule that does NOT require
# matplotlib. collect_submodules imports them to discover them, so a
# blanket collect would crash on drawing_styles; the explicit list above
# covers the landmarker's graph. Keep a defensive sweep of the ones that
# are matplotlib-free via a filtered collection.
hiddenimports += [
    m for m in collect_submodules("mediapipe.tasks.python")
    if "drawing" not in m and "test" not in m
]

excludes = [
    # NOTE: matplotlib is NOT excludable — mediapipe imports it unconditionally.
    "tkinter", "scipy", "pandas",
    "PyQt5", "PyQt6", "PySide2", "torch", "tensorflow",
    # Qt backend for matplotlib: ARGUS renders with OpenCV/Qt directly, and
    # pulling PySide6 into matplotlib's backend machinery only adds weight.
    "matplotlib.backends.backend_qt5agg",
    "matplotlib.backends.backend_qtagg",
    "matplotlib.tests", "matplotlib.testing",
]

# matplotlib ships ~5 MB of sample data and a bundled font cache we can
# drop; its Python package, fonts and mpl-data essentials must stay.
excluded_mp_datas = ("sample_data/", "tests/", "testing/")
datas = [d for d in datas if not any(x in d[0] for x in excluded_mp_datas)]

a = Analysis(
    [str(ROOT / "main.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)

pyz = PYZ(a.pure)

_icon = str(ROOT / "assets" / "icon.ico") if (ROOT / "assets" / "icon.ico").is_file() else None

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
        console=False,
        icon=_icon,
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
        icon=_icon,
    )
    coll = COLLECT(
        exe,
        a.binaries,
        a.datas,
        strip=False,
        upx=False,
        name="ARGUS",
    )
