#!/usr/bin/env python3
"""Build the ARGUS executable for this platform.

    python scripts/build_exe.py            # onedir build (fast startup)
    python scripts/build_exe.py --onefile  # single-file .exe

Requires: pip install pyinstaller
The resulting artefact lands in dist/ARGUS/ (or dist/ARGUS.exe).
"""

from __future__ import annotations

import argparse
import importlib.util
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPEC = ROOT / "argus.spec"


def patch_onefile(onefile: bool) -> None:
    spec = SPEC.read_text(encoding="utf-8")
    spec = re.sub(r"^ONEFILE = (True|False)$",
                  f"ONEFILE = {bool(onefile)}", spec, flags=re.MULTILINE)
    SPEC.write_text(spec, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the ARGUS executable")
    parser.add_argument("--onefile", action="store_true",
                        help="produce a single self-contained executable")
    args = parser.parse_args()

    if importlib.util.find_spec("PyInstaller") is None:
        print("PyInstaller is required:  pip install pyinstaller")
        return 1

    patch_onefile(args.onefile)

    for stale in ("build", "dist"):
        shutil.rmtree(ROOT / stale, ignore_errors=True)

    cmd = [sys.executable, "-m", "PyInstaller", str(SPEC), "--noconfirm", "--clean"]
    print("$", " ".join(cmd))
    result = subprocess.run(cmd, cwd=ROOT)
    if result.returncode != 0:
        return result.returncode

    exe_name = "ARGUS.exe" if sys.platform.startswith("win") else "ARGUS"
    artefact = ROOT / "dist" / exe_name
    print(f"\n✓ Build complete → {artefact if artefact.exists() else ROOT / 'dist' / 'ARGUS'}")
    print("  Ship the whole dist/ARGUS folder (or the single exe in onefile mode).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
