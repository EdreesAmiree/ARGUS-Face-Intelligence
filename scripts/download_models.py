#!/usr/bin/env python3
"""Download ARGUS models with SHA-256 verification (stdlib only).

Cross-platform: works anywhere Python runs. Existing valid files are
skipped, so this doubles as a repair tool.
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"

MODELS = [
    (
        "face_detection_yunet_2023mar.onnx",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    ),
    (
        "face_landmarker.task",
        "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
    ),
    (
        "face_recognition_sface_2021dec.onnx",
        "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
    ),
    (
        "genderage.onnx",
        "4fde69b1c810857b88c64a335084f1c3fe8f01246c9a191b48c7bb756d6652fb",
        "https://huggingface.co/fofr/comfyui/resolve/main/insightface/models/antelopev2/genderage.onnx",
    ),
    (
        "facial_expression_recognition_mobilefacenet_2022july.onnx",
        "4f61307602fc089ce20488a31d4e4614e3c9753a7d6c41578c854858b183e1a9",
        "https://github.com/opencv/opencv_zoo/raw/main/models/facial_expression_recognition/facial_expression_recognition_mobilefacenet_2022july.onnx",
    ),
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, target: Path) -> None:
    tmp = target.with_suffix(target.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "argus-model-fetch"})
    with urllib.request.urlopen(request) as response, tmp.open("wb") as out:
        total = int(response.headers.get("Content-Length") or 0)
        seen = 0
        while chunk := response.read(1 << 20):
            out.write(chunk)
            seen += len(chunk)
            if total:
                pct = seen / total * 100
                sys.stdout.write(f"\r  {target.name}: {pct:5.1f}%  "
                                 f"({seen / 1e6:.1f}/{total / 1e6:.1f} MB)")
                sys.stdout.flush()
    if total:
        print()
    tmp.replace(target)


def main() -> int:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"ARGUS model fetch → {MODELS_DIR}\n")
    failures = 0
    for filename, expected, url in MODELS:
        target = MODELS_DIR / filename
        if target.is_file():
            if sha256(target) == expected:
                print(f"✓ {filename} (verified, skipped)")
                continue
            print(f"⚠ {filename} corrupt — re-downloading")
            target.unlink()
        print(f"↓ {filename}")
        for attempt in (1, 2):
            try:
                download(url, target)
                break
            except Exception as exc:  # network hiccup — retry once
                print(f"  attempt {attempt} failed: {exc}")
                if attempt == 2:
                    failures += 1
        if target.is_file() and sha256(target) != expected:
            print(f"  ✗ checksum mismatch for {filename}")
            failures += 1
    print("\nDone." if not failures else f"\n{failures} of {len(MODELS)} files failed.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
