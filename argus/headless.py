"""Headless mode: analyse a video / image / demo without any GUI.

Usage examples (wired through the CLI):

    python -m argus image  assets/demo.jpg     -o annotated.jpg
    python -m argus video  clip.mp4            -o out.mp4
    python -m argus video  clip.mp4            --json report.json
    python -m argus demo                       -o demo_out.jpg

Prints a JSON intelligence report; optionally writes video or stills.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

import cv2

from .config import Settings, SourceKind
from .engine import ArgusEngine
from .sources import (DemoSource, ImageSource, VideoFileSource,
                      source_from_settings)


def _source(cfg: Settings):
    if cfg.source is SourceKind.IMAGE and cfg.image_path:
        return ImageSource(cfg.image_path)
    if cfg.source is SourceKind.VIDEO and cfg.video_path:
        return VideoFileSource(cfg.video_path)
    if cfg.source is SourceKind.DEMO:
        return DemoSource(cfg.demo_image)
    return source_from_settings(cfg)


def run_headless(cfg: Settings, out_path: Optional[Path] = None,
                 json_path: Optional[Path] = None,
                 warmup: int = 24) -> dict:
    """Process the configured source; return the final intel report."""
    source = _source(cfg)
    if source is None:
        raise SystemExit("No readable source for headless mode.")

    engine = ArgusEngine(cfg)
    output_video: Optional[cv2.VideoWriter] = None
    report: dict = {}
    frames = 0
    started = time.perf_counter()
    last_annotated = None

    try:
        while True:
            ok, frame = source.read()
            if not ok:
                break
            frames += 1
            result = engine.process(frame, mirror=False)
            last_annotated = result.annotated

            if out_path and cfg.source is SourceKind.VIDEO:
                if output_video is None:
                    h, w = result.annotated.shape[:2]
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    output_video = cv2.VideoWriter(
                        str(out_path), cv2.VideoWriter_fourcc(*"mp4v"),
                        float(cfg.fps or 24), (w, h))
                output_video.write(result.annotated)

            if cfg.source is SourceKind.IMAGE and frames >= warmup:
                break
            if cfg.source is SourceKind.DEMO and frames >= max(warmup, 36):
                break
            if cfg.duration and (time.perf_counter() - started) >= cfg.duration:
                break
            if cfg.source is SourceKind.VIDEO and frames >= 100_000:
                break
    finally:
        if output_video is not None:
            output_video.release()
        source.release()

    report = engine.report()  # capture before shutdown releases state
    engine.shutdown()
    report["frames_processed"] = frames
    report["wall_seconds"] = round(time.perf_counter() - started, 2)
    report["source"] = cfg.source.value

    if out_path and last_annotated is not None and cfg.source in (SourceKind.IMAGE, SourceKind.DEMO):
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), last_annotated)

    if json_path:
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report
