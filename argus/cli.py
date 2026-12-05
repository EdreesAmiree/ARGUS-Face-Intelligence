"""ARGUS command-line interface.

    python main.py                       # live window, default camera
    python main.py --camera 1            # different camera
    python main.py --source demo         # camera-less demo portrait
    python main.py image photo.jpg       # analyse a still headlessly
    python main.py video clip.mp4 -o annotated.mp4 --json report.json
    python -m argus cameras              # list cameras
    python -m argus benchmark            # per-stage speed test
    python -m argus models               # verify model checksums
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

from . import BANNER, __app_name__, __tagline__, __version__
from .config import DEMO_IMAGE, MODELS_DIR, MeshMode, Settings, SourceKind
from .models import MODELS, ModelMissingError, ensure_models


def _settings_from_args(args) -> Settings:
    source_name = getattr(args, "source", "camera") or "camera"
    source = {
        "camera": SourceKind.CAMERA, "video": SourceKind.VIDEO,
        "image": SourceKind.IMAGE, "demo": SourceKind.DEMO,
        "screen": SourceKind.SCREEN,
    }[source_name]
    region = getattr(args, "region", None)
    screen_region = None
    if region:
        try:
            parts = [int(v) for v in region.split(",")]
            if len(parts) == 4:
                screen_region = tuple(parts)
        except ValueError:
            screen_region = None
    video = getattr(args, "video", None)
    image = getattr(args, "image", None)
    record = getattr(args, "record", None)
    out = getattr(args, "out", None)
    cfg = Settings(
        source=source,
        camera_index=args.camera,
        video_path=Path(video) if video else None,
        image_path=Path(image) if image else None,
        width=args.width, height=args.height, fps=args.fps,
        mirror=not args.no_mirror,
        hud=not args.no_hud,
        mesh_mode=MeshMode(args.mesh),
        max_faces=args.max_faces,
        det_threshold=args.threshold,
        record_path=Path(record) if record else None,
        output_path=Path(out) if out else None,
        duration=getattr(args, "duration", None),
        verbose=args.verbose,
    )
    cfg.screen_monitor = getattr(args, "monitor", 1)
    cfg.screen_region = screen_region
    cfg.screen_window = getattr(args, "window", None)
    if getattr(args, "fast", False):
        cfg = cfg.fast_preset()
    return cfg


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="argus", description=f"{__app_name__} — {__tagline__}",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Run with no arguments to start the live camera window.",
    )
    parser.add_argument("--version", action="version",
                        version=f"{__app_name__} {__version__}")

    sub = parser.add_subparsers(dest="command")

    def add_common(p):
        p.add_argument("--camera", type=int, default=0, metavar="N",
                       help="camera index (default 0)")
        p.add_argument("--width", type=int, default=1280)
        p.add_argument("--height", type=int, default=720)
        p.add_argument("--fps", type=int, default=30)
        p.add_argument("--max-faces", type=int, default=8)
        p.add_argument("--threshold", type=float, default=0.6,
                       help="detection confidence 0..1 (default 0.6)")
        p.add_argument("--mesh", choices=[m.value for m in MeshMode],
                       default="points")
        p.add_argument("--no-hud", action="store_true",
                       help="clean output without the telemetry overlay")
        p.add_argument("--no-mirror", action="store_true")
        p.add_argument("--fast", action="store_true",
                       help="low-latency preset for weak machines")
        p.add_argument("--verbose", action="store_true")

    run = sub.add_parser("run", help="live window (default)")
    run.add_argument("--source", choices=["camera", "video", "image", "demo",
                                          "screen"], default="camera")
    run.add_argument("--video", type=str)
    run.add_argument("--image", type=str)
    run.add_argument("--monitor", type=int, default=1,
                     help="display index for --source screen (mss numbering: 1 = primary)")
    run.add_argument("--window", type=str, default=None,
                     help="capture a window by title substring (Windows)")
    run.add_argument("--region", type=str, default=None,
                     help="capture region --region LEFT,TOP,WIDTH,HEIGHT")
    run.add_argument("--record", type=str, metavar="PATH.mp4")
    run.add_argument("--out", type=str)
    run.add_argument("--duration", type=float)
    add_common(run)

    image = sub.add_parser("image", help="analyse a still image (headless)")
    image.add_argument("path")
    image.add_argument("-o", "--out", type=str, default="argus_annotated.jpg")
    image.add_argument("--json", type=str)
    image.add_argument("--hud", action="store_true", help="include the telemetry overlay")
    add_common(image)

    video = sub.add_parser("video", help="analyse a video file (headless)")
    video.add_argument("path")
    video.add_argument("-o", "--out", type=str, metavar="PATH.mp4")
    video.add_argument("--json", type=str)
    video.add_argument("--duration", type=float)
    add_common(video)

    demo = sub.add_parser("demo", help="analyse the built-in demo portrait")
    demo.add_argument("-o", "--out", type=str, default="argus_demo.jpg")
    demo.add_argument("--json", type=str)
    add_common(demo)

    security = sub.add_parser("security", help="audit ledger & device identity")
    security.add_argument("action", nargs="?", default="status",
                          choices=["status", "verify", "show", "export"])
    security.add_argument("--last", type=int, default=20,
                          help="entries to show (0 = all)")

    sub.add_parser("cameras", help="list available camera indices")
    sub.add_parser("models", help="verify model files and checksums")
    sub.add_parser("benchmark", help="per-stage performance test")
    return parser


def _run_gui(cfg: Settings) -> int:
    try:
        from .sources import source_from_settings
        from .ui import launch
    except ImportError as exc:
        print(f"GUI unavailable ({exc}). Falling back to headless mode.")
        return _run_headless_gui_fallback(cfg)
    source = source_from_settings(cfg)
    if source is None and cfg.source is SourceKind.CAMERA:
        print("⚠  No camera detected. The window will show a welcome screen —")
        print("   plug in a camera and press R, or use: python main.py --source demo")
    if cfg.output_path and cfg.duration:
        print("⚠  --out/--duration apply to headless mode; GUI ignores them.")
    return launch(cfg, source)


def _run_headless_gui_fallback(cfg: Settings) -> int:
    from .headless import run_headless
    report = run_headless(cfg, cfg.output_path)
    print(json.dumps(report, indent=2))
    return 0


def _cmd_image(args) -> int:
    from .headless import run_headless
    cfg = _settings_from_args(args)
    cfg.source, cfg.image_path = SourceKind.IMAGE, Path(args.path)
    cfg.hud = args.hud
    if not cfg.image_path.is_file():
        print(f"✗ Image not found: {cfg.image_path}")
        return 2
    report = run_headless(cfg, Path(args.out),
                          Path(args.json) if args.json else None)
    _print_report(report)
    print(f"\n✓ Annotated image → {args.out}")
    return 0


def _cmd_video(args) -> int:
    from .headless import run_headless
    cfg = _settings_from_args(args)
    cfg.source, cfg.video_path = SourceKind.VIDEO, Path(args.path)
    if not cfg.video_path.is_file():
        print(f"✗ Video not found: {cfg.video_path}")
        return 2
    report = run_headless(cfg, Path(args.out) if args.out else None,
                          Path(args.json) if args.json else None)
    _print_report(report)
    if args.out:
        print(f"\n✓ Annotated video → {args.out}")
    return 0


def _cmd_demo(args) -> int:
    from .headless import run_headless
    cfg = _settings_from_args(args)
    cfg.source = SourceKind.DEMO
    if not DEMO_IMAGE.is_file():
        print("ℹ  assets/demo.jpg missing — using the synthetic calibration scene.")
    report = run_headless(cfg, Path(args.out),
                          Path(args.json) if args.json else None)
    _print_report(report)
    print(f"\n✓ Annotated image → {args.out}")
    return 0


def _cmd_security(args) -> int:
    from .security import SecurityLedger, AUDIT_FILE, SECURITY_DIR

    ledger = SecurityLedger()
    identity = ledger.identity
    if args.action == "status":
        report = ledger.verify()
        print(f"Device identity   : {identity.fingerprint}  ({identity.algorithm})")
        print(f"Audit ledger      : {AUDIT_FILE}")
        print(f"Records           : {report['entries']}")
        print(f"Chain integrity   : {'✓ VALID' if report['valid'] else '✗ BROKEN'}")
        print(f"                    {report['message']}")
        if not report["valid"]:
            return 1
        print(f"Cases folder      : {SECURITY_DIR}")
        return 0
    if args.action == "verify":
        report = ledger.verify()
        print(json.dumps(report, indent=2))
        return 0 if report["valid"] else 1
    if args.action == "show":
        if not AUDIT_FILE.is_file():
            print("Ledger is empty.")
            return 0
        lines = AUDIT_FILE.read_text(encoding="utf-8").strip().splitlines()
        if args.last > 0:
            lines = lines[-args.last:]
        for line in lines:
            record = json.loads(line)
            detail = record.get("detail", {})
            bits = " ".join(f"{k}={v}" for k, v in detail.items()
                            if k in ("fingerprint", "gender", "age", "identified"))
            print(f"#{record['seq']:04d} {record['timestamp']}  "
                  f"{record['kind']:<18} {record['subject']:<18} {bits}")
        return 0
    if args.action == "export":
        report = ledger.verify()
        out = SECURITY_DIR / time.strftime("audit_export_%Y%m%d_%H%M%S.json")
        payload = {
            "device": identity.fingerprint,
            "algorithm": identity.algorithm,
            "verification": report,
            "exported": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "ledger": [json.loads(l) for l in
                       AUDIT_FILE.read_text(encoding="utf-8").strip().splitlines()]
            if AUDIT_FILE.is_file() else [],
        }
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Exported signed audit bundle → {out}")
        return 0
    return 2


def _cmd_cameras(_args) -> int:
    from .sources import probe_cameras
    print("Probing camera indices 0-3 …")
    found = probe_cameras()
    if not found:
        print("✗ No cameras responded.")
        print("  · check the device is connected and not in use by another app")
        print("  · on Linux ensure your user is in the 'video' group")
        return 1
    for index in found:
        print(f"✓ camera {index} — available")
    print(f"\nUse:  python main.py --camera {found[0]}")
    return 0


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _cmd_models(_args) -> int:
    print(f"Model directory: {MODELS_DIR}")
    ok = True
    for key, spec in MODELS.items():
        path = MODELS_DIR / spec.filename
        if not path.is_file():
            print(f"✗ {spec.filename:<52} MISSING")
            ok = False
            continue
        match = _sha256(path) == spec.sha256
        ok = ok and match
        state = "✓ checksum ok" if match else "⚠ checksum mismatch"
        print(f"{'✓' if match else '⚠'} {spec.filename:<52} "
              f"{path.stat().st_size / 1e6:6.1f} MB  {state}")
    print("\nAll models verified." if ok else
          "\nRun scripts/download_models.* to repair missing or mismatched files.")
    from . import diagnostics
    print(f"Diagnostics log: {diagnostics.log_path()}")
    return 0 if ok else 1


def _cmd_benchmark(_args) -> int:
    try:
        ensure_models()
    except ModelMissingError as exc:
        print(exc)
        return 1
    import cv2

    from .engine import ArgusEngine
    from .config import Settings
    from .sources import DemoSource

    print(BANNER)
    print("Benchmark: demo portrait through the full pipeline …\n")
    engine = ArgusEngine(Settings(source=SourceKind.DEMO))
    source = DemoSource()
    _, frame = source.read()

    face_crop = cv2.resize(frame, (320, 320))
    stages: dict[str, list[float]] = {
        "detect": [], "mesh (per face)": [], "age+gender": [],
        "emotion": [], "embedding": [], "full frame": [],
    }
    engine.process(frame, mirror=False)  # warm up native sessions
    for i in range(30):
        t0 = time.perf_counter()
        engine.detector.detect(frame)
        t1 = time.perf_counter()
        engine.mesher.detect_crop(face_crop)
        t2 = time.perf_counter()
        engine.demographics.analyze(face_crop)
        t3 = time.perf_counter()
        engine.emotion.predict(cv2.resize(face_crop, (112, 112)))
        t4 = time.perf_counter()
        engine.embedder.embed(cv2.resize(face_crop, (112, 112)))
        t5 = time.perf_counter()
        if i >= 5:  # skip warmup frames
            stages["detect"].append(t1 - t0)
            stages["mesh (per face)"].append(t2 - t1)
            stages["age+gender"].append(t3 - t2)
            stages["emotion"].append(t4 - t3)
            stages["embedding"].append(t5 - t4)
        engine.process(frame, mirror=False)
        stages["full frame"].append(time.perf_counter() - t5)

    print(f"{'STAGE':<16}{'MEAN':>9}{'P95':>9}")
    print("-" * 34)
    for name, samples in stages.items():
        if not samples:
            continue
        mean = 1000 * sum(samples) / len(samples)
        p95 = 1000 * sorted(samples)[max(0, int(len(samples) * 0.95) - 1)]
        print(f"{name:<16}{mean:>7.1f}ms{p95:>7.1f}ms")
    full = stages["full frame"]
    mean_frame = sum(full) / len(full)
    print("-" * 34)
    print(f"{'estimated fps':<16}{1 / mean_frame:>8.1f}")
    return 0


def _print_report(report: dict) -> None:
    faces = report.get("faces", [])
    print(f"\n{'═' * 66}\n  ARGUS INTELLIGENCE REPORT — {report.get('timestamp')}")
    print(f"  {report['subjects']} subject(s) · frame {report.get('frame')} · "
          f"{report.get('fps', 0)} fps\n{'═' * 66}")
    if not faces:
        print("  No faces detected.")
        return
    for face in faces:
        name = face.get("identity") or f"SUBJECT {face['track_id']:02d}"
        print(f"\n  ▸ {name}")
        line = []
        if face.get("gender"):
            line.append(f"gender: {face['gender']}")
        if face.get("age"):
            line.append(f"age: {face['age']}")
        if face.get("emotion"):
            line.append(f"emotion: {face['emotion']} ({face['emotion_confidence']:.0%})")
        if line:
            print("    " + " · ".join(line))
        pose = [f"yaw {face['yaw_deg']:+.0f}°" if face.get("yaw_deg") is not None else None,
                f"pitch {face['pitch_deg']:+.0f}°" if face.get("pitch_deg") is not None else None,
                f"roll {face['roll_deg']:+.0f}°" if face.get("roll_deg") is not None else None]
        if any(pose):
            print("    " + " · ".join(p for p in pose if p))
        extras = []
        if face.get("distance_cm") is not None:
            extras.append(f"distance ~{face['distance_cm'] / 100:.2f} m")
        if face.get("looking_at_camera") is not None:
            extras.append("looking at camera" if face["looking_at_camera"] else "looking away")
        if face.get("attention") is not None:
            extras.append(f"attention {face['attention']:.0%}")
        if extras:
            print("    " + " · ".join(extras))


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command is None:  # bare invocation → live camera window
        args = parser.parse_args(["run"] + list(argv or []))

    try:
        ensure_models()
    except ModelMissingError as exc:
        print(exc)
        return 1

    if args.command == "security":
        return _cmd_security(args)
    if args.command == "cameras":
        return _cmd_cameras(args)
    if args.command == "models":
        return _cmd_models(args)
    if args.command == "benchmark":
        return _cmd_benchmark(args)
    if args.command == "image":
        return _cmd_image(args)
    if args.command == "video":
        return _cmd_video(args)
    if args.command == "demo":
        return _cmd_demo(args)

    cfg = _settings_from_args(args)
    print(BANNER)
    if args.command == "run" and cfg.output_path and args.duration:
        from .headless import run_headless
        report = run_headless(cfg, cfg.output_path)
        _print_report(report)
        return 0
    return _run_gui(cfg)


if __name__ == "__main__":
    sys.exit(main())
