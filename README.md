<p align="center">
  <img src="docs/app_window.png" alt="ARGUS live overlay: 478-point facial mesh, age, gender, emotion and gaze tracking on three subjects" width="100%">
</p>

<h1 align="center">◉ A R G U S</h1>
<p align="center"><b>Real-Time Face Intelligence + Security Ops — 100% local, zero cloud.</b></p>

<p align="center">
  Detects every face in your camera or on your screen · maps 478 facial landmarks ·
  estimates real age, gender & emotion · measures head pose, gaze and attention ·
  recognizes faces you teach it · keeps a tamper-evident audit trail of everything it sees.
</p>

---

## What's new in v2

| | |
|---|---|
| ⚡ **Much faster** | New single-pass gender-age regressor (96×96) replaces two 224×224 classifiers, resolution-aware detection, staggered mesh cadence → **~2–3× the throughput**, ~27 fps on the demo scene even on a 2-core sandbox (see [Performance](#performance)) |
| 🎯 **Correct ages** | InsightFace's **MORPH-trained** age head regresses a real age instead of snapping into wide brackets. A 14-year-old reads ~14, not "-28" — validated against ground-truth portraits (child 8, teen ~17, adult ~40) |
| 🖥️ **Screen capture** | Point ARGUS at any display region — detect and recognize faces inside **video calls, streams, recordings** (`--source screen`, hotkey **C**) |
| 🛡️ **Security layer** | **Tamper-evident hash-chained audit ledger**, Ed25519 device signing, digital face fingerprints, threat heuristics (crowd surge / unknown probing), privacy redaction mode |
| 📦 **One-command exe** | PyInstaller spec + GitHub Actions workflow → ready-to-release binaries for Windows, Linux, macOS |

---

## Quick start

**Requirements:** Python 3.10+ and a webcam. Any OS. CPU is enough — GPU (CUDA / DirectML /
CoreML) providers are picked up automatically when present.

```bash
pip install -r requirements.txt
python scripts/download_models.py     # 5 models, ~48 MB, SHA-256 verified
python main.py
```

| No camera? | Try |
|---|---|
| Demo portrait (3 people) | `python main.py --source demo` |
| Synthetic camera feed | press **V** in the window |
| Screen capture (calls/streams) | `python main.py --source screen` or press **C** |
| Analyse a photo / video headlessly | `python main.py image photo.jpg -o out.jpg` |
| Hardware + model checks | `python -m argus cameras` / `python -m argus benchmark` / `python -m argus models` |

---

## What you see

<p align="center"><img src="docs/app_window.png" width="92%" alt="The ARGUS window"></p>

| Element | Meaning |
|---|---|
| Coloured brackets | One tracked person per colour; identity stable for the whole visit |
| Chip above each face | Name (or `SUBJECT 01`), gender, real age, emotion, tracking state |
| Dotted mesh / wireframe | 478 landmarks (**M** cycles off → points → full topology) |
| Dashed eye rays + reticle | Gaze direction; the reticle floats where the eyes cross a plane 30 cm ahead |
| Ring at top-right | Attention history (fraction of frames looking at the lens) |
| `Y… P… R…` | Head yaw / pitch / roll in degrees |
| `~1.2 m` | Pinhole distance estimate |
| Header pill | **✓ AUDIT CHAIN INTACT** — live status of the security ledger |

---

## The intelligence stack

| Stage | Model | Why |
|---|---|---|
| Detect | **YuNet 2023** (OpenCV Zoo) | Sub-millisecond CPU inference at ≤512 px, 5 landmarks, angle-robust |
| Mesh | **MediaPipe FaceLandmarker** | 478 pts + 52 blendshapes + head-pose matrix in one pass, per-face crop |
| Gender · Age | **InsightFace gender-age** (MORPH, MobileNetV2) | One 96×96 pass; regresses true age (validated: child 8, teen ~17, adult ~46) |
| Emotion | **MobileFaceNet · Progressive Teacher** | 7-class expressions fused with blendshape signals |
| Identity | **SFace 2021** (OpenCV Zoo) | 128-d embeddings, LFW-operating-point cosine matching (0.363) |

### Pipeline per frame

```
frame (camera / file / screen)
   │  downscale to ≤512 px
   ├─▶ YuNet detect ─▶ IoU tracker (occlusion memory, stable IDs)
   ├─▶ per-face crop → mesh pass (478 pts, pose, blendshapes)   [staggered]
   ├─▶ 3D geometry: yaw/pitch/roll · gaze · distance · quality
   ├─▶ gender+age (96², time-sliced) + emotion (blendshape-fused)
   ├─▶ recognition (SFace vs local gallery) + face fingerprint
   ├─▶ security: audit ledger · threat heuristics · redaction state
   ▼
HUD + per-face overlays ─▶ Qt window / video file / JSON report
```

---

## Performance

Measured on a **2 vCPU sandbox with no GPU**, 3 faces at 1280×720:

| | v1 | v2 |
|---|---|---|
| Pipeline throughput (headless) | ~9 fps | **~17–27 fps** |
| Detection | 20 ms (960 px) | **7 ms (512 px)** |
| Gender + age pass | 98 ms (2 × GoogLeNet-224) | **~3 ms (1 × 96²)** |
| Mesh per face | ~12 ms full-frame | **~4–10 ms staggered crops** |
| Download size (models) | 91 MB | **48 MB** |

On any modern laptop (4–8 threads) that comfortably clears **30 fps**. Additional levers:
`--fast` preset, `--max-faces 4`, `--mesh off`, `--width 960 --height 540`. The engine
automatically coarsens attribute cadence if frames get heavy.

---

## Cybersecurity features

ARGUS ships a real security layer, not just a dashboard:

| Feature | What it does |
|---|---|
| **Hash-chained audit ledger** | Every sighting, enrollment, deletion, snapshot and alert is appended to `data/security/audit.jsonl` as `sha256(prev + record)`. Edit, delete or reorder any record and `verify()` names the exact broken link. |
| **Ed25519 device identity** | A keypair is generated on first run; every ledger record is signed. `security export` bundles a signed, self-verifiable case file. |
| **Digital face fingerprints** | Known identities get a stable 16-hex fingerprint (`sha256(device salt + name + enrollment embedding)`); live sightings get a **SimHash perceptual fingerprint** (~98% stable under embedding jitter) that lets you correlate events without storing faces. |
| **Threat heuristics** | `CROWD_SURGE` (many distinct faces in a short window) and `UNKNOWN_PROBING` (high unrecognized-face rate — possible scanning/spoofing) raise throttled security alerts, written into the ledger and shown as toasts. |
| **Sensitive mode / redaction** | When analysing a live screen, exports withhold identity labels and `--redact` pixelates every face in saved snapshots. |

```bash
python -m argus security status      # device identity + chain integrity
python -m argus security show        # last 20 ledger records
python -m argus security verify      # full JSON verification report
python -m argus security export      # signed audit bundle → data/security/
```

Example ledger:

```
#0001 2026-12-05T09:23:34  SESSION_START       argus              ...
#0002 2026-12-05T09:23:38  FACE_SEEN           Alice              fingerprint=261965F10A0B1F3C gender=female age=33
#0003 2026-12-05T09:23:41  IDENTITY_ENROLLED   Alice              fingerprint=261965F10A0B1F3C
#0004 2026-12-05T09:24:02  THREAT_ALERT        CROWD_SURGE        6 distinct faces in 10s
```

---

## Screen capture — faces in video calls

```bash
python main.py --source screen                 # primary display
python main.py --source screen --monitor 2     # second monitor
python main.py --source screen --window "Zoom" # window by title (Windows)
python main.py --source screen --region 0,0,1280,720
```

In the app press **C** to toggle camera ↔ screen. The same detection, mesh, age, gender,
emotion and identity paths run unchanged — and because a screen may show colleagues,
sensitive mode keeps their identities out of exported reports until you explicitly enroll them.

---

## Build your own executable

```bash
pip install -r requirements.txt pyinstaller cryptography
python scripts/download_models.py
python scripts/build_exe.py            # → dist/ARGUS/ (onedir, fast start)
python scripts/build_exe.py --onefile  # → dist/ARGUS.exe (single file)
```

The spec bundles models, assets, the icon and the Qt runtime, and excludes
torch/tensorflow/PyQt to keep the footprint lean. The repo also contains a **GitHub Actions
workflow** (`.github/workflows/build.yml`) that builds Windows, Linux and macOS binaries on
every `v*` tag and attaches them to the GitHub release automatically — push a tag and your
release assembles itself.

> Build on the target OS: PyInstaller does not cross-compile. The workflow handles all
> three platforms for you.

### MediaPipe packaging (two things that break silently)

MediaPipe needs special care in frozen builds. Both issues below previously produced an
app that *launched fine but drew no face mesh* — the failures were swallowed per-frame:

1. **The native core is a data-loaded library, not an extension module.**
   `mediapipe/tasks/c/libmediapipe.{dll,so,dylib}` is opened via
   `importlib.resources` + `ctypes.CDLL`. Neither PyInstaller nor
   `pyinstaller-hooks-contrib` has a hook for it, and `collect_data_files` skips shared
   libraries. It must be collected with `collect_dynamic_libs("mediapipe")` into
   `binaries` (see `argus.spec`).
2. **matplotlib is a hard dependency of MediaPipe — do not exclude it.**
   `mediapipe/__init__` → `tasks.python` → `vision/__init__` → `drawing_utils` does
   `import matplotlib.pyplot` at module level. Excluding matplotlib makes *every*
   mediapipe import raise `ModuleNotFoundError`. It ships in the bundle; only its unused
   Qt backends and test suites are trimmed.

`argus.spec` handles both, and `tests/test_core.py` guards against regressions. If a
packaged build ever misbehaves, read **`argus_diagnostics.log`** next to the executable —
it records the Python version, frozen state, resolved model paths, landmarker
initialisation and full tracebacks for any mesh failure. Verify a build headlessly with:

```bash
# every face must report 478-point mesh data
python main.py demo --json build_check.json
ARGUS_GUI_SHOT=shot.png:8 ./dist/ARGUS/ARGUS run --source demo   # live GUI capture
```

---

## Hotkeys

| Key | Action | Key | Action |
|---|---|---|---|
| **P** | Pause / resume | **E** | Enroll selected face |
| **M** | Mesh off → points → full | **G** | Known-faces manager |
| **S** | Save annotated snapshot | **F** | Fullscreen |
| **C** | Toggle screen capture | **A** | Security audit dialog |
| **Ctrl+R** | Start / stop recording | **R** | Rescan cameras |
| **V** | Synthetic camera feed | **D** | Demo portrait |
| **O** | Open video / image | **Esc** | Exit fullscreen / quit |

---

## Teaching it faces

1. Click a face — a reticle marks your **TARGET**.
2. Press **E**, type a name.
3. Done — the embedding joins `data/gallery.json` and the person is recognized in every
   future session (and gets a stable audit fingerprint).

Up to 8 embeddings per person (vary lighting/angle for best results). Everything is plain
local files: inspect, back up or delete them at will.

---

## Headless mode & automation

```bash
python main.py image team.jpg -o team.jpg --json team.json
python main.py video clip.mp4 -o annotated.mp4 --json clip.json
python main.py demo --json demo.json
python -m argus benchmark
```

JSON reports carry, per subject: identity + confidence, **real age**, gender, emotion +
confidence, pose angles, distance, attention, looking-at-camera, fingerprint and box.

---

## Project layout

```
argus/
├── main.py                  # entry point
├── argus.spec               # PyInstaller build spec
├── .github/workflows/       # CI: Windows/Linux/macOS release binaries
├── argus/
│   ├── cli.py               # run / image / video / demo / cameras / models / benchmark / security
│   ├── ui.py                # Qt window, canvas, gallery, audit dialog, hotkeys
│   ├── engine.py            # per-frame intelligence pipeline
│   ├── inferencers.py       # YuNet, mesh, SFace, gender-age, emotion wrappers
│   ├── geometry.py          # pose, gaze, distance, iris metrics (pure numpy)
│   ├── tracker.py           # IoU tracker + smoothed per-track state
│   ├── identity.py          # local face gallery + fingerprints
│   ├── security.py          # audit ledger, Ed25519 identity, SimHash, redaction
│   ├── screen.py            # screen-capture source
│   ├── drawing.py           # HUD, tags, mesh, gaze, panels — on-frame rendering
│   ├── sources.py           # camera / video / image / demo / pattern
│   ├── headless.py          # batch analysis + JSON
│   ├── recorder.py          # session recording
│   ├── models.py            # model registry + SHA-256 + ONNX sessions
│   ├── testpattern.py       # synthetic calibration portrait
│   ├── quiet.py             # native-log hygiene
│   └── config.py            # every knob in one dataclass
├── models/                  # weights (git-ignored; fetched by script)
├── scripts/                 # model fetchers + exe builder
├── tests/                   # unit + integration suites
└── docs/                    # screenshots + showcase
```

---

## Engineering notes

**Age accuracy.** The previous Adience head collapsed everything into 8 wide brackets
(15–20, 25–32…) and its expected-value blend read a young face as ~28. The MORPH-trained
regressor predicts a continuous age validated here against ground truth: the reference
child portrait → **8**, a teen → **~17**, an adult → **~46**. It's one small model doing the
work of two bigger ones, which is where much of the speed-up comes from.

**Tracking under occlusion.** Greedy IoU association; a track survives 18 missed frames
(~0.6 s at 30 fps) so identity persists through head turns and hands.

**Mesh cadence.** Per-face crops are normalized to 224–320 px, and with >2 faces the mesh
is staggered across frames (the largest subject stays fresh). Smoothing hides the cadence
while cutting the per-frame budget roughly in half.

**Ledger threat model.** The chain defends against *post-hoc edits by someone with file
access*: any modification breaks `sha256(prev + record)`. Device signing additionally lets
a third party verify an exported bundle without trusting your machine. It does not encrypt
the ledger — embeddings never appear in it (only commitments and fingerprints).

---

## Privacy & responsible use

- **No network calls at runtime.** Models are fetched once; frames never leave the machine.
- **Age and gender are estimates.** The MORPH head is trained on balanced data but all such
  models have demographic biases — present them as hints, never as facts about a person.
- **Consent.** Screen capture and identity enrollment are powerful; using them on people
  without consent may be unlawful where you live. Point this at your own devices and
  consenting subjects.
- **Clean by default.** Nothing is recorded or saved unless you press S / Ctrl+R / enroll.

---

## Tests

```bash
python tests/test_core.py        # 13 fast unit tests (geometry, tracker, gallery, security math)
python tests/test_pipeline.py    # integration: real models on the demo portrait
python -m pytest tests/ -q       # same, under pytest
```

---

## Credits & licenses

- **YuNet · SFace · MobileFaceNet-FER** — [OpenCV Zoo](https://github.com/opencv/opencv_zoo) (Apache-2.0)
- **FaceLandmarker** — [MediaPipe](https://developers.google.com/mediapipe) (Apache-2.0)
- **Gender · Age** — [InsightFace](https://github.com/deepinsight/insightface) `genderage.onnx`, MORPH-trained (MIT), mirrored via [fofr/comfyui](https://huggingface.co/fofr/comfyui)
- **SFace** — Zhong et al., *Sigmoid-Constrained Hypersphere Loss*; **Progressive Teacher** — Jiang et al.

ARGUS itself is MIT licensed; model files keep their upstream licenses.

---

<p align="center"><i>Built for people who want real computer vision — not a cloud invoice.</i><br>
<b>◉ ARGUS</b> · Real-Time Face Intelligence</p>
