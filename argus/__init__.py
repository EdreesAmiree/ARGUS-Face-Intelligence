"""ARGUS — real-time face intelligence.

A local, privacy-first computer-vision engine that turns any camera feed
into a live intelligence overlay: multi-face detection, 478-point facial
geometry, estimated age, gender, emotion, head pose, gaze and attention,
plus persistent face identity recognition.
"""

from __future__ import annotations

from .quiet import configure_environment, release_qt_env

configure_environment()
release_qt_env()

__version__ = "2.0.0"
__app_name__ = "ARGUS"
__tagline__ = "Real-Time Face Intelligence"

BANNER = """
  +------------------------------------------+
  |   A R G U S                              |
  |   Real-Time Face Intelligence   v{version}   |
  +------------------------------------------+
""".format(version=__version__).rstrip("\n")
