#!/usr/bin/env bash
# ARGUS model fetch — macOS / Linux. Delegates to the Python fetcher.
set -euo pipefail
cd "$(dirname "$0")/.."
exec python3 scripts/download_models.py
