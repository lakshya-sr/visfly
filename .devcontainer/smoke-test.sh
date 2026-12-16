#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
unset DISPLAY WAYLAND_DISPLAY

python=.venv/bin/python
"$python" -m pip check
test -f outputs/tools/satellite-imagery-downloader/src/image_downloading.py
timeout 10s outputs/tools/arduplane --help >/dev/null
"$python" -m simulation --config config/dataset_demo.json
"$python" .devcontainer/check-mission.py
