#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
unset DISPLAY WAYLAND_DISPLAY

python=.venv/bin/python
"$python" -m pip check
test -f outputs/tools/satellite-imagery-downloader/src/image_downloading.py
timeout 10s outputs/tools/arduplane --help >/dev/null
"$python" main.py --config config/dataset_demo.json

forwarded_host=visfly-ci-8765.app.github.dev
CODESPACES=true CODESPACE_NAME=visfly-ci GITHUB_CODESPACES_PORT_FORWARDING_DOMAIN=app.github.dev \
    "$python" -m visfly mission --config config/dataset_demo.json &
mission_pid=$!
trap 'kill "$mission_pid" 2>/dev/null || true; wait "$mission_pid" || true' EXIT

curl --fail --silent --show-error --retry 10 --retry-connrefused --retry-delay 1 --max-time 5 \
    --header "Host: $forwarded_host" --header "Origin: https://$forwarded_host" \
    http://127.0.0.1:8765/api/planner |
    "$python" -c 'import json, sys; planner = json.load(sys.stdin); assert planner["camera_feed"]'
printf 'Mission Control responded using the Codespaces host and origin.\n'
