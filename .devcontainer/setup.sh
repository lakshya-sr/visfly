#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt -r requirements-sitl.txt requests

mkdir -p outputs/tools
downloader=outputs/tools/satellite-imagery-downloader
if [[ ! -e "$downloader" ]]; then
    git clone --no-checkout https://github.com/andolg/satellite-imagery-downloader.git "$downloader"
fi
if [[ ! -f "$downloader/src/image_downloading.py" ]]; then
    git -C "$downloader" checkout --detach a77d0a17f23f32e5f2c0b5ca85378cd0353fbdbf
fi

if [[ ! -x outputs/tools/arduplane && "$(uname -m)" == x86_64 ]]; then
    download=$(mktemp outputs/tools/arduplane.XXXXXX)
    trap 'rm -f "$download"' EXIT
    curl --fail --location --retry 3 --connect-timeout 15 --max-time 150 \
        https://firmware.ardupilot.org/Plane/stable-4.7.3/SITL_x86_64_linux_gnu/arduplane \
        --output "$download"
    chmod u+x "$download"
    mv "$download" outputs/tools/arduplane
fi
