#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt -r requirements-sitl.txt requests

download_file() (
    local target=$1 url=$2 mode=$3 download
    mkdir -p "$(dirname "$target")"
    download=$(mktemp "$target.XXXXXX")
    trap 'rm -f "$download"' EXIT
    curl --fail --location --retry 3 --connect-timeout 15 --max-time 150 "$url" --output "$download"
    chmod "$mode" "$download"
    mv "$download" "$target"
)

downloader=outputs/tools/satellite-imagery-downloader/src/image_downloading.py
if [[ ! -f "$downloader" ]]; then
    download_file "$downloader" \
        https://raw.githubusercontent.com/andolg/satellite-imagery-downloader/a77d0a17f23f32e5f2c0b5ca85378cd0353fbdbf/src/image_downloading.py \
        0644
fi

if [[ ! -x outputs/tools/arduplane && "$(uname -m)" == x86_64 ]]; then
    download_file outputs/tools/arduplane \
        https://firmware.ardupilot.org/Plane/stable-4.7.3/SITL_x86_64_linux_gnu/arduplane \
        0755
fi
