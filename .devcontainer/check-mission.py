"""Exercise a complete simulated flight through the Codespaces HTTP routes."""

from contextlib import closing
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import cv2
import numpy as np


def request(port, path, payload=None):
    host = f"visfly-ci-{port}.app.github.dev"
    headers = {"Host": host, "Origin": f"https://{host}"}
    with closing(HTTPConnection("127.0.0.1", port, timeout=5)) as connection:
        if payload is None:
            connection.request("GET", path, headers=headers)
        else:
            headers["Content-Type"] = "application/json"
            connection.request("POST", path, json.dumps(payload), headers)
        with connection.getresponse() as response:
            body = response.read()
            expected = 200 if payload is None else 202
            assert response.status == expected, f"{path} returned {response.status}: {body[:300]!r}"
            return body


def wait_for_port(server, log):
    for _ in range(20):
        if match := re.search(r"https://visfly-ci-(\d+)\.app\.github\.dev", log.read_text(encoding="utf-8")):
            return int(match[1])
        assert server.poll() is None, "Mission Control exited during startup"
        time.sleep(0.5)
    raise TimeoutError("Mission Control did not start")


def check_flight(port):
    planner = json.loads(request(port, "/api/planner"))
    assert planner["camera_feed"] and planner["aircraft_model"] == "Rascal", planner
    started = json.loads(request(port, "/api/runs", {"waypoints_ne_m": planner["presets"]["straight"], "source": "gps"}))
    run = f"/api/runs/{started['id']}"
    offset = 0
    camera_checked = False
    deadline = time.monotonic() + 95
    while time.monotonic() < deadline:
        result = json.loads(request(port, f"{run}/track?offset={offset}"))
        offset = result["offset"]
        status = result["run"]
        if not camera_checked:
            camera = next((sample["camera"] for sample in result["track"] if sample.get("camera")), None)
            if camera is not None:
                jpeg = request(port, f"{run}/camera/{camera['tick']}.jpg")
                pixels = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
                assert pixels is not None and pixels.size > 0, "Camera endpoint did not return a valid image"
                camera_checked = True
        if status["state"] != "running":
            assert status["state"] == "complete", status
            break
        time.sleep(1)
    else:
        raise TimeoutError("The simulated flight did not finish")
    assert camera_checked, "The simulated flight produced no camera frames"
    replay = request(port, f"{run}/replay?embedded=1")
    assert b"function createSoftwareRenderer" in replay and b'href="/replay-embed.css"' in replay
    print("Mission Control completed the straight route and served a camera image and embedded replay.")
    return started["id"]


def main():
    with TemporaryDirectory() as directory:
        workspace = Path(directory)
        # Reuse bundled pixel data on the Pune coordinate frame to exercise the standard Rascal route without tiles.
        metadata = json.loads(Path("assets/terrain/demo.json").read_text(encoding="utf-8"))
        preferences = json.loads(Path("config/preferences.json").read_text(encoding="utf-8"))
        metadata.update(geographic_origin=preferences["geographic_origin"], resolution_m_per_px=2.0,
                        pixel_00_ne_m=[metadata["height_px"] - 1, 1 - metadata["width_px"]])
        (workspace / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
        shutil.copyfile("assets/terrain/demo.png", workspace / "map.png")
        output = workspace / "runs"
        environment = {**os.environ, "CODESPACES": "true", "CODESPACE_NAME": "visfly-ci",
                       "GITHUB_CODESPACES_PORT_FORWARDING_DOMAIN": "app.github.dev"}
        log = workspace / "mission.log"
        command = [sys.executable, "-m", "control", "--port", "0", "--base-port", "16350",
                   "--terrain-directory", str(workspace), "--output-dir", str(output)]
        with (log.open("wb") as stream,
              subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, env=environment) as server):
            try:
                run_id = check_flight(wait_for_port(server, log))
            except Exception:
                for path in (log, *output.glob("*.log")):
                    print(path.read_text(encoding="utf-8", errors="replace"), file=sys.stderr)
                raise
            finally:
                if server.poll() is None:
                    server.send_signal(signal.SIGINT)
                    try:
                        server.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        server.kill()
        standalone = workspace / "standalone.html"
        subprocess.run([sys.executable, "-m", "visualization.flight_replay", "--sitl-run", str(output / run_id),
                        "--output", str(standalone)], check=True, timeout=30)
        assert b"function createSoftwareRenderer" in standalone.read_bytes()


if __name__ == "__main__":
    main()
