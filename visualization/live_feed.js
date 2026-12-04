"use strict";

const liveChunkBytes = 128 * 1024;
const livePollMs = 100;

function telemetryVector(value) {
  return Array.isArray(value) && value.length === 3 && value.every(Number.isFinite);
}

function checkLiveFrame(record, route, lastTime) {
  const pose = record.pose;
  if (!Array.isArray(pose) || pose.length !== 3 || !Number.isFinite(pose[0])
      || pose[0] <= lastTime || pose[0] < 0 || !telemetryVector(pose[1])
      || !Array.isArray(pose[2]) || pose[2].length !== 3 || !pose[2].every(telemetryVector)) {
    throw new Error("Invalid or out-of-order flight pose.");
  }
  const nav = record.navigation;
  if (nav !== null && (!Array.isArray(nav) || nav.length !== 5 || !Number.isFinite(nav[0])
      || nav[0] < 0 || nav[0] > pose[0] || (nav[1] !== null && !telemetryVector(nav[1]))
      || typeof nav[2] !== "string" || !Number.isInteger(nav[3]) || nav[3] < 0 || nav[3] > route.waypoints.length
      || (nav[4] !== null && (!Number.isFinite(nav[4]) || nav[4] < 0)))) {
    throw new Error("Invalid navigation state.");
  }
}

function installLiveFeed(terrainId, view) {
  const button = document.getElementById("open-feed");
  const status = document.getElementById("live-status");
  const snapshot = document.getElementById("snapshot-file");
  const snapshotButton = document.getElementById("load-snapshot");
  const snapshotHint = "For live updates, open this HTML file directly in desktop Chrome or Chromium.";
  let liveAvailable = window.self === window.top && typeof window.showOpenFilePicker === "function";
  let connection = null;
  let timer;

  if (!liveAvailable) {
    button.hidden = true;
    status.textContent = snapshotHint;
  }

  function disconnect(message) {
    connection = null;
    clearTimeout(timer);
    status.textContent = message;
    button.textContent = "Open telemetry";
  }

  async function connect(handle, oneTime = false) {
    if (!handle || handle.kind !== "file") {
      disconnect("Select a telemetry file.");
      return;
    }
    clearTimeout(timer);
    const token = {};
    connection = token;
    let offset = 0;
    let pending = "";
    let route;
    let lastTime = -1;
    let lastUpdate = performance.now();
    button.textContent = oneTime ? "Open telemetry" : "Disconnect";
    status.textContent = oneTime ? "Reading telemetry snapshot" : "Waiting for telemetry";

    async function poll() {
      try {
        const file = await handle.getFile();
        if (connection !== token) return;
        if (file.size < offset) throw new Error("Telemetry file was truncated.");
        if (file.size > offset) {
          // Read the header first. Thereafter jump near the end of a large backlog.
          const skipped = route && file.size - offset > 2 * liveChunkBytes;
          const start = skipped ? file.size - liveChunkBytes : offset;
          const end = Math.min(file.size, start + liveChunkBytes);
          let text = await file.slice(start, end).text();
          if (connection !== token) return;
          if (skipped) {
            const boundary = text.indexOf("\n");
            if (boundary < 0) throw new Error("Telemetry record is too large.");
            text = text.slice(boundary + 1);
            pending = "";
          }
          const lines = (pending + text).split("\n");
          pending = lines.pop();
          if (pending.length > liveChunkBytes) throw new Error("Telemetry record is too large.");
          offset = end;
          const frames = [];
          let finished;
          for (const line of lines) {
            const record = JSON.parse(line);
            if (finished !== undefined) throw new Error("Unexpected data after the flight ended.");
            if (!route) {
              if (record.type !== "header" || record.version !== 1) throw new Error("Unsupported telemetry header.");
              if (record.terrain_id !== terrainId) throw new Error("This feed uses a different terrain.");
              route = record.route;
              if (!route || !Number.isFinite(route.radius) || route.radius <= 0
                  || !Array.isArray(route.waypoints) || !route.waypoints.length
                  || !route.waypoints.every(telemetryVector)) throw new Error("Invalid route in the telemetry header.");
              view.header(record, handle.name);
            } else if (record.type === "frame") {
              checkLiveFrame(record, route, lastTime);
              lastTime = record.pose[0];
              frames.push(record);
            } else if (record.type === "end" && typeof record.ok === "boolean") {
              finished = record.ok;
            } else {
              throw new Error("Unsupported telemetry record.");
            }
          }
          if (frames.length) {
            view.frames(frames);
            lastUpdate = performance.now();
            if (!oneTime) status.textContent = "Receiving telemetry";
          }
          if (finished !== undefined) {
            const result = finished ? "Flight complete" : "Simulation stopped before completion";
            disconnect(oneTime ? "Snapshot · " + result : result);
            return;
          }
        }
        if (oneTime && offset === file.size) {
          disconnect(route ? "Snapshot loaded · select it again to refresh" : "The snapshot does not contain a complete flight header yet.");
          return;
        }
        if (performance.now() - lastUpdate > 2500) status.textContent = "Waiting for new telemetry";
      } catch (error) {
        if (connection !== token) return;
        // A growing local file can change between getFile() and reading its bytes.
        if (oneTime || error.name !== "NotReadableError") {
          disconnect(error.message);
          return;
        }
      }
      if (connection === token) timer = setTimeout(poll, oneTime ? 0 : livePollMs);
    }
    await poll();
  }

  function loadSnapshot(file) {
    if (file) return connect({ kind: "file", name: file.name, getFile: async () => file }, true);
  }

  snapshotButton.addEventListener("click", () => snapshot.click());
  snapshot.addEventListener("change", () => {
    const file = snapshot.files[0];
    snapshot.value = "";
    loadSnapshot(file);
  });

  button.addEventListener("click", async () => {
    if (connection) {
      disconnect("Disconnected");
      return;
    }
    try {
      const [handle] = await window.showOpenFilePicker({
        multiple: false, types: [{ description: "Flight telemetry", accept: { "application/json": [".jsonl"] } }],
      });
      await connect(handle);
    } catch (error) {
      if (error.name === "SecurityError" || error.name === "NotAllowedError") {
        liveAvailable = false;
        button.hidden = true;
        disconnect(snapshotHint);
      } else if (error.name !== "AbortError") disconnect(error.message);
    }
  });
  const scene = document.getElementById("scene");
  scene.addEventListener("dragover", (event) => event.preventDefault());
  scene.addEventListener("drop", async (event) => {
    event.preventDefault();
    const item = Array.from(event.dataTransfer.items).find((entry) => entry.kind === "file");
    const file = event.dataTransfer.files[0];
    if (!liveAvailable || !item || typeof item.getAsFileSystemHandle !== "function") {
      await loadSnapshot(file);
      return;
    }
    try {
      const handle = await item.getAsFileSystemHandle();
      if (handle?.kind === "file") await connect(handle);
      else await loadSnapshot(file);
    } catch {
      await loadSnapshot(file);
    }
  });
}
