"use strict";

const byId = id => document.getElementById(id);
const map = byId("map");
const context = map.getContext("2d");
let terrain = new Image(), mapMetadata = null, mapLaunch = null;
const colors = { plan: "#eef8ee", gps: "#79d4f7", nav: "#a1efc1", ekf: "#fac587" };
const copy = points => points.map(point => [...point]);
const format = (value, unit, digits = 0) => Number.isFinite(value) ? `${value.toFixed(digits)} ${unit}` : "—";

let planner, route = [], undo = [], selected = -1;
let view = { zoom: 1, x: 0, y: 0 };
let width = 1, height = 1;
let selectionVersion = 0;
let displayed = null, active = null, sending = false, run = null;
let track = [], offset = 0;
const playback = createPlayback();
const frameIndex = () => sampleIndexAt(track, playback.state.time, sample => sample.flight_s);
const orbitFrame = byId("orbit-frame");
orbitFrame.visflyPlayback = playback;
let sceneTab = "map";
let preflightCamera = null;
let gesture = null;
let lastHistoryPoll = 0;

async function api(url, body) {
  const options = body === undefined ? {} :
    { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  const response = await fetch(url, options);
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error || `Request failed (${response.status})`);
  return payload;
}

function error(message = "") {
  byId("error").textContent = message;
  byId("error").hidden = !message;
}

async function loadMap(metadata, launch, url, revision = selectionVersion) {
  if (url !== terrain.getAttribute("src") || !terrain.naturalWidth) {
    const image = new Image();
    await new Promise((resolve, reject) => {
      image.onload = resolve;
      image.onerror = () => reject(new Error("Unable to load the terrain image."));
      image.src = url;
    });
    if (revision !== selectionVersion) return;
    terrain = image;
    view = { zoom: 1, x: 0, y: 0 };
  }
  mapMetadata = metadata;
  mapLaunch = launch;
  byId("attribution").textContent = [`${metadata.resolution_m_per_px} m/px`, metadata.attribution].filter(Boolean).join(" · ");
  document.querySelector(".map-overlay span").style.transform = `rotate(${-(metadata.rotation_clockwise_deg ?? 0)}deg)`;
  draw();
}

function canReuseRoute() {
  const current = planner?.map.geographic_origin;
  const recorded = mapMetadata?.geographic_origin;
  return current && recorded && ["datum", "latitude_deg", "longitude_deg", "ellipsoid_height_m"]
    .every(key => current[key] === recorded[key]);
}

function mapFrame() {
  const scale = Math.min(width / terrain.naturalWidth, height / terrain.naturalHeight) * view.zoom;
  const w = terrain.naturalWidth * scale;
  const h = terrain.naturalHeight * scale;
  return [(width - w) / 2 + view.x, (height - h) / 2 + view.y, scale, w, h];
}

function toScreen([north, east]) {
  const { pixel_00_ne_m: [n0, e0], resolution_m_per_px: m, rotation_clockwise_deg: tilt = 0 } = mapMetadata;
  const angle = tilt * Math.PI / 180;
  const dn = (north - n0) / m, de = (east - e0) / m;
  const col = -Math.sin(angle) * dn + Math.cos(angle) * de;
  const row = -Math.cos(angle) * dn - Math.sin(angle) * de;
  const [x, y, scale] = mapFrame();
  return [x + (col + 0.5) * scale, y + (row + 0.5) * scale];
}

function toWorld(x, y) {
  const [left, top, scale, w, h] = mapFrame();
  if (x < left || y < top || x >= left + w || y >= top + h) return null;
  const { pixel_00_ne_m: [n0, e0], resolution_m_per_px: m, rotation_clockwise_deg: tilt = 0 } = mapMetadata;
  const col = (x - left) / scale - 0.5, row = (y - top) / scale - 0.5;
  const angle = tilt * Math.PI / 180;
  return [n0 - m * (Math.sin(angle) * col + Math.cos(angle) * row),
    e0 + m * (Math.cos(angle) * col - Math.sin(angle) * row)].map(value => Math.round(value * 10) / 10);
}

function line(points, color, dash, widthPx) {
  if (points.length < 2) return;
  context.beginPath();
  context.moveTo(...toScreen(points[0]));
  for (const point of points.slice(1)) context.lineTo(...toScreen(point));
  context.strokeStyle = "#0b1d19aa";
  context.lineWidth = widthPx + 3;
  context.setLineDash([]);
  context.stroke();
  context.strokeStyle = color;
  context.lineWidth = widthPx;
  context.setLineDash(dash);
  context.stroke();
  context.setLineDash([]);
}

function draw() {
  context.clearRect(0, 0, width, height);
  if (!mapMetadata || !terrain.complete || !terrain.naturalWidth) return;
  const [x, y, scale, w, h] = mapFrame();
  context.drawImage(terrain, x, y, w, h);
  context.save();
  context.beginPath();
  context.rect(x, y, w, h);
  context.clip();
  context.lineJoin = "round";
  line(mapLaunch ? [mapLaunch, ...route] : route, colors.plan, [6, 5], 1.5);
  const visible = track.slice(0, frameIndex() + 1);
  let previous, segment = [], usingNav = false, estimates = [];
  for (const sample of visible) {
    const nav = sample.external_nav && sample.gps_fix < 3;
    if (segment.length && nav !== usingNav) {
      line(segment, usingNav ? colors.nav : colors.gps, [], 3);
      segment = [previous.ne];
    }
    usingNav = nav;
    segment.push(sample.ne);
    previous = sample;
    if (sample.estimate_ne) estimates.push(sample.estimate_ne);
    else {
      line(estimates, colors.ekf, [4, 4], 1.25);
      estimates = [];
    }
  }
  line(segment, usingNav ? colors.nav : colors.gps, [], 3);
  line(estimates, colors.ekf, [4, 4], 1.25);

  if (mapLaunch) {
    const [lx, ly] = toScreen(mapLaunch);
    context.fillStyle = "#132924";
    context.strokeStyle = colors.gps;
    context.lineWidth = 1.5;
    context.fillRect(lx - 5, ly - 5, 10, 10);
    context.strokeRect(lx - 5, ly - 5, 10, 10);
  }

  const radius = (run?.request.capture_radius_m ?? planner?.capture_radius_m ?? 0) / mapMetadata.resolution_m_per_px * scale;
  route.forEach((point, index) => {
    const [px, py] = toScreen(point);
    const highlight = index === selected || (previous && index === previous.waypoint);
    const reached = previous && index < previous.waypoint;
    const color = highlight ? colors.ekf : reached ? colors.nav : "#eaf7ef";
    context.beginPath();
    context.arc(px, py, radius, 0, 2 * Math.PI);
    context.fillStyle = "#a1efc11b";
    context.fill();
    context.strokeStyle = color;
    context.lineWidth = 1;
    context.setLineDash([3, 3]);
    context.stroke();
    context.setLineDash([]);
    context.beginPath();
    context.arc(px, py, 11, 0, 2 * Math.PI);
    context.fillStyle = color;
    context.fill();
    context.strokeStyle = "#132819";
    context.lineWidth = 2;
    context.stroke();
    context.fillStyle = "#10251c";
    context.textAlign = "center";
    context.textBaseline = "middle";
    context.font = "700 11px system-ui";
    context.fillText(index + 1, px, py);
  });
  if (previous) {
    const [px, py] = toScreen(previous.ne);
    const angle = (previous.heading_deg - (mapMetadata.rotation_clockwise_deg ?? 0)) * Math.PI / 180;
    context.translate(px, py);
    context.rotate(angle);
    context.beginPath();
    context.moveTo(0, -15);
    context.lineTo(10, 10);
    context.lineTo(0, 5);
    context.lineTo(-10, 10);
    context.closePath();
    context.fillStyle = usingNav ? colors.nav : colors.gps;
    context.fill();
    context.lineWidth = 2;
    context.strokeStyle = "#0c2119";
    context.stroke();
  }
  context.restore();
}

function editable() { return !displayed && !sending && !!planner; }

function updateControls() {
  const edit = editable();
  byId("new-flight").disabled = !planner || sending || !!active;
  byId("start").disabled = !edit || !route.length || !!active;
  byId("stop").hidden = !active;
  byId("preset").disabled = !edit;
  byId("undo").disabled = !edit || !undo.length;
  byId("clear").disabled = !edit || !route.length;
  byId("add").disabled = !edit || route.length >= 24;
  byId("duration").disabled = !edit;
  byId("navigation-source").disabled = !edit;
  byId("reference-imagery").disabled = !edit || byId("navigation-source").value === "gps";
  byId("exposure").disabled = !edit;
  byId("edit").hidden = !displayed || !canReuseRoute();
  map.classList.toggle("readonly", !edit);
  const complete = !!run && run.state !== "running" && track.length > 1;
  byId("orbit-tab").disabled = !complete;
  updateFollow();
}

function updateFollow() {
  byId("follow").hidden = !displayed || run?.state !== "running" || playback.state.following;
}

function routeList() {
  const list = byId("waypoints");
  list.replaceChildren();
  byId("count").textContent = String(route.length);
  route.forEach((point, index) => {
    const item = document.createElement("li");
    const number = document.createElement("span");
    number.className = "waypoint-number";
    number.classList.toggle("selected", selected === index);
    number.textContent = index + 1;
    item.append(number);
    point.forEach((value, axis) => {
      const label = document.createElement("label");
      label.className = "coord";
      label.textContent = axis === 0 ? "N" : "E";
      const input = document.createElement("input");
      input.type = "number";
      input.step = "0.1";
      input.value = value;
      input.disabled = !editable();
      input.setAttribute("aria-label", `Waypoint ${index + 1} ${axis === 0 ? "north" : "east"} (m)`);
      input.addEventListener("focus", () => { selected = index; draw(); });
      input.addEventListener("change", () => {
        const next = copy(route);
        if (!Number.isFinite(input.valueAsNumber)) {
          input.value = route[index][axis];
          return;
        }
        next[index][axis] = input.valueAsNumber;
        const screen = toScreen(next[index]);
        if (!toWorld(...screen)) {
          input.value = route[index][axis];
          error("That waypoint is outside the available terrain.");
          return;
        }
        changeRoute(next, index);
        const moved = list.children[index]?.querySelectorAll("input")[axis];
        if (moved && document.activeElement === document.body) moved.focus();
      });
      label.append(input);
      item.append(label);
    });
    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "remove";
    remove.textContent = "×";
    remove.disabled = !editable();
    remove.setAttribute("aria-label", `Remove waypoint ${index + 1}`);
    remove.addEventListener("click", () => changeRoute(route.filter((_, i) => i !== index)));
    item.append(remove);
    list.append(item);
  });
  updateControls();
}

function changeRoute(next, mark = -1, preset = "custom") {
  undo.push(copy(route));
  route = copy(next);
  selected = mark;
  byId("preset").value = preset;
  error();
  routeList();
  draw();
}

function zoom(multiplier, x = width / 2, y = height / 2) {
  const fitScale = mapFrame()[2] / view.zoom;
  const maxZoom = Number.isFinite(fitScale) && fitScale > 0 ? Math.max(7, 1 / fitScale) : 7;
  const next = Math.min(maxZoom, Math.max(1, view.zoom * multiplier));
  const factor = next / view.zoom;
  view.x = (view.x + width / 2 - x) * factor + x - width / 2;
  view.y = (view.y + height / 2 - y) * factor + y - height / 2;
  view.zoom = next;
  if (next === 1) view = { zoom: 1, x: 0, y: 0 };
  draw();
}

function showTab(tab) {
  if (tab === "orbit" && byId("orbit-tab").disabled) tab = "map";
  sceneTab = tab;
  const orbit = tab === "orbit";
  const camera = tab === "camera";
  if (displayed) window.history.replaceState(null, "", `/?run=${displayed}${tab === "map" ? "" : `&view=${tab}`}`);
  const missionVisible = document.querySelector('[data-page="mission"]').getAttribute("aria-pressed") === "true";
  byId("workspace").hidden = orbit || !missionVisible;
  byId("orbit-workspace").hidden = !orbit || !missionVisible;
  document.body.classList.toggle("viewing-orbit", orbit && missionVisible);
  const orbitURL = orbit ? `/api/runs/${displayed}/replay?embedded=1` : null;
  if (orbitFrame.getAttribute("src") !== orbitURL) {
    orbitFrame.releasePlayback?.();
    delete orbitFrame.releasePlayback;
    if (orbitURL) orbitFrame.src = orbitURL;
    else orbitFrame.removeAttribute("src");
  }
  if (orbit) return;
  byId("map-tab").setAttribute("aria-pressed", String(!camera));
  byId("camera-tab").setAttribute("aria-pressed", String(camera));
  byId("camera-view").hidden = !camera;
  document.querySelectorAll("#map, .map-overlay, .zoom, .attribution, .legend").forEach(
    element => { element.hidden = camera; });
  showTelemetry();
}

function showCamera(sample) {
  const image = byId("camera-image");
  const message = byId("camera-message");
  const readout = byId("camera-readout");
  const capture = sample?.camera;
  if (!capture || !displayed) {
    image.onload = image.onerror = null;
    image.removeAttribute("src");
    image.hidden = readout.hidden = true;
    message.hidden = false;
    message.textContent = !displayed ? "Start a simulation to see the onboard camera." :
      !run || run.state === "running" ? "Waiting for the first camera frame." :
      "This run has no recorded camera frame at this time.";
    return;
  }
  const url = `/api/runs/${displayed}/camera/${capture.tick}.jpg`;
  if (image.getAttribute("src") === url) return;
  image.onload = () => {
    byId("camera-time").textContent = sample.flight_s === null ? "Preflight" :
      format(sample.flight_s - (sample.t - capture.t), "s", 2);
    byId("camera-coverage-row").hidden = !!capture.reconstructed;
    byId("camera-reconstructed").hidden = !capture.reconstructed;
    if (!capture.reconstructed) {
      const shown = format(100 * capture.coverage, "%", 0);
      byId("camera-coverage").textContent = capture.status === "valid" ? shown :
        `${shown} · ${capture.status.replaceAll("_", " ")}`;
    }
    image.hidden = readout.hidden = false;
    message.hidden = true;
  };
  image.onerror = () => {
    image.hidden = readout.hidden = true;
    message.hidden = false;
    message.textContent = "The recorded camera frame could not be loaded.";
  };
  image.src = url;
}

function showTelemetry() {
  const sample = track[frameIndex()];
  byId("clock").textContent = format(playback.state.time, "s", 1);
  byId("height").textContent = format(sample?.clearance_m, "m");
  byId("airspeed").textContent = format(sample?.airspeed_mps, "m/s", 1);
  byId("bank").textContent = Number.isFinite(sample?.bank_deg) ? `${sample.bank_deg.toFixed(0)}°` : "—";
  byId("progress").textContent = sample ? `${sample.waypoint} / ${route.length}` : "—";
  byId("fix-age").textContent = format(sample?.pose_age_s, "s", 1);
  byId("source").textContent = sample?.external_nav && sample.gps_fix < 3 ? "ExternalNav" : sample?.gps_fix >= 3 ? "GPS" : "—";
  if (sceneTab === "camera") showCamera(sample ?? preflightCamera);
  if (sceneTab === "map") draw();
}

function status(renderTelemetry = true) {
  const summary = run?.summary;
  const phase = run?.state;
  const model = run?.request.aircraft_model ?? planner?.aircraft_model ?? "";
  byId("aircraft-model").textContent = ({ Rascal: "Rascal 110", c172p: "C172P" })[model] ?? model ?? "";
  byId("title").textContent = displayed ? "Flight details" : "Plan a flight";
  byId("instruction").textContent = displayed ? "Use the timeline to inspect the flight." :
    "Click the map to add a waypoint. Drag a pin to move it.";
  byId("viewer-label").textContent = !displayed ? "Route planning" :
    phase === "running" ? (track.length ? "Live flight" : "Initializing GPS and EKF") : "Recorded flight";
  let message = active ? "A flight is running" : "Ready to plan";
  if (displayed) {
    message = { running: track.length ? "Simulation running" : "Initializing ArduPlane",
      complete: "Route complete", incomplete: "Time limit reached", "safety stop": "Stopped by flight envelope",
      failed: "Simulation failed", cancelled: "Simulation stopped" }[phase] ?? "Starting simulation";
    if (phase === "safety stop") message += ` · ${summary.stop_reason}`;
    if (summary && run.request.source === "vision" && !summary.vision_handoff_ok) message += " · vision handoff unconfirmed";
    if (run?.message) message += ` · ${run.message.replace(/^ERROR /, "")}`;
  }
  byId("status").textContent = message;
  byId("result-details").hidden = !summary;
  if (summary) {
    byId("result-captures").textContent = `${summary.truth_captures.length} / ${route.length} waypoints confirmed by JSBSim`;
    byId("result-clearance").textContent = `Minimum clearance ${format(summary.minimum_clearance_m, "m", 1)}`;
    const vision = summary.vision_evaluation;
    byId("result-vision").hidden = !vision;
    if (vision) {
      byId("result-fixes").textContent = `${vision.timely_fixes} / ${vision.capture_slots}`;
      byId("result-error").textContent = format(vision.horizontal_rmse_m, "m", 2);
      byId("result-gap").textContent = format(vision.longest_fix_gap_s, "s", 2);
      byId("result-worker").textContent = format(vision.worker_p95_ms, "ms", 0);
    }
    byId("summary").href = `/api/runs/${displayed}/summary`;
  }
  updateControls();
  if (renderTelemetry) showTelemetry();
}

async function poll(id) {
  const revision = selectionVersion;
  const cursor = offset;
  const payload = await api(`/api/runs/${id}/track?offset=${cursor}`);
  if (displayed !== id || cursor !== offset || revision !== selectionVersion) return;
  const first = run === null;
  run = payload.run;
  offset = payload.offset;
  if (first) {
    route = copy(run.request.waypoints_ne_m);
    byId("duration").value = run.request.duration_s;
    byId("navigation-source").value = run.request.measure_vision ? "gps-measure" : run.request.source;
    byId("reference-imagery").value = run.request.reference_imagery ?? "";
    byId("exposure").value = run.request.shutter_ms ?? run.summary?.shutter_exposure_ms ?? planner?.shutter_ms ?? 0;
    routeList();
  }
  const airborne = payload.track.filter(sample => sample.flight_s !== null);
  const preflight = payload.track.findLast(sample => sample.flight_s === null && sample.camera);
  if (preflight) preflightCamera = preflight;
  track.push(...airborne);
  if (run.state === "running") active = id;
  else if (active === id) active = null;
  status(!playback.setBounds(track[0]?.flight_s ?? 0, track.at(-1)?.flight_s ?? 0));
}

async function openRun(id) {
  const revision = ++selectionVersion;
  displayed = id;
  run = null;
  track = [];
  preflightCamera = null;
  offset = 0;
  selected = -1;
  gesture = null;
  mapMetadata = null;
  error();
  playback.reset(true);
  showTab(sceneTab);
  routeList();
  try {
    await poll(id);
    if (revision !== selectionVersion) return;
    const recording = await api(`/api/runs/${id}/map`);
    if (revision !== selectionVersion) return;
    await loadMap(recording.map, recording.launch ?? track[0]?.ne, recording.url, revision);
    await refreshHistory();
  } catch (failure) {
    if (revision === selectionVersion) error(failure.message);
  }
}

async function refreshHistory() {
  const runs = await api("/api/runs");
  active = runs.find(item => item.state === "running")?.id ?? null;
  const list = byId("history");
  const signature = JSON.stringify([displayed, ...runs.map(item => [item.id, item.state])]);
  if (list.dataset.signature !== signature) {
    list.dataset.signature = signature;
    list.replaceChildren();
    if (!runs.length) {
      const item = document.createElement("li");
      item.textContent = "Flights appear here when started.";
      list.append(item);
    }
    for (const item of runs) {
      const row = document.createElement("li");
      const button = document.createElement("button");
      const tag = document.createElement("span");
      const mode = item.request.measure_vision ? "GPS + vision" : item.request.source === "gps" ? "GPS" : "Vision";
      button.textContent = `${mode} · ${item.id.slice(0, 6)}`;
      tag.textContent = item.state;
      button.append(tag);
      button.setAttribute("aria-current", String(item.id === displayed));
      button.addEventListener("click", () => openRun(item.id));
      row.append(button);
      list.append(row);
    }
  }
  updateControls();
}

map.addEventListener("pointerdown", event => {
  if (!mapMetadata || !terrain.naturalWidth || ![0, 1, 2].includes(event.button)) return;
  const rect = map.getBoundingClientRect();
  const x = event.clientX - rect.left, y = event.clientY - rect.top;
  const pin = editable() && event.button === 0 && !event.shiftKey ?
    route.findIndex(point => { const [px, py] = toScreen(point); return Math.hypot(x - px, y - py) < 15; }) : -1;
  gesture = { x, y, view: [view.x, view.y], pin, id: event.pointerId,
    panning: !editable() || event.shiftKey || event.button !== 0, before: copy(route), moved: false };
  map.setPointerCapture(event.pointerId);
});
map.addEventListener("pointermove", event => {
  if (!gesture || gesture.id !== event.pointerId) return;
  const rect = map.getBoundingClientRect();
  const x = event.clientX - rect.left, y = event.clientY - rect.top;
  if (Math.hypot(x - gesture.x, y - gesture.y) > 4) gesture.moved = true;
  if (gesture.pin >= 0 && gesture.moved) {
    const point = toWorld(x, y);
    if (point) route[gesture.pin] = point;
    selected = gesture.pin;
  } else if (gesture.panning && gesture.moved) {
    view.x = gesture.view[0] + x - gesture.x;
    view.y = gesture.view[1] + y - gesture.y;
  }
  if (gesture.moved) map.classList.add("dragging");
  draw();
});
function finishPointer(event) {
  if (!gesture || gesture.id !== event.pointerId) return;
  const { x, y, pin, moved, panning, before } = gesture;
  gesture = null;
  map.classList.remove("dragging");
  if (event.type === "pointercancel") {
    route = before;
  } else if (pin >= 0 && moved) {
    undo.push(before);
    byId("preset").value = "custom";
    error();
  } else if (!panning && !moved && pin < 0 && route.length < 24 && editable()) {
    const point = toWorld(x, y);
    if (point) changeRoute([...route, point], route.length);
    return;
  }
  if (pin >= 0) selected = pin;
  routeList();
  draw();
}
map.addEventListener("pointerup", finishPointer);
map.addEventListener("pointercancel", finishPointer);
map.addEventListener("contextmenu", event => event.preventDefault());
map.addEventListener("wheel", event => {
  event.preventDefault();
  const rect = map.getBoundingClientRect();
  zoom(event.deltaY < 0 ? 1.17 : 1 / 1.17, event.clientX - rect.left, event.clientY - rect.top);
}, { passive: false });

byId("zoom-in").onclick = () => zoom(1.3);
byId("zoom-out").onclick = () => zoom(1 / 1.3);
byId("fit").onclick = () => { view = { zoom: 1, x: 0, y: 0 }; draw(); };
byId("map-tab").onclick = () => showTab("map");
byId("camera-tab").onclick = () => showTab("camera");
byId("orbit-tab").onclick = () => {
  showTab("orbit");
  byId("orbit-map").focus();
};
byId("orbit-map").onclick = () => { showTab("map"); byId("map-tab").focus(); };
byId("orbit-camera").onclick = () => { showTab("camera"); byId("camera-tab").focus(); };
byId("preset").onchange = event => changeRoute(planner.presets[event.target.value] ?? [], -1, event.target.value);
byId("navigation-source").onchange = updateControls;
byId("clear").onclick = () => changeRoute([]);
byId("undo").onclick = () => {
  if (!undo.length) return;
  route = undo.pop();
  selected = -1;
  byId("preset").value = "custom";
  routeList();
  draw();
};
byId("add").onclick = () => {
  changeRoute([...route, [0, 0]], route.length);
  byId("waypoints").lastElementChild?.querySelector("input")?.focus();
};
function usePlannerDefaults() {
  const preset = planner.default_route ?? "left";
  route = copy(planner.presets[preset] ?? []);
  byId("preset").value = preset;
  byId("navigation-source").value = "vision";
  byId("reference-imagery").value = "";
  byId("duration").value = planner.duration_s ?? 75;
  byId("exposure").value = planner.shutter_ms ?? 0;
}

async function returnToPlanner() {
  const revision = ++selectionVersion;
  displayed = run = null;
  track = [];
  offset = 0;
  preflightCamera = null;
  undo = [];
  selected = -1;
  gesture = null;
  mapMetadata = null;
  map.classList.remove("dragging");
  error();
  playback.reset();
  window.history.replaceState(null, "", "/");
  showTab("map");
  try { await loadMap(planner.map, planner.launch, "/map.png", revision); }
  catch (failure) { if (revision === selectionVersion) error(failure.message); }
  if (revision !== selectionVersion) return;
  routeList();
  status();
  byId("preset").focus();
  refreshHistory().catch(failure => error(failure.message));
}

byId("new-flight").onclick = () => {
  if (byId("new-flight").disabled) return;
  usePlannerDefaults();
  return returnToPlanner();
};
byId("edit").onclick = () => {
  if (!canReuseRoute()) return;
  byId("preset").value = "custom";
  returnToPlanner();
};
byId("run-form").onsubmit = async event => {
  event.preventDefault();
  if (!editable() || active) return;
  sending = true;
  error();
  updateControls();
  try {
    const source = byId("navigation-source").value;
    const result = await api("/api/runs", { waypoints_ne_m: route, duration_s: byId("duration").valueAsNumber,
      source: source === "vision" ? "vision" : "gps", measure_vision: source === "gps-measure",
      reference_imagery: source === "gps" ? null : byId("reference-imagery").value || null,
      shutter_ms: byId("exposure").valueAsNumber });
    active = result.id;
    await openRun(result.id);
  } catch (failure) { error(failure.message); }
  finally { sending = false; updateControls(); }
};
byId("stop").onclick = async () => {
  if (!active) return;
  try { await api(`/api/runs/${active}/stop`, {}); } catch (failure) { error(failure.message); }
};
bindPlayback(playback, { play: byId("play"), seek: byId("seek"), speed: byId("speed"), follow: byId("follow") }, () => {
  showTelemetry();
  updateFollow();
});

async function tick() {
  const watchingLive = displayed && (run === null || run.state === "running");
  try {
    if (watchingLive) await poll(displayed);
    if (performance.now() - lastHistoryPoll >= 800) {
      await refreshHistory();
      lastHistoryPoll = performance.now();
    }
  } catch (failure) { error(failure.message); }
  window.setTimeout(tick, watchingLive ? 180 : 850);
}

async function init() {
  new ResizeObserver(() => {
    if (!map.clientWidth || !map.clientHeight) return;
    width = map.clientWidth;
    height = map.clientHeight;
    const pixelRatio = Math.min(2, window.devicePixelRatio || 1);
    map.width = Math.round(width * pixelRatio);
    map.height = Math.round(height * pixelRatio);
    context.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
    draw();
  }).observe(map);
  try {
    planner = await api("/api/planner");
    usePlannerDefaults();
    for (const option of byId("preset").options) {
      option.disabled = option.value !== "custom" && !planner.presets[option.value];
    }
    const providers = { esri: "Esri", google: "Google" };
    const provider = providers[planner.map.provider];
    if (provider) byId("reference-imagery").options[0].textContent = `Camera map (${provider})`;
    for (const provider of planner.reference_providers ?? []) {
      byId("reference-imagery").add(new Option(providers[provider], provider));
    }
    await loadMap(planner.map, planner.launch, "/map.png");
    routeList();
    status();
  } catch (failure) { error(failure.message || "Unable to load the map."); }
  try {
    await refreshHistory();
    const params = new URLSearchParams(window.location.search);
    const runId = params.get("run");
    const requestedView = params.get("view");
    if (requestedView === "camera") showTab("camera");
    if (runId && /^[a-f0-9]{12}$/.test(runId)) await openRun(runId);
    else if (active) await openRun(active);
    if (requestedView === "orbit") showTab("orbit");
  } catch (failure) { error(failure.message); }
  tick();
}
init();
