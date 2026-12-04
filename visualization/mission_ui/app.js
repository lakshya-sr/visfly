"use strict";

const byId = id => document.getElementById(id);
const map = byId("map");
const context = map.getContext("2d");
const terrain = new Image();
const colors = { plan: "#eef8ee", gps: "#79d4f7", nav: "#a1efc1", ekf: "#fac587" };
const copy = points => points.map(point => [...point]);
const format = (value, unit, digits = 0) => Number.isFinite(value) ? `${value.toFixed(digits)} ${unit}` : "—";

let planner, route = [], undo = [], selected = -1;
let view = { zoom: 1, x: 0, y: 0 };
let width = 1, height = 1;
let selectionVersion = 0;
let displayed = null, active = null, sending = false, run = null;
let track = [], offset = 0, frame = 0, time = 0, follow = true, playing = false, lastTime = null;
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

function mapFrame() {
  const scale = Math.min(width / terrain.naturalWidth, height / terrain.naturalHeight) * view.zoom;
  const w = terrain.naturalWidth * scale;
  const h = terrain.naturalHeight * scale;
  return [(width - w) / 2 + view.x, (height - h) / 2 + view.y, scale, w, h];
}

function toScreen([north, east]) {
  const { pixel_00_ne_m: [n0, e0], resolution_m_per_px: m, rotation_clockwise_deg: tilt = 0 } = planner.map;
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
  const { pixel_00_ne_m: [n0, e0], resolution_m_per_px: m, rotation_clockwise_deg: tilt = 0 } = planner.map;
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
  if (!planner || !terrain.complete || !terrain.naturalWidth) return;
  context.clearRect(0, 0, width, height);
  const [x, y, scale, w, h] = mapFrame();
  context.drawImage(terrain, x, y, w, h);
  context.save();
  context.beginPath();
  context.rect(x, y, w, h);
  context.clip();
  context.lineJoin = "round";
  line([planner.launch, ...route], colors.plan, [6, 5], 1.5);
  const visible = track.slice(0, frame + 1);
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

  const [lx, ly] = toScreen(planner.launch);
  context.fillStyle = "#132924";
  context.strokeStyle = colors.gps;
  context.lineWidth = 1.5;
  context.fillRect(lx - 5, ly - 5, 10, 10);
  context.strokeRect(lx - 5, ly - 5, 10, 10);

  const radius = (run?.request.capture_radius_m ?? planner.capture_radius_m) / planner.map.resolution_m_per_px * scale;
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
    const angle = (previous.heading_deg - (planner.map.rotation_clockwise_deg ?? 0)) * Math.PI / 180;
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
  byId("edit").hidden = !displayed;
  map.classList.toggle("readonly", !edit);
  const complete = !!run && run.state !== "running" && track.length > 1;
  byId("orbit-tab").disabled = !complete;
  byId("follow").hidden = !displayed || run?.state !== "running" || follow;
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
  const orbitFrame = byId("orbit-frame");
  byId("workspace").hidden = orbit;
  byId("orbit-workspace").hidden = !orbit;
  document.body.classList.toggle("viewing-orbit", orbit);
  if (orbit) {
    pause();
    const url = `/api/runs/${displayed}/replay?embedded=1`;
    if (orbitFrame.getAttribute("src") !== url) orbitFrame.src = url;
    return;
  }
  const orbitSeek = orbitFrame.hasAttribute("src") ? orbitFrame.contentDocument?.getElementById("seek") : null;
  if (orbitSeek?.dataset.synchronized && track.length) {
    const orbitTime = orbitSeek.valueAsNumber;
    const next = track.findIndex(sample => sample.flight_s > orbitTime);
    frame = next < 0 ? track.length - 1 : Math.max(0, next - 1);
    follow = false;
    showTelemetry();
  }
  if (orbitFrame.hasAttribute("src")) orbitFrame.removeAttribute("src");
  byId("map-tab").setAttribute("aria-pressed", String(!camera));
  byId("camera-tab").setAttribute("aria-pressed", String(camera));
  byId("camera-view").hidden = !camera;
  document.querySelectorAll("#map, .map-overlay, .zoom, .attribution, .legend").forEach(
    element => { element.hidden = camera; });
  if (camera) showCamera(track[frame] ?? preflightCamera);
  else draw();
}

byId("orbit-frame").addEventListener("load", event => {
  const orbitFrame = event.currentTarget;
  const document = orbitFrame.contentDocument;
  const seek = document?.getElementById("seek");
  if (!seek) return;
  const started = performance.now();
  function sync() {
    if (sceneTab !== "orbit" || orbitFrame.contentDocument !== document) return;
    if (document.getElementById("clock")?.textContent.includes(" / ")) {
      seek.value = track[frame]?.flight_s ?? 0;
      seek.dispatchEvent(new Event("input"));
      seek.dataset.synchronized = "true";
    } else if (performance.now() - started < 5000) {
      requestAnimationFrame(sync);
    }
  }
  sync();
});

function showCamera(sample) {
  const image = byId("camera-image");
  const message = byId("camera-message");
  const readout = byId("camera-readout");
  const capture = sample?.camera;
  if (!planner?.camera_feed || !capture || !displayed) {
    image.onload = image.onerror = null;
    image.removeAttribute("src");
    image.hidden = readout.hidden = true;
    message.hidden = false;
    message.textContent = !planner?.camera_feed ? "Restart Mission Control to enable the camera feed." :
      !displayed ? "Start a simulation to see the onboard camera." :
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
  const sample = track[frame];
  byId("clock").textContent = format(sample?.flight_s ?? 0, "s", 1);
  byId("height").textContent = format(sample?.clearance_m, "m");
  byId("airspeed").textContent = format(sample?.airspeed_mps, "m/s", 1);
  byId("bank").textContent = Number.isFinite(sample?.bank_deg) ? `${sample.bank_deg.toFixed(0)}°` : "—";
  byId("progress").textContent = sample ? `${sample.waypoint} / ${route.length}` : "—";
  byId("fix-age").textContent = format(sample?.pose_age_s, "s", 1);
  byId("source").textContent = sample?.external_nav && sample.gps_fix < 3 ? "ExternalNav" : sample?.gps_fix >= 3 ? "GPS" : "—";
  byId("seek").max = Math.max(0, track.length - 1);
  byId("seek").value = frame;
  byId("seek").disabled = track.length < 2;
  byId("play").disabled = track.length < 2;
  if (sceneTab === "camera") showCamera(sample ?? preflightCamera);
  else draw();
}

function status() {
  const summary = run?.summary;
  const phase = run?.state;
  const model = run?.request.aircraft_model ?? planner?.aircraft_model ?? "c172p";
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
  showTelemetry();
}

function pause() {
  playing = false;
  lastTime = null;
  byId("play").textContent = "Play";
}

function animation(now) {
  if (!playing) return;
  if (lastTime !== null) time += (now - lastTime) / 1000 * Number(byId("speed").value);
  lastTime = now;
  while (frame + 1 < track.length && track[frame + 1].flight_s <= time) frame++;
  showTelemetry();
  if (frame + 1 >= track.length) pause();
  else requestAnimationFrame(animation);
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
    byId("exposure").value = run.request.shutter_ms ?? run.summary?.shutter_exposure_ms ?? planner.shutter_ms ?? 0;
    routeList();
  }
  const airborne = payload.track.filter(sample => sample.flight_s !== null);
  const preflight = payload.track.findLast(sample => sample.flight_s === null && sample.camera);
  if (preflight) preflightCamera = preflight;
  track.push(...airborne);
  if (follow) frame = Math.max(0, track.length - 1);
  if (run.state === "running") active = id;
  else if (active === id) active = null;
  status();
}

async function openRun(id) {
  selectionVersion++;
  displayed = id;
  run = null;
  track = [];
  preflightCamera = null;
  offset = 0;
  frame = 0;
  follow = true;
  selected = -1;
  pause();
  showTab(sceneTab);
  routeList();
  try { await poll(id); await refreshHistory(); } catch (failure) { error(failure.message); }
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
  if (!planner || !terrain.naturalWidth || ![0, 1, 2].includes(event.button)) return;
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
byId("edit").onclick = () => {
  selectionVersion++;
  displayed = run = null;
  track = [];
  preflightCamera = null;
  frame = 0;
  undo = [];
  byId("preset").value = "custom";
  error();
  pause();
  window.history.replaceState(null, "", "/");
  showTab("map");
  routeList();
  status();
  refreshHistory().catch(failure => error(failure.message));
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
byId("seek").oninput = event => {
  pause();
  follow = false;
  frame = Number(event.target.value);
  time = track[frame].flight_s;
  showTelemetry();
  updateControls();
};
byId("play").onclick = () => {
  if (playing) { pause(); return; }
  if (track.length < 2) return;
  follow = false;
  if (frame >= track.length - 1) frame = 0;
  time = track[frame].flight_s;
  playing = true;
  byId("play").textContent = "Pause";
  updateControls();
  requestAnimationFrame(animation);
};
byId("follow").onclick = () => {
  pause();
  follow = true;
  frame = Math.max(0, track.length - 1);
  updateControls();
  showTelemetry();
};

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
  try {
    planner = await api("/api/planner");
    const defaultRoute = planner.default_route ?? "left";
    route = copy(planner.presets[defaultRoute]);
    byId("preset").value = defaultRoute;
    byId("duration").value = planner.duration_s ?? 75;
    byId("exposure").value = planner.shutter_ms ?? 0;
    const providers = { esri: "Esri", google: "Google" };
    const provider = providers[planner.map.provider];
    if (provider) byId("reference-imagery").options[0].textContent = `Camera map (${provider})`;
    for (const provider of planner.reference_providers ?? []) {
      byId("reference-imagery").add(new Option(providers[provider], provider));
    }
    const imageReady = new Promise((resolve, reject) => { terrain.onload = resolve; terrain.onerror = reject; });
    terrain.src = "/map.png";
    await imageReady;
    byId("attribution").textContent = [`${planner.map.resolution_m_per_px} m/px`, planner.map.attribution]
      .filter(Boolean).join(" · ");
    document.querySelector(".map-overlay span").style.transform =
      `rotate(${-(planner.map.rotation_clockwise_deg ?? 0)}deg)`;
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
    routeList();
    status();
    await refreshHistory();
    const params = new URLSearchParams(window.location.search);
    const runId = params.get("run");
    const requestedView = params.get("view");
    if (requestedView === "camera") showTab("camera");
    if (runId && /^[a-f0-9]{12}$/.test(runId)) await openRun(runId);
    else if (active) await openRun(active);
    if (requestedView === "orbit") showTab("orbit");
    tick();
  } catch (failure) { error(failure.message || "Unable to load the map."); }
}
init();
