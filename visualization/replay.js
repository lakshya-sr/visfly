"use strict";

const byId = (id) => document.getElementById(id);
const add = (a, b) => a.map((value, i) => value + b[i]);
const subtract = (a, b) => a.map((value, i) => value - b[i]);
const scale = (a, factor) => a.map((value) => value * factor);
const dot = (a, b) => a.reduce((total, value, i) => total + value * b[i], 0);
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const unit = (a) => scale(a, 1 / Math.hypot(...a));

const identity = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
const gold = [1, 0.75, 0.40, 1];
const cyan = [0.25, 0.88, 0.99, 1];
const white = [0.86, 0.89, 0.91, 1];
const slate = [0.31, 0.43, 0.51, 1];

function transform(matrix, point) {
  return [0, 1, 2, 3].map((i) =>
    matrix[i] * point[0] + matrix[i + 4] * point[1] + matrix[i + 8] * point[2] + matrix[i + 12] * point[3]);
}

function cameraMatrix(eye, center, up, aspect, far, orthographicSize, zoom = 1, pan = [0, 0]) {
  const forward = unit(subtract(center, eye));
  const right = unit(cross(forward, up));
  const vertical = cross(right, forward);
  const view = [
    right[0], vertical[0], -forward[0], 0,
    right[1], vertical[1], -forward[1], 0,
    right[2], vertical[2], -forward[2], 0,
    -dot(right, eye), -dot(vertical, eye), dot(forward, eye), 1,
  ];
  const near = 1;
  const range = near - far;
  const focal = zoom / Math.tan(Math.PI / 9);
  const projection = orthographicSize
    ? [
        zoom / (orthographicSize * aspect), 0, 0, 0,
        0, zoom / orthographicSize, 0, 0,
        0, 0, 2 / range, 0,
        0, 0, (far + near) / range, 1,
      ]
    : [
        focal / aspect, 0, 0, 0,
        0, focal, 0, 0,
        0, 0, (far + near) / range, -1,
        0, 0, 2 * far * near / range, 0,
      ];
  const matrix = [];
  for (let offset = 0; offset < 16; offset += 4) {
    const [x, y, z, w] = transform(projection, view.slice(offset, offset + 4));
    // Clip-space translation keeps a drag aligned to the pointer at any depth.
    matrix.push(x + pan[0] * w, y + pan[1] * w, z, w);
  }
  return new Float32Array(matrix);
}

function tiltedCamera(eye, center, angle, azimuth = 0) {
  const [east, north, up] = subtract(eye, center);
  const horizontal = Math.hypot(east, north);
  const heading = (horizontal > 1e-8 ? Math.atan2(north, east) : -Math.PI / 2) + azimuth;
  const bearing = [Math.cos(heading), Math.sin(heading)];
  const elevation = angle ?? Math.atan2(up, horizontal) * 180 / Math.PI;
  const radians = elevation * Math.PI / 180;
  const sine = Math.sin(radians);
  const cosine = Math.cos(radians);
  const distance = Math.hypot(horizontal, up);
  return {
    eye: add(center, scale([bearing[0] * cosine, bearing[1] * cosine, sine], distance)),
    up: [-bearing[0] * sine, -bearing[1] * sine, cosine],
    elevation,
  };
}

function shaderProgram(gl) {
  const sources = [
    [gl.VERTEX_SHADER, `
      attribute vec3 aPosition;
      attribute vec2 aUV;
      varying vec2 vUV;
      uniform mat4 uViewProjection;
      uniform mat4 uModel;
      void main() {
        vUV = aUV;
        gl_Position = uViewProjection * uModel * vec4(aPosition, 1.0);
        gl_PointSize = 6.0;
      }`],
    [gl.FRAGMENT_SHADER, `
      precision mediump float;
      varying vec2 vUV;
      uniform vec4 uColor;
      uniform sampler2D uTexture;
      uniform bool uTextured;
      void main() {
        gl_FragColor = uTextured ? texture2D(uTexture, vUV) * uColor : uColor;
      }`],
  ];
  const program = gl.createProgram();
  for (const [kind, source] of sources) {
    const shader = gl.createShader(kind);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
      throw new Error(gl.getShaderInfoLog(shader));
    }
    gl.attachShader(program, shader);
  }
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    throw new Error(gl.getProgramInfoLog(program));
  }
  return program;
}

function createWebGLRenderer(gl, terrain) {
  const program = shaderProgram(gl);
  gl.useProgram(program);

  const locations = {};
  for (const uniform of ["uViewProjection", "uModel", "uTexture", "uTextured", "uColor"]) {
    locations[uniform] = gl.getUniformLocation(program, uniform);
  }
  const positionLocation = gl.getAttribLocation(program, "aPosition");
  const uvLocation = gl.getAttribLocation(program, "aUV");
  gl.enableVertexAttribArray(positionLocation);
  gl.enableVertexAttribArray(uvLocation);
  gl.enable(gl.DEPTH_TEST);
  gl.clearColor(0.074, 0.115, 0.155, 1);

  function fillGeometry(mesh, points, uv, dynamic) {
    const vertices = points.flatMap((position, i) => [...position, ...(uv[i] || [0, 0])]);
    gl.bindBuffer(gl.ARRAY_BUFFER, mesh.buffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(vertices), dynamic ? gl.DYNAMIC_DRAW : gl.STATIC_DRAW);
    mesh.count = points.length;
  }

  function geometry(points, uv = []) {
    const mesh = { buffer: gl.createBuffer() };
    fillGeometry(mesh, points, uv, false);
    return mesh;
  }

  function draw(mesh, type, color, { model = identity, textured = false, start = 0, count = mesh.count } = {}) {
    gl.bindBuffer(gl.ARRAY_BUFFER, mesh.buffer);
    gl.vertexAttribPointer(positionLocation, 3, gl.FLOAT, false, 20, 0);
    gl.vertexAttribPointer(uvLocation, 2, gl.FLOAT, false, 20, 12);
    gl.uniformMatrix4fv(locations.uModel, false, model);
    gl.uniform4fv(locations.uColor, color);
    gl.uniform1i(locations.uTextured, textured ? 1 : 0);
    gl.drawArrays(gl[type], start, count);
  }

  const texture = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, texture);
  const textureLimit = gl.getParameter(gl.MAX_TEXTURE_SIZE);
  let textureImage = terrain;
  const rasterSize = Math.max(terrain.naturalWidth, terrain.naturalHeight);
  if (rasterSize > textureLimit) {
    const scale = textureLimit / rasterSize;
    textureImage = document.createElement("canvas");
    textureImage.width = Math.max(1, Math.round(terrain.naturalWidth * scale));
    textureImage.height = Math.max(1, Math.round(terrain.naturalHeight * scale));
    const context = textureImage.getContext("2d");
    context.imageSmoothingQuality = "high";
    context.drawImage(terrain, 0, 0, textureImage.width, textureImage.height);
  }
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, textureImage);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  if (gl.getError() !== gl.NO_ERROR) {
    throw new Error("The terrain could not be loaded as a WebGL texture.");
  }
  gl.uniform1i(locations.uTexture, 0);
  function begin(width, height, matrix) {
    gl.viewport(0, 0, width, height);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.uniformMatrix4fv(locations.uViewProjection, false, matrix);
  }

  return { geometry, fillGeometry, draw, begin, dispose: (mesh) => gl.deleteBuffer(mesh.buffer) };
}

function aircraftParts() {
  // An original high-wing model in forward/right/down body axes, in metres.
  const nose = [3.9, 0, 0.02];
  const tail = [-3.8, 0, -0.16];
  const cabin = [[1.1, 0, -0.7], [1.1, 0.63, 0], [1.1, 0, 0.59], [1.1, -0.63, 0]];
  const rear = cabin.map(([x, y, z]) => [x - 2.45, 0.85 * y, 0.85 * z]);
  const parts = [];
  const triangles = (a, b, c, d) => [a, b, c, a, c, d];
  for (let index = 0; index < 4; index++) {
    const next = (index + 1) % 4;
    parts.push([index === 1 || index === 2 ? slate : white,
      [nose, cabin[index], cabin[next], ...triangles(cabin[index], rear[index], rear[next], cabin[next]),
       rear[index], tail, rear[next]]]);
  }
  for (const side of [-1, 1]) {
    parts.push([white, triangles([1.17, 0, -0.65], [0.68, side * 5.45, -0.43],
      [-0.5, side * 5.45, -0.43], [-0.84, 0, -0.65])]);
    parts.push([gold, triangles([0.68, side * 5.45, -0.44], [0.76, side * 4.56, -0.46],
      [-0.57, side * 4.56, -0.46], [-0.5, side * 5.45, -0.44])]);
    parts.push([white, triangles([-2.5, 0, -0.11], [-2.95, side * 2.1, -0.16],
      [-3.55, side * 2.1, -0.16], [-3.8, 0, -0.11])]);
  }
  parts.push([gold, [[-2.22, 0, -0.16], [-3.37, 0, -1.68], [-3.83, 0, -0.16]]]);
  return parts;
}

function latestIndex(samples, time) {
  let low = 0;
  let high = samples.length;
  while (low < high) {
    const middle = (low + high) >> 1;
    if (samples[middle][0] <= time) low = middle + 1;
    else high = middle;
  }
  return low - 1;
}

async function startReplay() {
  const data = JSON.parse(byId("replay-data").textContent);
  const live = data.live === true;
  const flight = data.flight || [];
  // The mesh starts at C172 scale. Keep the same display enlargement for the RC model.
  const aircraftScale = data.aircraft_model === "Rascal" ? 3 * (9.17 * 0.3048) / 10.9 : 3;
  let route = data.route;
  const nav = route?.samples || [];
  let canvas = byId("canvas");
  const terrain = byId("terrain");
  await terrain.decode();

  let renderer;
  try {
    const gl = canvas.getContext("webgl", { alpha: false, antialias: true });
    if (gl) renderer = createWebGLRenderer(gl, terrain);
  } catch (error) {
    console.warn("Visfly WebGL setup failed, using the software renderer.", error);
    const replacement = canvas.cloneNode(false);
    canvas.replaceWith(replacement);
    canvas = replacement;
  }
  byId("scene").dataset.renderer = renderer ? "webgl" : "software";
  const { geometry, fillGeometry, draw, begin, end, dispose } =
    renderer ?? createSoftwareRenderer(canvas, terrain, data.terrain);

  const groundHeight = data.terrain[0][2];
  const [nw, ne, se, sw] = data.terrain;
  const ground = geometry([nw, ne, se, nw, se, sw], [[0, 0], [1, 0], [1, 1], [0, 0], [1, 1], [0, 1]]);
  const airframe = aircraftParts().map(([color, points]) => [color, geometry(points)]);
  const truthTrail = geometry([]);
  const navTrail = geometry([]);
  const ranges = [];
  let waypoints = [];

  function updateTrails() {
    fillGeometry(truthTrail, flight.map((sample) => sample[1]), [], live);
    fillGeometry(navTrail, nav.map((sample) => sample[1] || [0, 0, 0]), [], live);
    ranges.length = 0;
    // Separate strips at unavailable estimates so the trace cannot bridge a gap.
    for (let i = 0; i < nav.length; i++) {
      if (!nav[i][1]) continue;
      const last = ranges.at(-1);
      if (last && last[1] === i) last[1]++;
      else ranges.push([i, i + 1]);
    }
  }

  function updateWaypoints() {
    for (const waypoint of waypoints) {
      waypoint.marker.remove();
      dispose?.(waypoint.mesh);
    }
    waypoints = (route?.waypoints || []).map((point, index) => {
      const center = add(point, [0, 0, 2]);
      const perimeter = Array.from({ length: 64 }, (_, i) => {
        const angle = 2 * Math.PI * i / 64;
        return add(center, [route.radius * Math.cos(angle), route.radius * Math.sin(angle), 0]);
      });
      const marker = document.createElement("span");
      marker.className = "marker";
      marker.textContent = String(index + 1);
      byId("scene").append(marker);
      return { center, mesh: geometry(perimeter), marker };
    });
    for (const id of ["waypoint-row", "fix-row", "fused-row"]) byId(id).hidden = !route;
  }

  let firstTime = 0;
  let lastTime = 0;
  let sceneCenter, sceneSpan, far;

  function updateBounds() {
    const points = [...flight.map((sample) => sample[1]), ...(route?.waypoints || [])];
    const low = [...(points[0] || nw)];
    const high = [...low];
    for (const point of (points.length ? points : data.terrain)) {
      point.forEach((value, i) => {
        low[i] = Math.min(low[i], value);
        high[i] = Math.max(high[i], value);
      });
    }
    sceneCenter = scale(add(low, high), 0.5);
    sceneSpan = Math.max(200, ...subtract(high, low));
    far = Math.max(5000, 4 * sceneSpan, 4 * Math.hypot(...subtract(nw, se)));
  }

  const seek = byId("seek");
  const play = byId("play");
  const speed = byId("speed");
  const followLatest = byId("follow-latest");
  const tiltInput = byId("tilt");
  const tiltValue = byId("tilt-value");
  const panButton = byId("pan-mode");

  function updateTimeline() {
    firstTime = flight[0]?.[0] ?? 0;
    lastTime = flight.at(-1)?.[0] ?? 0;
    seek.min = String(firstTime);
    seek.max = String(lastTime);
    play.disabled = seek.disabled = speed.disabled = firstTime === lastTime;
    followLatest.disabled = !flight.length;
  }

  updateTimeline();
  byId("run").textContent = data.run || "";
  byId("credit").textContent = data.attribution;
  byId("live-controls").hidden = !live;
  followLatest.hidden = !live;
  if (live) {
    document.title = "Visfly · Live 3D Flight";
    document.querySelector("h1").lastChild.textContent = "Live 3D flight";
  }
  updateWaypoints();
  updateTrails();
  updateBounds();

  let view = "overview";
  let time = firstTime;
  let following = live;
  let playing = false;
  let lastFrame = null;
  let animationId;
  let zoom = 1;
  let pan = [0, 0];
  let tilt = null;
  let orbitAzimuth = 0;
  let currentElevation;
  let panMode = false;

  function render() {
    const pixelRatio = Math.min(window.devicePixelRatio || 1, 2);
    const density = renderer ? pixelRatio : Math.min(pixelRatio, 1000 / Math.max(canvas.clientWidth, canvas.clientHeight, 1));
    const width = Math.max(1, Math.round(canvas.clientWidth * density));
    const height = Math.max(1, Math.round(canvas.clientHeight * density));
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    const aspect = width / height;
    const tick = latestIndex(flight, time);
    const [currentTime, center, axes] = flight[tick] || [time, sceneCenter, null];
    const next = flight[tick + 1];
    const position = next
      ? add(center, scale(subtract(next[1], center), (time - currentTime) / (next[0] - currentTime)))
      : center;
    let eye;
    let target = sceneCenter;
    let orthographicSize;
    if (view === "top") {
      eye = add(sceneCenter, [0, 0, far / 4]);
      orthographicSize = sceneSpan * 0.62 * Math.max(1, 1 / aspect);
    } else if (view === "chase" && axes) {
      const [heading, right] = axes;
      eye = add(add(add(position, scale(heading, -95)), scale(right, 25)), [0, 0, 49]);
      target = add(add(position, scale(heading, 35)), [0, 0, -26]);
    } else {
      const offset = scale([-0.58, -0.95, 1.06], sceneSpan * Math.max(1, 1 / aspect));
      eye = add(sceneCenter, offset);
    }
    const camera = tiltedCamera(eye, target, tilt, orbitAzimuth);
    const matrix = cameraMatrix(camera.eye, target, camera.up, aspect, far, orthographicSize, zoom, pan);
    currentElevation = camera.elevation;
    const angle = String(Math.round(currentElevation));
    tiltInput.value = angle;
    tiltValue.textContent = angle + "°";
    begin(width, height, matrix);
    draw(ground, "TRIANGLES", [0.89, 0.92, 0.95, 1], { textured: true });

    const navIndex = latestIndex(nav, time);
    const update = nav[navIndex];
    for (const [index, waypoint] of waypoints.entries()) {
      const target = update ? update[3] : 0;
      const state = index === target ? "active" : index < target ? "reached" : "next";
      const color = state === "active" ? gold : state === "reached" ? cyan : white;
      draw(waypoint.mesh, "LINE_LOOP", color);
      const [x, y, , w] = transform(matrix, [...waypoint.center, 1]);
      waypoint.marker.hidden = w <= 0 || Math.abs(x) > w || Math.abs(y) > w;
      waypoint.marker.style.left = String(50 + 50 * x / w) + "%";
      waypoint.marker.style.top = String(50 - 50 * y / w) + "%";
      waypoint.marker.dataset.state = state;
    }

    if (byId("truth").checked) draw(truthTrail, "LINE_STRIP", gold, { count: tick + 1 });
    if (byId("fused").checked) {
      for (const [start, end] of ranges) {
        if (start > navIndex) break;
        draw(navTrail, "LINE_STRIP", cyan, { start, count: Math.min(end, navIndex + 1) - start });
      }
      if (update?.[1]) draw(navTrail, "POINTS", cyan, { start: navIndex, count: 1 });
    }

    if (axes) {
      const model = new Float32Array([...scale(axes[0], aircraftScale), 0, ...scale(axes[1], aircraftScale), 0,
        ...scale(axes[2], aircraftScale), 0, ...position, 1]);
      for (const [color, mesh] of airframe) draw(mesh, "TRIANGLES", color, { model });
    }
    end?.();

    byId("height").textContent = axes ? (position[2] - groundHeight).toFixed(1) + " m" : "—";
    if (route) {
      const target = update?.[3] || 0;
      byId("waypoint").textContent = target === waypoints.length ? "Complete" : "Waypoint " + (target + 1) + " / " + waypoints.length;
      const status = update?.[2] || "awaiting vision";
      const fix = byId("fix");
      const age = update?.[4];
      fix.dataset.withheld = String(status === "withheld");
      fix.textContent = status.replaceAll("_", " ") + (age == null ? "" : " · " + age.toFixed(2) + " s old");
    }
    followLatest.setAttribute("aria-pressed", String(following));
    play.textContent = playing ? "Pause" : time === lastTime && firstTime < lastTime ? "Replay" : "Play";
    seek.value = String(time);
    byId("clock").textContent = axes ? time.toFixed(2) + " / " + lastTime.toFixed(2) + " s" : "—";
  }

  function animate(wallTime) {
    if (!playing) return;
    if (lastFrame !== null) {
      time = Math.min(lastTime, time + (wallTime - lastFrame) * Number(speed.value) / 1000);
    }
    lastFrame = wallTime;
    if (time < lastTime) animationId = requestAnimationFrame(animate);
    else playing = false;
    render();
  }

  function pause() {
    playing = false;
    cancelAnimationFrame(animationId);
  }

  play.addEventListener("click", () => {
    following = false;
    if (playing) pause();
    else {
      playing = true;
      if (time === lastTime) time = firstTime;
      lastFrame = null;
      animationId = requestAnimationFrame(animate);
    }
    render();
  });
  seek.addEventListener("input", () => {
    pause();
    following = false;
    time = Number(seek.value);
    render();
  });
  followLatest.addEventListener("click", () => {
    pause();
    following = true;
    time = lastTime;
    render();
  });

  function resetCamera() {
    zoom = 1;
    pan = [0, 0];
    tilt = null;
    orbitAzimuth = 0;
    render();
  }

  for (const button of document.querySelectorAll("[data-view]")) {
    button.addEventListener("click", () => {
      document.querySelector('[data-view][aria-pressed="true"]').setAttribute("aria-pressed", "false");
      button.setAttribute("aria-pressed", "true");
      view = button.dataset.view;
      resetCamera();
    });
  }
  byId("reset-view").addEventListener("click", resetCamera);
  panButton.addEventListener("click", () => {
    panMode = !panMode;
    panButton.setAttribute("aria-pressed", String(panMode));
    byId("camera-hint").textContent = panMode ? "Drag to pan · Scroll to zoom" : "Drag to orbit · Shift-drag to pan";
  });
  tiltInput.addEventListener("input", () => {
    tilt = Number(tiltInput.value);
    render();
  });
  function changeZoom(factor) {
    zoom = Math.max(0.25, Math.min(8, zoom * factor));
    render();
  }
  byId("zoom-in").addEventListener("click", () => changeZoom(1.25));
  byId("zoom-out").addEventListener("click", () => changeZoom(0.8));
  canvas.addEventListener("wheel", (event) => {
    event.preventDefault();
    const delta = event.deltaY * ([1, 12, 100][event.deltaMode] || 1);
    changeZoom(Math.exp(-delta / 500));
  }, { passive: false });

  let drag;
  canvas.addEventListener("pointerdown", (event) => {
    if (drag || event.button < 0 || event.button > 2) return;
    event.preventDefault();
    drag = { id: event.pointerId, x: event.clientX, y: event.clientY,
      pan: panMode || event.shiftKey || event.button !== 0 };
    canvas.setPointerCapture(event.pointerId);
    canvas.classList.add("dragging");
  });
  canvas.addEventListener("pointermove", (event) => {
    if (drag?.id !== event.pointerId) return;
    const dx = event.clientX - drag.x;
    const dy = event.clientY - drag.y;
    if (drag.pan) {
      pan[0] += 2 * dx / canvas.clientWidth;
      pan[1] -= 2 * dy / canvas.clientHeight;
    } else {
      const degreesPerPixel = 180 / Math.min(canvas.clientWidth, canvas.clientHeight);
      orbitAzimuth = (orbitAzimuth - dx * degreesPerPixel * Math.PI / 180) % (2 * Math.PI);
      if (dy !== 0) {
        tilt = Math.max(Number(tiltInput.min), Math.min(Number(tiltInput.max), currentElevation + dy * degreesPerPixel));
      }
    }
    drag.x = event.clientX;
    drag.y = event.clientY;
    render();
  });
  function finishDrag(event) {
    if (drag?.id !== event.pointerId) return;
    drag = null;
    canvas.classList.remove("dragging");
  }
  for (const event of ["pointerup", "pointercancel", "lostpointercapture"]) {
    canvas.addEventListener(event, finishDrag);
  }
  canvas.addEventListener("contextmenu", (event) => event.preventDefault());
  for (const id of ["truth", "fused"]) byId(id).addEventListener("change", render);
  if (live) {
    installLiveFeed(data.terrain_id, {
      header(record, name) {
        pause();
        following = true;
        route = record.route;
        byId("run").textContent = name;
        flight.length = nav.length = 0;
        time = 0;
        updateTimeline();
        updateWaypoints();
        updateTrails();
        updateBounds();
        render();
      },
      frames(records) {
        for (const { pose, navigation } of records) {
          flight.push(pose);
          if (navigation && (!nav.length || navigation[0] > nav.at(-1)[0])) nav.push(navigation);
        }
        // Keep recent trails in memory. The full feed remains on disk.
        const limit = 1600;
        if (flight.length > limit) flight.splice(0, flight.length - limit);
        if (nav.length > limit) nav.splice(0, nav.length - limit);
        updateTimeline();
        time = following ? lastTime : Math.max(time, firstTime);
        updateTrails();
        updateBounds();
        render();
      },
    });
  }
  new ResizeObserver(render).observe(canvas);
  render();
}

startReplay().catch((error) => {
  const message = byId("error");
  message.textContent = error.message;
  message.hidden = false;
  for (const control of document.querySelectorAll("button, input, select")) control.disabled = true;
});
