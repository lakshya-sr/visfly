// Canvas renderer for the same camera, terrain plane and aircraft as the WebGL view.
function createSoftwareRenderer(canvas, terrain, [nw, ne, , sw]) {
  const context = canvas.getContext("2d", { alpha: false });
  if (!context) throw new Error("This browser could not create a drawing surface for the replay.");
  const raster = document.createElement("canvas");
  const ratio = Math.min(1, 2048 / Math.max(terrain.naturalWidth, terrain.naturalHeight));
  raster.width = Math.max(1, Math.round(terrain.naturalWidth * ratio));
  raster.height = Math.max(1, Math.round(terrain.naturalHeight * ratio));
  const textureWidth = raster.width, textureHeight = raster.height;
  const texture = raster.getContext("2d", { alpha: false });
  texture.imageSmoothingQuality = "high";
  texture.drawImage(terrain, 0, 0, textureWidth, textureHeight);
  const texels = new Uint32Array(texture.getImageData(0, 0, textureWidth, textureHeight).data.buffer);
  const background = new Uint32Array(Uint8Array.of(19, 29, 40, 255).buffer)[0];

  let matrix, previousMatrix, ground, pixels;
  const triangles = [];

  function drawTerrain(width, height) {
    pixels.fill(background);
    const origin = transform(matrix, [...nw, 1]);
    const uAxis = transform(matrix, [...subtract(ne, nw), 0]);
    const vAxis = transform(matrix, [...subtract(sw, nw), 0]);
    // Invert the plane-to-screen homography to sample the map in perspective.
    const homogeneous = ([x, y, , w]) => [x, y, w];
    const u = homogeneous(uAxis), v = homogeneous(vAxis), o = homogeneous(origin);
    const uRow = cross(v, o), vRow = cross(o, u), wRow = cross(u, v);
    const determinant = dot(u, uRow);
    if (Math.abs(determinant) < 1e-12) return;
    const [du, dv, dw] = [uRow, vRow, wRow].map((row) => scale(row, 1 / determinant));
    const dx = 2 / width;
    for (let y = 0; y < height; y++) {
      const first = [dx / 2 - 1, 1 - (2 * y + 1) / height, 1];
      let su = dot(du, first), sv = dot(dv, first), inverseW = dot(dw, first);
      for (let x = 0; x < width; x++, su += du[0] * dx, sv += dv[0] * dx, inverseW += dw[0] * dx) {
        if (inverseW <= 0 || su < 0 || sv < 0 || su >= inverseW || sv >= inverseW) continue;
        const depth = origin[2] * inverseW + uAxis[2] * su + vAxis[2] * sv;
        if (depth < -1 || depth > 1) continue;
        const column = Math.min(textureWidth - 1, Math.floor(su / inverseW * textureWidth));
        const row = Math.min(textureHeight - 1, Math.floor(sv / inverseW * textureHeight));
        pixels[y * width + x] = texels[row * textureWidth + column];
      }
    }
  }

  function begin(width, height, nextMatrix) {
    matrix = nextMatrix;
    if (ground?.width !== width || ground?.height !== height) {
      ground = context.createImageData(width, height);
      pixels = new Uint32Array(ground.data.buffer);
      previousMatrix = null;
    }
    if (!previousMatrix?.every((value, i) => value === matrix[i])) {
      drawTerrain(width, height);
      previousMatrix = matrix;
    }
    context.putImageData(ground, 0, 0);
    triangles.length = 0;
  }

  function screen([x, y, , w]) {
    return [(x / w + 1) * canvas.width / 2, (1 - y / w) * canvas.height / 2];
  }

  const nearDistance = (point) => point[2] + point[3];
  function nearIntersection(a, b, aDistance, bDistance) {
    return add(a, scale(subtract(b, a), aDistance / (aDistance - bDistance)));
  }

  function draw(mesh, type, color, { model = identity, textured = false, start = 0, count = mesh.count } = {}) {
    if (textured || !count) return; // begin() already textured the ground.
    const paint = `rgb(${color.slice(0, 3).map((value) => Math.round(255 * value)).join(",")})`;
    const points = mesh.points.slice(start, start + count)
      .map((point) => transform(matrix, transform(model, [...point, 1])));
    if (type === "TRIANGLES") {
      for (let i = 0; i + 2 < points.length; i += 3) {
        const polygon = [];
        for (let edge = 0; edge < 3; edge++) {
          const a = points[i + edge], b = points[i + (edge + 1) % 3];
          const da = nearDistance(a), db = nearDistance(b);
          if (da >= 0) polygon.push(a);
          if ((da >= 0) !== (db >= 0)) polygon.push(nearIntersection(a, b, da, db));
        }
        if (polygon.length < 3) continue;
        const depth = polygon.reduce((total, point) => total + point[2] / point[3], 0) / polygon.length;
        triangles.push({ depth, paint, polygon });
      }
      return;
    }
    context.beginPath();
    if (type === "POINTS") {
      context.fillStyle = paint;
      for (const point of points) {
        if (nearDistance(point) < 0) continue;
        const [x, y] = screen(point);
        context.moveTo(x + 3, y);
        context.arc(x, y, 3, 0, 2 * Math.PI);
      }
      context.fill();
      return;
    }
    if (type === "LINE_LOOP") points.push(points[0]);
    for (let i = 1; i < points.length; i++) {
      const a = points[i - 1], b = points[i];
      const da = nearDistance(a), db = nearDistance(b);
      if (da < 0 && db < 0) continue;
      context.moveTo(...screen(da < 0 ? nearIntersection(a, b, da, db) : a));
      context.lineTo(...screen(db < 0 ? nearIntersection(a, b, da, db) : b));
    }
    context.strokeStyle = paint;
    context.lineWidth = 1.5;
    context.stroke();
  }

  function end() {
    for (const { paint, polygon } of triangles.sort((a, b) => b.depth - a.depth)) {
      context.fillStyle = paint;
      context.beginPath();
      context.moveTo(...screen(polygon[0]));
      for (const point of polygon.slice(1)) context.lineTo(...screen(point));
      context.closePath();
      context.fill();
    }
  }

  function fillGeometry(mesh, points) {
    mesh.points = points;
    mesh.count = points.length;
  }

  return { geometry: (points) => ({ points, count: points.length }), fillGeometry, draw, begin, end };
}
