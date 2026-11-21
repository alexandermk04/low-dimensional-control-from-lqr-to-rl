// Camera environment (thesis Ch. 5, specs.md §6): a port of
// code/reinforcement_learning/pixel_render.py, used by actors/replay.js for the replays exported
// by tools/export_camera.py. Frames rendered here must match pixel_render.py
// for the same state; open the deck with ?check to verify against render_check.json.

const W = 96, H = 96, SPAN = 12, RADIUS = 2, SCALE = 8;
const REACH = Math.floor(RADIUS);
const STAMP = [];
for (let dr = -REACH; dr <= REACH; dr++) {
  for (let dc = -REACH; dc <= REACH; dc++) if (Math.hypot(dr, dc) <= RADIUS) STAMP.push([dr + REACH, dc + REACH]);
}
const ROW0 = roundHalfEven(H / 2) - REACH;

/** Python's round() and numpy's rint(): ties go to the even neighbour. */
export function roundHalfEven(x) {
  const f = Math.floor(x), d = x - f;
  if (d > 0.5) return f + 1;
  if (d < 0.5) return f;
  return f % 2 === 0 ? f : f + 1;
}

export const column = (x) => (x + SPAN) / (2 * SPAN) * W;
export const isVisible = (x) => Number.isFinite(x) && -RADIUS < column(x) && column(x) < W + RADIUS;

/** SceneRenderer.frame: a 96 × 96 binary frame of the dot at position x. */
export function frame(x) {
  const out = new Uint8Array(W * H);
  const col = column(x);
  if (!Number.isFinite(col)) return out;
  const c0 = roundHalfEven(col) - REACH;
  for (const [r, c] of STAMP) {
    const rr = ROW0 + r, cc = c0 + c;
    if (rr >= 0 && rr < H && cc >= 0 && cc < W) out[rr * W + cc] = 255;
  }
  return out;
}

function linspace(a, b, n) {
  if (n === 1) return [a];
  const step = (b - a) / (n - 1);
  const out = new Array(n);
  for (let i = 0; i < n; i++) out[i] = i * step + a;
  out[n - 1] = b;
  return out;
}

function drawLine(img, r0, c0, r1, c1, rgb) {
  if (![r0, c0, r1, c1].every(Number.isFinite)) return;
  const steps = Math.trunc(Math.max(Math.abs(r1 - r0), Math.abs(c1 - c0))) + 1;
  const rows = linspace(r0, r1, steps), cols = linspace(c0, c1, steps);
  const w = W * SCALE, h = H * SCALE;
  for (let i = 0; i < steps; i++) {
    const r = roundHalfEven(rows[i]), c = roundHalfEven(cols[i]);
    if (r >= 0 && r < h && c >= 0 && c < w) {
      const o = (r * w + c) * 3;
      img[o] = rgb[0]; img[o + 1] = rgb[1]; img[o + 2] = rgb[2];
    }
  }
}

/** SceneRenderer.rgb: the frame magnified 8×, thrust axes and a velocity line drawn in. */
export function rgb(x, velocity = 0, thrust = null, angles = null) {
  const w = W * SCALE, h = H * SCALE;
  const img = new Uint8Array(w * h * 3);
  const f = frame(x);
  for (let r = 0; r < h; r++) {
    for (let c = 0; c < w; c++) {
      const v = f[Math.floor(r / SCALE) * W + Math.floor(c / SCALE)];
      if (v) { const o = (r * w + c) * 3; img[o] = v; img[o + 1] = v; img[o + 2] = v; }
    }
  }
  const col = column(x) * SCALE, row = H / 2 * SCALE;
  if (thrust && angles) {
    const length = 5 * RADIUS * SCALE;
    for (let i = 0; i < thrust.length; i++) {
      const mag = Math.min(Math.abs(thrust[i]), 1);
      const colour = [Math.trunc(60 + 195 * mag), Math.trunc(60 * (1 - mag)), Math.trunc(60 * (1 - mag))];
      const dc = Math.cos(angles[i]) * length, dr = -Math.sin(angles[i]) * length;
      drawLine(img, row - dr, col - dc, row + dr, col + dc, colour);
    }
  }
  if (velocity !== 0) {
    const end = col + velocity / (2 * SPAN / W) * SCALE;
    drawLine(img, row, col, row, end, [40, 200, 90]);
  }
  return img;
}

export const decode = (b64, Type) => {
  const bin = atob(b64);
  const out = new Type(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = Type === Int8Array ? (bin.charCodeAt(i) << 24) >> 24 : bin.charCodeAt(i);
  return out;
};

/** Compare the port against reference frames of pixel_render.py; logs the result. */
export async function checkRender(base = "data/camera/") {
  const ref = await fetch(base + "render_check.json").then((r) => r.json());
  let framesOk = 0;
  for (const f of ref.frames) {
    const ours = frame(f.x);
    const pix = [];
    ours.forEach((v, idx) => { if (v) pix.push([Math.floor(idx / W), idx % W]); });
    const same = pix.length === f.pixels.length && pix.every((p, k) => p[0] === f.pixels[k][0] && p[1] === f.pixels[k][1]);
    const vis = isVisible(f.x) === f.visible;
    if (same && vis) framesOk++; else console.warn("[camera check] frame mismatch at x =", f.x);
  }
  let rgbOk = 0;
  for (const r of ref.rgb) {
    const img = rgb(r.x, r.v, r.thrust, ref.angles);
    let checksum = 0, sum = 0;
    for (let k = 0; k < img.length; k++) { checksum += img[k] * ((k % 9973) + 1); sum += img[k]; }
    if (checksum === r.checksum && sum === r.sum) rgbOk++;
    else console.warn("[camera check] rgb mismatch at x =", r.x, { checksum, expected: r.checksum, sum, expectedSum: r.sum });
  }
  const msg = `[camera check] frames ${framesOk}/${ref.frames.length}, rgb ${rgbOk}/${ref.rgb.length} identical to pixel_render.py`;
  console.log(msg);
  return { framesOk, rgbOk, total: [ref.frames.length, ref.rgb.length], msg };
}
