// Runs both networks off the main thread, so the camera view stays smooth.
const ORT = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';
importScripts(ORT + 'ort.wasm.min.js');
ort.env.wasm.wasmPaths = ORT;
ort.env.wasm.numThreads = 1;   // more threads need headers GitHub Pages can't send

const STRIDE = 4;              // the finder's grid: one cell per 4 pixels
const CW = 112, CH = 160;      // the matcher's card size
let finder, matcher, index, ids, cards, dim;
const seen = new Map();        // track number -> running total of its vectors

async function load() {
  const files = ['finder.onnx', 'matcher.onnx', 'index.bin', 'ids.bin', 'cards.json'];
  const got = files.map(() => 0);
  const bodies = await Promise.all(files.map(async (name, i) => {
    const response = await fetch('data/' + name);
    if (!response.ok) throw new Error(`${name}: ${response.status}`);
    const reader = response.body.getReader(), parts = [];
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      parts.push(value);
      got[i] += value.length;
      postMessage({ type: 'loading', megabytes: got.reduce((a, b) => a + b) / 1e6 });
    }
    return new Uint8Array(await new Blob(parts).arrayBuffer());
  }));
  cards = JSON.parse(new TextDecoder().decode(bodies[4]));
  index = new Int8Array(bodies[2].buffer);
  ids = bodies[3];
  dim = index.length / cards.name.length;
  finder = await ort.InferenceSession.create(bodies[0], { executionProviders: ['wasm'] });
  matcher = await ort.InferenceSession.create(bodies[1], { executionProviders: ['wasm'] });
  return { cards: cards.name.length };
}

// ---------- Finding cards ----------

async function find({ pixels, width, height }) {
  const n = width * height, input = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    input[i] = pixels[i * 4] / 255;
    input[n + i] = pixels[i * 4 + 1] / 255;
    input[2 * n + i] = pixels[i * 4 + 2] / 255;
  }
  const out = (await finder.run({ image: new ort.Tensor('float32', input, [1, 3, height, width]) })).cards.data;
  const w = width / STRIDE, h = height / STRIDE, m = w * h, found = [];
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const i = y * w + x, s = out[i];
    if (s < -0.85) continue;   // 0.3 as a probability
    let peak = true;
    for (let dy = -1; dy <= 1 && peak; dy++) for (let dx = -1; dx <= 1; dx++) {
      const a = x + dx, b = y + dy;
      if (a >= 0 && b >= 0 && a < w && b < h && out[b * w + a] > s) { peak = false; break; }
    }
    if (!peak) continue;
    const corners = [], turn = [];
    for (let k = 0; k < 4; k++) {
      corners.push([(x + 0.5) * STRIDE + out[(1 + 2 * k) * m + i], (y + 0.5) * STRIDE + out[(2 + 2 * k) * m + i]]);
      turn.push(out[(9 + k) * m + i]);
    }
    const top = Math.max(...turn), sum = turn.reduce((t, v) => t + Math.exp(v - top), 0);
    found.push({ score: 1 / (1 + Math.exp(-s)), corners, turn: turn.map(v => v - top - Math.log(sum)) });
  }
  found.sort((a, b) => b.score - a.score);
  const kept = [];
  for (const f of found) {
    f.x = f.corners.reduce((t, c) => t + c[0], 0) / 4;
    f.y = f.corners.reduce((t, c) => t + c[1], 0) / 4;
    f.size = Math.sqrt(area(f.corners));
    if (f.size > 6 && kept.every(k => Math.hypot(k.x - f.x, k.y - f.y) > 0.3 * Math.min(k.size, f.size))) kept.push(f);
  }
  return { found: kept };
}

function area(p) {
  let a = 0;
  for (let i = 0; i < 4; i++) a += p[i][0] * p[(i + 1) % 4][1] - p[(i + 1) % 4][0] * p[i][1];
  return Math.abs(a) / 2;
}

// ---------- Naming a card ----------

// Matrix taking the unit square to the four corners.
function homography([[x0, y0], [x1, y1], [x2, y2], [x3, y3]]) {
  const dx1 = x1 - x2, dx2 = x3 - x2, sx = x0 - x1 + x2 - x3;
  const dy1 = y1 - y2, dy2 = y3 - y2, sy = y0 - y1 + y2 - y3;
  const d = dx1 * dy2 - dx2 * dy1, g = (sx * dy2 - dx2 * sy) / d, h = (dx1 * sy - sx * dy1) / d;
  return [x1 - x0 + g * x1, x3 - x0 + h * x3, x0, y1 - y0 + g * y1, y3 - y0 + h * y3, y0, g, h];
}

function flatten({ pixels, width, height }, corners, out, offset) {
  const m = homography(corners), n = CW * CH;
  for (let y = 0; y < CH; y++) for (let x = 0; x < CW; x++) {
    let r = 0, g = 0, b = 0;
    for (let s = 0; s < 4; s++) {   // four samples per pixel, for a smooth result
      const u = (x + 0.25 + 0.5 * (s & 1)) / CW, v = (y + 0.25 + 0.5 * (s >> 1)) / CH;
      const z = m[6] * u + m[7] * v + 1;
      const px = Math.min(width - 1.001, Math.max(0, (m[0] * u + m[1] * v + m[2]) / z - 0.5));
      const py = Math.min(height - 1.001, Math.max(0, (m[3] * u + m[4] * v + m[5]) / z - 0.5));
      const ix = px | 0, iy = py | 0, fx = px - ix, fy = py - iy, i = (iy * width + ix) * 4, j = i + width * 4;
      const a = (1 - fx) * (1 - fy), c = fx * (1 - fy), d = (1 - fx) * fy, e = fx * fy;
      r += pixels[i] * a + pixels[i + 4] * c + pixels[j] * d + pixels[j + 4] * e;
      g += pixels[i + 1] * a + pixels[i + 5] * c + pixels[j + 1] * d + pixels[j + 5] * e;
      b += pixels[i + 2] * a + pixels[i + 6] * c + pixels[j + 2] * d + pixels[j + 6] * e;
    }
    const o = offset + y * CW + x;
    out[o] = r / 1020;
    out[o + n] = g / 1020;
    out[o + 2 * n] = b / 1020;
  }
}

// The best card, and the best score of any card with a different name.
function lookUp(vector) {
  const best = new Map();
  let floor = -1;
  for (let c = 0, i = 0; c < cards.name.length; c++) {
    let s = 0;
    for (let k = 0; k < dim; k++) s += vector[k] * index[i++];
    s /= 127;
    if (s <= floor) continue;
    const name = cards.name[c], old = best.get(name);
    if (!old || s > old.score) best.set(name, { score: s, card: c });
    if (best.size > 8) {
      let low = null;
      for (const [k, v] of best) if (!low || v.score < low[1].score) low = [k, v];
      best.delete(low[0]);
      floor = low[1].score;
    }
  }
  return [...best.values()].sort((a, b) => b.score - a.score);
}

const unit = v => {
  const n = Math.hypot(...v) || 1;
  return v.map(x => x / n);
};

async function match({ track, crop, ways }) {
  const input = new Float32Array(ways.length * 3 * CW * CH);
  ways.forEach(({ corners }, i) => flatten(crop, corners, input, i * 3 * CW * CH));
  const out = (await matcher.run({ card: new ort.Tensor('float32', input, [ways.length, 3, CH, CW]) })).vector.data;
  // Each way up has its own running total. Keep the most convincing.
  const totals = seen.get(track) ?? [0, 1, 2, 3].map(() => new Array(dim).fill(0));
  let result = null;
  ways.forEach(({ way }, i) => {
    const total = totals[way];
    for (let k = 0; k < dim; k++) total[k] = total[k] * 0.85 + out[i * dim + k];
    const list = lookUp(unit(total));
    if (!result || list[0].score > result.score) {
      const c = list[0].card;
      result = {
        score: list[0].score, margin: list[0].score - list[1].score, name: cards.names[cards.name[c]],
        id: [...ids.subarray(c * 16, c * 16 + 16)].map(b => b.toString(16).padStart(2, '0')).join('')
          .replace(/^(.{8})(.{4})(.{4})(.{4})/, '$1-$2-$3-$4-'),
        back: cards.back.includes(c),
      };
    }
  });
  seen.set(track, totals);
  return result;
}

const jobs = { load, find, match, forget: ({ track }) => { seen.delete(track); } };

onmessage = async ({ data }) => {
  try {
    postMessage({ job: data.job, result: await jobs[data.type](data) });
  } catch (e) {
    postMessage({ job: data.job, error: String(e?.message ?? e) });
  }
};
