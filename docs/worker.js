// Runs the eye model inside the viewer's own browser. The photo never leaves the device.
// Preprocessing mirrors preprocess.py and hybrid_data.py step by step.
importScripts("ort.wasm.min.js", "opencv.js");
ort.env.wasm.numThreads = 1;
const SIZE = 224;
let card, session, cvReady;

async function download(url, onProgress) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(url + " " + response.status);
  const reader = response.body.getReader(), parts = [];
  let size = 0;
  for (;;) {
    const {done, value} = await reader.read();
    if (done) break;
    parts.push(value); size += value.length; onProgress(size);
  }
  return new Uint8Array(await new Blob(parts).arrayBuffer());
}
const ready = (async () => {
  card = await (await fetch("card.json")).json();
  const got = {};
  const report = name => n => { got[name] = n; postMessage({progress: Math.min(99, Math.round(100 * Object.values(got).reduce((a, b) => a + b) / card.download_bytes))}); };
  const [model, wasm] = await Promise.all([download("model.bin", report("m")), download("ort-wasm-simd-threaded.wasm", report("w"))]);
  ort.env.wasm.wasmBinary = wasm;
  ort.env.wasm.wasmPaths = new URL(".", self.location.href).href;
  session = await ort.InferenceSession.create(model, {executionProviders: ["wasm"]});
  cvReady = cv instanceof Promise ? await cv : cv;
  if (!cvReady.Mat) await new Promise(r => cvReady.onRuntimeInitialized = r);
  postMessage({progress: 100});
})();
ready.catch(e => postMessage({fatal: String(e)}));

// Same result as Pillow's BILINEAR resize: a triangle filter that widens when shrinking
function pillowResize(src, w, h, size) {
  const pass = (data, inW, inH, out, horizontal) => {
    const n = horizontal ? inW : inH, scale = n / out, reach = Math.max(scale, 1);
    const result = new Uint8ClampedArray((horizontal ? out * inH : inW * out) * 3);
    for (let o = 0; o < out; o++) {
      const center = (o + .5) * scale, from = Math.max(0, Math.trunc(center - reach + .5)), to = Math.min(n, Math.trunc(center + reach + .5));
      const weights = []; let sum = 0;
      for (let i = from; i < to; i++) { const v = Math.max(0, 1 - Math.abs((i + .5 - center) / reach)); weights.push(v); sum += v; }
      const lines = horizontal ? inH : inW;
      for (let l = 0; l < lines; l++) for (let c = 0; c < 3; c++) {
        let v = 0;
        for (let k = 0; k < weights.length; k++) v += weights[k] * data[(horizontal ? l * inW + from + k : (from + k) * inW + l) * 3 + c];
        result[(horizontal ? l * out + o : o * inW + l) * 3 + c] = Math.floor(v / sum + .5);
      }
    }
    return result;
  };
  return pass(pass(src, w, h, size, true), size, h, size, false);
}

function views(rgba, w, h) {
  const cv = cvReady, keep = [], mat = m => (keep.push(m), m);
  try {
    const full = mat(cv.matFromImageData({data: rgba, width: w, height: h})), rgb = mat(new cv.Mat());
    cv.cvtColor(full, rgb, cv.COLOR_RGBA2RGB);
    const small = mat(new cv.Mat());
    cv.resize(rgb, small, new cv.Size(SIZE, SIZE), 0, 0, cv.INTER_AREA);
    if (!looksLikeFundus(small.data)) return null;

    // crop_black_borders + apply_clahe
    const gray = mat(new cv.Mat());
    cv.cvtColor(rgb, gray, cv.COLOR_RGB2GRAY);
    const g = gray.data; let top = h, bottom = -1, left = w, right = -1;
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (g[y * w + x] > 7) {
      if (y < top) top = y; if (y > bottom) bottom = y; if (x < left) left = x; if (x > right) right = x;
    }
    const crop = mat(rgb.roi(new cv.Rect(left, top, right - left + 1, bottom - top + 1))), resized = mat(new cv.Mat()), lab = mat(new cv.Mat());
    cv.resize(crop, resized, new cv.Size(SIZE, SIZE), 0, 0, cv.INTER_LINEAR);
    cv.cvtColor(resized, lab, cv.COLOR_RGB2Lab);
    const channels = mat(new cv.MatVector()); cv.split(lab, channels);
    const light = mat(channels.get(0)), better = mat(new cv.Mat()), clahe = mat(new cv.CLAHE(2.0, new cv.Size(8, 8)));
    clahe.apply(light, better); channels.set(0, better); cv.merge(channels, lab);
    const cnn = mat(new cv.Mat()); cv.cvtColor(lab, cnn, cv.COLOR_Lab2RGB);

    const big = card.resnet_size || SIZE, plain = mat(cv.matFromArray(big, big, cv.CV_8UC3, pillowResize(rgb.data, w, h, big)));
    return [cnn, plain].map(view => fourViews(cv, view, mat));
  } finally { keep.forEach(m => m.delete()); }
}
// Test-time augmentation: original, mirror, +10 and -10 degrees, as four (1, 3, size, size) tensors.
// They run one at a time, because all four together would need too much memory on phones.
function fourViews(cv, view, mat) {
  const size = view.rows, area = size * size;
  const mirror = mat(new cv.Mat()); cv.flip(view, mirror, 1);
  const turned = [10, -10].map(angle => {
    const m = mat(cv.getRotationMatrix2D(new cv.Point(size / 2, size / 2), angle, 1)), out = mat(new cv.Mat());
    cv.warpAffine(view, out, m, new cv.Size(size, size), cv.INTER_LINEAR, cv.BORDER_REFLECT_101, new cv.Scalar());
    return out;
  });
  return [view, mirror, ...turned].map(v => {
    const tensor = new Float32Array(3 * area);
    for (let i = 0; i < area; i++) for (let c = 0; c < 3; c++) tensor[c * area + i] = v.data[i * 3 + c] / 255;
    return new ort.Tensor("float32", tensor, [1, 3, size, size]);
  });
}
// Same rules as looks_like_fundus() in patient_report.py
function looksLikeFundus(d) {
  let lit = 0, r = 0, g = 0, b = 0, dark = 0, corner = 0;
  for (let y = 0; y < SIZE; y++) for (let x = 0; x < SIZE; x++) {
    const i = (y * SIZE + x) * 3, top = Math.max(d[i], d[i + 1], d[i + 2]);
    if (top > 20) { lit++; r += d[i]; g += d[i + 1]; b += d[i + 2]; }
    if ((y < 22 || y >= SIZE - 22) && (x < 22 || x >= SIZE - 22)) { corner++; if (top < 30) dark++; }
  }
  return lit / (SIZE * SIZE) >= .3 && r > 1.05 * g && r > 1.05 * b && dark / corner > .85;
}
const average = list => [0, 1, 2, 3, 4].map(g => list.reduce((sum, t) => sum + t.data[g], 0) / list.length);
const best = p => p.indexOf(Math.max(...p));

async function check(file) {
  let bitmap;
  try { bitmap = await createImageBitmap(file, {colorSpaceConversion: "none"}); } catch { throw "bad_file"; }
  const {width: w, height: h} = bitmap;
  if (w * h > 60e6) throw "too_big";
  if (Math.min(w, h) < 200) throw "not_eye";
  const context = new OffscreenCanvas(w, h).getContext("2d", {willReadFrequently: true});
  context.drawImage(bitmap, 0, 0); bitmap.close();
  await ready;
  const input = views(context.getImageData(0, 0, w, h).data, w, h);
  if (!input) throw "not_eye";
  const out = {hybrid: [], cnn: [], resnet: []};
  for (let i = 0; i < 4; i++) {
    const one = await session.run({cnn_view: input[0][i], resnet_view: input[1][i]});
    for (const k in out) out[k].push(one[k]);
  }
  const sharp = average(out.hybrid).map(p => Math.max(p, 1e-7) ** (1 / card.settings.temperature)), sum = sharp.reduce((a, b) => a + b);
  const probs = sharp.map(p => p / sum), stage = best(probs), referable = probs[2] + probs[3] + probs[4];
  return {probs, stage, referable, unclear: stage < 2 && referable >= card.settings.refer_probability,
    unsure: probs[stage] < card.settings.min_confidence, cnn: best(average(out.cnn)), resnet: best(average(out.resnet)), width: w, height: h, card};
}
onmessage = async e => {
  try { postMessage({result: await check(e.data)}); }
  catch (error) { postMessage({error: typeof error === "string" ? error : "failed", detail: String(error)}); }
};
