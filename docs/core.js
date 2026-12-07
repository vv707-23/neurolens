/* Neurolens core maths – no dependencies, runs in the browser and in Node (for tests). */
(function (root) {
  // Single source of truth for heat-map colours (legend is built from this too).
  const COLORMAP = [[0, [18, 24, 89]], [0.25, [31, 143, 168]], [0.5, [95, 191, 114]],
                    [0.75, [242, 194, 48]], [1, [215, 38, 30]]];

  function buildLut() {
    const lut = new Uint8ClampedArray(256 * 3);
    for (let i = 0; i < 256; i++) {
      const t = i / 255;
      let j = 0;
      while (j < COLORMAP.length - 2 && t > COLORMAP[j + 1][0]) j++;
      const [t0, c0] = COLORMAP[j], [t1, c1] = COLORMAP[j + 1];
      const u = Math.min(1, Math.max(0, (t - t0) / (t1 - t0)));
      for (let c = 0; c < 3; c++) lut[i * 3 + c] = c0[c] + (c1[c] - c0[c]) * u;
    }
    return lut;
  }

  function softmax(a) {
    const m = Math.max(...a);
    const e = a.map((v) => Math.exp(v - m));
    const s = e.reduce((x, y) => x + y, 0);
    return e.map((v) => v / s);
  }

  /* f: feature map, row-major [P positions][K channels]; W: [K][C] flattened; b: [C]. */
  function headForward(f, K, P, W, b, C) {
    const pooled = new Float32Array(K);
    for (let p = 0; p < P; p++) { const o = p * K; for (let k = 0; k < K; k++) pooled[k] += f[o + k]; }
    for (let k = 0; k < K; k++) pooled[k] /= P;
    const logits = Array.from(b);
    for (let k = 0; k < K; k++) { const v = pooled[k]; for (let c = 0; c < C; c++) logits[c] += v * W[k * C + c]; }
    return { logits, probs: softmax(logits) };
  }

  /* Grad-CAM for a global-average-pool -> Dense head equals relu(sum_k W[k,c] * A_k):
     d logit_c / dA_k(i,j) = W[k,c]/P, so the gradient weights are W[:,c]/P (scale cancels on normalising). */
  function camFor(f, K, P, W, C, c) {
    const cam = new Float32Array(P);
    let max = 0;
    for (let p = 0; p < P; p++) {
      let s = 0; const o = p * K;
      for (let k = 0; k < K; k++) s += W[k * C + c] * f[o + k];
      cam[p] = s > 0 ? s : 0;
      if (cam[p] > max) max = cam[p];
    }
    if (max > 0) for (let p = 0; p < P; p++) cam[p] /= max;
    return cam;
  }

  /* Bilinear upsample of an (h x w) map to (H x W) pixels. */
  function upsample(cam, h, w, Wout, Hout) {
    const out = new Float32Array(Wout * Hout);
    for (let y = 0; y < Hout; y++) {
      const fy = Math.min(h - 1, Math.max(0, ((y + 0.5) / Hout) * h - 0.5));
      const y0 = Math.floor(fy), y1 = Math.min(h - 1, y0 + 1), ty = fy - y0;
      for (let x = 0; x < Wout; x++) {
        const fx = Math.min(w - 1, Math.max(0, ((x + 0.5) / Wout) * w - 0.5));
        const x0 = Math.floor(fx), x1 = Math.min(w - 1, x0 + 1), tx = fx - x0;
        out[y * Wout + x] =
          cam[y0 * w + x0] * (1 - tx) * (1 - ty) + cam[y0 * w + x1] * tx * (1 - ty) +
          cam[y1 * w + x0] * (1 - tx) * ty + cam[y1 * w + x1] * tx * ty;
      }
    }
    return out;
  }

  /* Heat map -> RGBA; low activation is transparent so the scan shows through. */
  function heatRGBA(v, lut) {
    const rgba = new Uint8ClampedArray(v.length * 4);
    for (let i = 0; i < v.length; i++) {
      const a = Math.min(1, Math.max(0, v[i])), li = Math.round(a * 255) * 3;
      rgba[i * 4] = lut[li]; rgba[i * 4 + 1] = lut[li + 1]; rgba[i * 4 + 2] = lut[li + 2];
      rgba[i * 4 + 3] = Math.pow(a, 1.1) * 235;
    }
    return rgba;
  }

  /* Feature map from the model -> row-major [positions][channels]. Accepts NHWC or NCHW. */
  function toNHWC(data, dims, K) {
    if (dims.length === 4 && dims[3] === K) return { f: data, h: dims[1], w: dims[2] };
    if (dims.length === 4 && dims[1] === K) {
      const h = dims[2], w = dims[3], P = h * w, out = new Float32Array(P * K);
      for (let k = 0; k < K; k++) for (let p = 0; p < P; p++) out[p * K + k] = data[k * P + p];
      return { f: out, h, w };
    }
    throw new Error('Unexpected feature-map shape ' + dims.join('x'));
  }

  const api = { toNHWC, COLORMAP, buildLut, softmax, headForward, camFor, upsample, heatRGBA };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.NeurolensCore = api;
})(typeof window !== 'undefined' ? window : this);
