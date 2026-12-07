(() => {
  const Core = window.NeurolensCore;
  const $ = (s) => document.querySelector(s);
  const MAX = 10 * 1024 * 1024, SIZE = 224, SHOW = 512;

  // Order MUST match the label indices used in training (Keras sorts folder names alphabetically).
  const CLASSES = [
    { key: 'glioma', label: 'Glioma', desc: 'Pattern consistent with a tumour of glial origin.' },
    { key: 'meningioma', label: 'Meningioma', desc: 'Pattern consistent with a tumour of the meninges.' },
    { key: 'notumor', label: 'No tumour', desc: 'No tumour pattern identified by the model.' },
    { key: 'pituitary', label: 'Pituitary tumour', desc: 'Pattern consistent with a tumour in the pituitary region.' },
  ];

  const el = {
    ack: $('#ack'), drop: $('#dropzone'), dropTitle: $('#drop-title'), file: $('#file'),
    viewer: $('#viewer'), reset: $('#reset'), orig: $('#img-orig'), base: $('#img-base'),
    heat: $('#img-heat'), busy: $('#busy'), meta: $('#meta'), ramp: $('#ramp'),
    opacity: $('#opacity'), opacityOut: $('#opacity-out'), empty: $('#empty'),
    result: $('#result'), label: $('#pred-label'), conf: $('#pred-conf'), desc: $('#pred-desc'),
    low: $('#lowconf'), bars: $('#bars'), error: $('#error'), spec: $('#spec'),
  };
  const LUT = Core.buildLut();
  let model = null, head = null, W = null, B = null, K = 0, NC = 0;
  let ready = false, loadError = '', objectUrl = null, selfCheck = 'Pending';

  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const pct = (p) => (p > 0 && p < 0.001 ? '<0.1%' : (p * 100).toFixed(1) + '%');
  
  /* ---------------- legend + spec ---------------- */
  el.ramp.style.background = 'linear-gradient(to right,' +
    Core.COLORMAP.map(([p, c]) => `rgb(${c.join(',')}) ${p * 100}%`).join(',') + ')';

  function renderSpec() {
    const params = head && head.params ? Number(head.params).toLocaleString() : '—';
    const groups = [
      { title: 'Architecture', rows: [
        ['Backbone', 'EfficientNetB0'], ['Head', 'Global avg pool · Dropout 0.3 · Dense ' + (NC || 4)],
        ['Parameters', params], ['Explainability', 'Grad-CAM · top_activation (7×7×1280)']] },
      { title: 'Input', rows: [
        ['Resolution', '224 × 224 px'], ['Channels', 'RGB (3)'], ['Scaling', '0–255, rescaled inside backbone']] },
      { title: 'Output', rows: [
        ['Classes', String(CLASSES.length)], ['Labels', CLASSES.map((c) => c.label).join(', ')], ['Activation', 'Softmax']] },
      { title: 'Training', rows: [
        ['Loss', 'Sparse focal loss (γ = 2.0)'], ['Optimiser', 'AdamW · wd 0.01 · final lr 2e-6'],
        ['Augmentation', 'Rotation, flip, zoom']] },
      { title: 'Runtime', rows: [
        ['Execution', 'In your browser'], ['Data handling', 'Image never leaves this device'],
        ['Engine', 'ONNX Runtime Web 1.20 · WASM'],
        ['Self-check', selfCheck], ['Last inference', '—']] },
    ];
    el.spec.innerHTML = groups.map((g) =>
      `<section class="sg"><h3>${esc(g.title)}</h3><dl>` +
      g.rows.map(([k, v]) => `<div><dt>${esc(k)}</dt><dd data-k="${esc(k)}">${esc(v)}</dd></div>`).join('') +
      '</dl></section>').join('');
  }
  function setCell(k, v) { const c = document.querySelector(`[data-k="${k}"]`); if (c) c.textContent = v; }

  /* ---------------- model loading ---------------- */
  const ORT_BASE = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
  let session = null, inName = '', outName = '';

  async function features(rgb) {                 // rgb: Float32Array 224*224*3, NHWC, 0-255
    const out = await session.run({ [inName]: new ort.Tensor('float32', rgb, [1, SIZE, SIZE, 3]) });
    const t = out[outName];
    const { f, h, w } = Core.toNHWC(new Float32Array(t.data), t.dims, K);
    return { f, h, w };
  }

  function selfTestInput() {
    const a = new Float32Array(SIZE * SIZE * 3);
    for (let h = 0; h < SIZE; h++) for (let w = 0; w < SIZE; w++) for (let c = 0; c < 3; c++)
      a[(h * SIZE + w) * 3 + c] = (h * 31 + w * 17 + c * 53) % 256;
    return a;
  }

  async function loadAssets() {
    try {
      ort.env.wasm.wasmPaths = ORT_BASE;
      ort.env.wasm.numThreads = 1;
      const [buf, h] = await Promise.all([
        fetch('model/backbone.onnx').then((r) => { if (!r.ok) throw new Error('backbone.onnx not found'); return r.arrayBuffer(); }),
        fetch('head.json').then((r) => { if (!r.ok) throw new Error('head.json not found'); return r.json(); }),
      ]);
      head = h; K = h.W.length; NC = h.b.length;
      W = Float32Array.from(h.W.flat()); B = Float32Array.from(h.b);
      if (NC !== CLASSES.length) throw new Error(`Model has ${NC} outputs but ${CLASSES.length} class names are set.`);
      session = await ort.InferenceSession.create(buf, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
      inName = session.inputNames[0]; outName = session.outputNames[0];

      const { f, h: fh, w: fw } = await features(selfTestInput());
      if (h.selftest) {
        const got = Core.headForward(f, K, fh * fw, W, B, NC).probs;
        const d = Math.max(...got.map((v, i) => Math.abs(v - h.selftest.expected[i])));
        selfCheck = d < 1e-2 ? `Passed (Δ ${d.toExponential(1)})` : `MISMATCH (Δ ${d.toExponential(1)})`;
      } else selfCheck = 'Not available';
      ready = true;
    } catch (e) {
      console.error(e);
      loadError = /not found|404|Failed to fetch/i.test(String(e))
        ? 'Model files were not found. Add docs/model/backbone.onnx and docs/head.json (see README).'
        : 'The model could not be loaded: ' + (e.message || e);
    }
    renderSpec(); syncGate();
    if (loadError) showError(loadError);
  }

  /* ---------------- gating + dropzone ---------------- */
  function syncGate() {
    const on = el.ack.checked && ready;
    el.drop.setAttribute('aria-disabled', String(!on));
    el.file.disabled = !on;
    el.dropTitle.textContent = loadError ? 'Model unavailable'
      : !ready ? 'Loading model…'
      : on ? 'Upload a brain MRI image' : 'Accept the notice above to enable upload';
  }
  el.ack.addEventListener('change', syncGate);
  const enabled = () => el.drop.getAttribute('aria-disabled') === 'false';
  el.drop.addEventListener('click', () => enabled() && el.file.click());
  el.drop.addEventListener('keydown', (e) => {
    if ((e.key === 'Enter' || e.key === ' ') && enabled()) { e.preventDefault(); el.file.click(); }
  });
  ['dragenter', 'dragover'].forEach((t) => el.drop.addEventListener(t, (e) => { e.preventDefault(); if (enabled()) el.drop.classList.add('over'); }));
  ['dragleave', 'drop'].forEach((t) => el.drop.addEventListener(t, (e) => { e.preventDefault(); el.drop.classList.remove('over'); }));
  el.drop.addEventListener('drop', (e) => { if (enabled() && e.dataTransfer.files[0]) analyse(e.dataTransfer.files[0]); });
  el.file.addEventListener('change', () => el.file.files[0] && analyse(el.file.files[0]));
  el.reset.addEventListener('click', reset);
  el.opacity.addEventListener('input', () => {
    el.heat.style.opacity = el.opacity.value / 100;
    el.opacityOut.textContent = el.opacity.value + '%';
  });

  function showError(m) { el.error.textContent = m; el.error.hidden = !m; }
  function reset() {
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl = null; el.file.value = '';
    el.viewer.hidden = true; el.drop.hidden = false; el.reset.hidden = true;
    el.result.hidden = true; el.empty.hidden = false; el.empty.textContent = 'No image analysed yet.';
    el.heat.hidden = true; showError(loadError); setCell('Last inference', '—');
  }

  /* ---------------- analyse ---------------- */
  async function analyse(file) {
    showError('');
    if (!/^image\//.test(file.type)) return showError('Please choose an image file (JPG, PNG or WebP).');
    if (file.size > MAX) return showError('Image is larger than 10 MB.');

    if (objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl = URL.createObjectURL(file);
    el.orig.src = objectUrl; el.base.src = objectUrl;
    el.heat.hidden = true; el.busy.hidden = false; el.meta.textContent = file.name;
    el.drop.hidden = true; el.viewer.hidden = false; el.reset.hidden = false;
    el.empty.hidden = false; el.empty.textContent = 'Analysing image…'; el.result.hidden = true;

    try {
      const img = new Image(); img.src = objectUrl; await img.decode();
      const t0 = performance.now();
      const r = await predict(img);
      render(r, file.name, img, Math.round(performance.now() - t0));
    } catch (err) {
      console.error(err);
      el.busy.hidden = true; el.empty.hidden = true;
      showError('This image could not be analysed. Please try a different file.');
    }
  }

  async function predict(img) {
    const c = document.createElement('canvas'); c.width = SIZE; c.height = SIZE;
    const g = c.getContext('2d', { willReadFrequently: true });
    g.fillStyle = '#000'; g.fillRect(0, 0, SIZE, SIZE);
    g.imageSmoothingEnabled = true; g.imageSmoothingQuality = 'high';
    g.drawImage(img, 0, 0, SIZE, SIZE);
    const px = g.getImageData(0, 0, SIZE, SIZE).data;
    const rgb = new Float32Array(SIZE * SIZE * 3);
    for (let i = 0; i < SIZE * SIZE; i++) { rgb[i * 3] = px[i * 4]; rgb[i * 3 + 1] = px[i * 4 + 1]; rgb[i * 3 + 2] = px[i * 4 + 2]; }

    const { f, h: fh, w: fw } = await features(rgb);
    const P = fh * fw;
    const { probs } = Core.headForward(f, K, P, W, B, NC);
    const top = probs.indexOf(Math.max(...probs));
    return { probs, top, cam: Core.camFor(f, K, P, W, NC, top), fh, fw };
  }

  function render(r, name, img, ms) {
    el.busy.hidden = true; el.empty.hidden = true; el.result.hidden = false;
    el.meta.textContent = `${name} · ${img.naturalWidth}×${img.naturalHeight} px`;

    const s = Math.min(1, SHOW / Math.max(img.naturalWidth, img.naturalHeight));
    const ow = Math.max(1, Math.round(img.naturalWidth * s)), oh = Math.max(1, Math.round(img.naturalHeight * s));
    el.heat.width = ow; el.heat.height = oh;
    const up = Core.upsample(r.cam, r.fh, r.fw, ow, oh);
    el.heat.getContext('2d').putImageData(new ImageData(Core.heatRGBA(up, LUT), ow, oh), 0, 0);
    el.heat.hidden = false; el.heat.style.opacity = el.opacity.value / 100;

    const c = CLASSES[r.top];
    el.label.textContent = c.label; el.conf.textContent = pct(r.probs[r.top]);
    el.desc.textContent = c.desc; el.low.hidden = r.probs[r.top] >= 0.6;

    const order = r.probs.map((p, i) => [p, i]).sort((a, b) => b[0] - a[0]);
    el.bars.innerHTML = order.map(([p, i], n) =>
      `<li class="${n === 0 ? 'top' : ''}"><span class="lab">${esc(CLASSES[i].label)}</span>` +
      `<span class="track"><span class="fill" data-w="${(p * 100).toFixed(2)}"></span></span>` +
      `<span class="pct">${pct(p)}</span></li>`).join('');
    requestAnimationFrame(() => requestAnimationFrame(() =>
      el.bars.querySelectorAll('.fill').forEach((f) => { f.style.width = f.dataset.w + '%'; })));
    setCell('Last inference', ms + ' ms');
  }

  renderSpec(); syncGate();
  if (window.ort) loadAssets();
  else { loadError = 'ONNX Runtime could not be loaded. Check your internet connection.'; syncGate(); showError(loadError); }
})();
