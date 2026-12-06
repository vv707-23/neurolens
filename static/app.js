(() => {
  const $ = (s) => document.querySelector(s);
  const MAX = 10 * 1024 * 1024;
  const el = {
    ack: $('#ack'), drop: $('#dropzone'), dropTitle: $('#drop-title'), file: $('#file'),
    viewer: $('#viewer'), reset: $('#reset'), orig: $('#img-orig'), base: $('#img-base'),
    heat: $('#img-heat'), busy: $('#busy'), meta: $('#meta'), ramp: $('#ramp'),
    opacity: $('#opacity'), opacityOut: $('#opacity-out'), empty: $('#empty'),
    result: $('#result'), label: $('#pred-label'), conf: $('#pred-conf'), desc: $('#pred-desc'),
    low: $('#lowconf'), bars: $('#bars'), error: $('#error'), spec: $('#spec'),
  };
  let objectUrl = null;

  /* ---------- model spec + legend ---------- */
  async function init() {
    try {
      const spec = await (await fetch('/api/spec')).json();
      el.ramp.style.background = 'linear-gradient(to right,' +
        spec.colormap.map(([p, c]) => `rgb(${c.join(',')}) ${p * 100}%`).join(',') + ')';
      el.spec.innerHTML = spec.groups.map((g) =>
        `<section class="sg"><h3>${esc(g.title)}</h3><dl>` +
        g.rows.map(([k, v]) => `<div><dt>${esc(k)}</dt><dd data-k="${esc(k)}">${esc(v)}</dd></div>`).join('') +
        '</dl></section>').join('');
    } catch (e) {
      el.spec.textContent = 'Specification unavailable.';
    }
  }
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));

  /* ---------- consent gate ---------- */
  function syncGate() {
    const on = el.ack.checked;
    el.drop.setAttribute('aria-disabled', String(!on));
    el.file.disabled = !on;
    el.dropTitle.textContent = on ? 'Upload a brain MRI image' : 'Accept the notice above to enable upload';
  }
  el.ack.addEventListener('change', syncGate);

  /* ---------- dropzone ---------- */
  const enabled = () => el.drop.getAttribute('aria-disabled') === 'false';
  el.drop.addEventListener('click', () => enabled() && el.file.click());
  el.drop.addEventListener('keydown', (e) => {
    if ((e.key === 'Enter' || e.key === ' ') && enabled()) { e.preventDefault(); el.file.click(); }
  });
  ['dragenter', 'dragover'].forEach((t) => el.drop.addEventListener(t, (e) => {
    e.preventDefault(); if (enabled()) el.drop.classList.add('over');
  }));
  ['dragleave', 'drop'].forEach((t) => el.drop.addEventListener(t, (e) => {
    e.preventDefault(); el.drop.classList.remove('over');
  }));
  el.drop.addEventListener('drop', (e) => {
    if (enabled() && e.dataTransfer.files[0]) analyse(e.dataTransfer.files[0]);
  });
  el.file.addEventListener('change', () => el.file.files[0] && analyse(el.file.files[0]));
  el.reset.addEventListener('click', reset);

  el.opacity.addEventListener('input', () => {
    el.heat.style.opacity = el.opacity.value / 100;
    el.opacityOut.textContent = el.opacity.value + '%';
  });

  function reset() {
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl = null; el.file.value = '';
    el.viewer.hidden = true; el.drop.hidden = false; el.reset.hidden = true;
    el.result.hidden = true; el.empty.hidden = false; el.empty.textContent = 'No image analysed yet.'; showError('');
    el.heat.hidden = true;
    setLatency('—');
  }
  function showError(msg) { el.error.textContent = msg; el.error.hidden = !msg; }
  function setLatency(t) { const c = document.querySelector('[data-k="Last inference"]'); if (c) c.textContent = t; }

  /* ---------- analyse ---------- */
  async function analyse(file) {
    showError('');
    if (!/^image\//.test(file.type)) return showError('Please choose an image file (JPG, PNG or WebP).');
    if (file.size > MAX) return showError('Image is larger than 10 MB.');

    if (objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl = URL.createObjectURL(file);
    el.orig.src = objectUrl; el.base.src = objectUrl;
    el.heat.hidden = true; el.busy.hidden = false;
    el.meta.textContent = file.name;
    el.drop.hidden = true; el.viewer.hidden = false; el.reset.hidden = false;
    el.empty.hidden = false; el.empty.textContent = 'Analysing image…'; el.result.hidden = true;

    try {
      const fd = new FormData(); fd.append('file', file);
      const res = await fetch('/api/predict', { method: 'POST', body: fd });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.detail || 'The server could not process this image.');
      render(data, file.name);
    } catch (err) {
      el.busy.hidden = true; el.empty.hidden = true;
      showError(err.message || 'Something went wrong. Please try again.');
    }
  }

  function render(d, name) {
    el.busy.hidden = true; el.empty.hidden = true; el.result.hidden = false;
    el.meta.textContent = `${name} · ${d.image.width}×${d.image.height} px`;
    el.heat.src = d.image.overlay; el.heat.hidden = false;
    el.heat.style.opacity = el.opacity.value / 100;

    el.label.textContent = d.predicted.label;
    el.conf.textContent = pct(d.predicted.confidence);
    el.desc.textContent = d.predicted.description;
    el.low.hidden = d.predicted.confidence >= 0.6;

    el.bars.innerHTML = d.probabilities.map((p, i) =>
      `<li class="${i === 0 ? 'top' : ''}"><span class="lab">${esc(p.label)}</span>` +
      `<span class="track"><span class="fill" data-w="${(p.p * 100).toFixed(2)}"></span></span>` +
      `<span class="pct">${pct(p.p)}</span></li>`).join('');
    requestAnimationFrame(() => requestAnimationFrame(() =>
      el.bars.querySelectorAll('.fill').forEach((f) => { f.style.width = f.dataset.w + '%'; })));
    setLatency(d.latency_ms + ' ms');
  }
  const pct = (p) => (p > 0 && p < 0.001 ? '<0.1%' : (p * 100).toFixed(1) + '%');

  syncGate();
  init();
})();
