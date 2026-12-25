// Lens design GUI (vanilla JS, no network access needed beyond the local server).
'use strict';
const $ = (s) => document.querySelector(s);
const NS = 'http://www.w3.org/2000/svg';
const S = { p: null, a: null, prev: null, undo: [], redo: [], sel: -1, glasses: [], status: null, job: null, lib: [] };
const FIELD_COL = ['#1f3f7a', '#1b998b', '#e07a1f'];       // axis, 0.7 field, corner rays
const FREQ_COL = { 10: '#1f4e9a', 20: '#2a9d5c', 40: '#d1495b' };
const WAVE_COL = ['#2a9d5c', '#2f6fde', '#d1495b'];        // d, F, C
const LOCKS = ['spherical', 'axial colour', 'coma', 'astigmatism', 'lateral colour', 'distortion'];
const LOCK_DEFAULT = new Set(['axial colour', 'distortion']);   // owner (2026-12-17): spherical NOT locked by default
const ABER_ORDER = ['spherical', 'axial colour', 'coma', 'astigmatism', 'lateral colour', 'distortion', 'petzval'];

// ------------------------------------------------------------------------------------------------ helpers
function el(tag, attrs = {}, parent = null, svg = false) {
  const e = svg ? document.createElementNS(NS, tag) : document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === 'text') e.textContent = v; else if (k === 'html') e.innerHTML = v; else if (k === 'on') for (const [ev, fn] of Object.entries(v)) e.addEventListener(ev, fn);
    else e.setAttribute(k, v);
  }
  if (parent) parent.appendChild(e); return e;
}
const sv = (tag, attrs, parent) => el(tag, attrs, parent, true);
const fmt = (v, d = 2) => (v === null || v === undefined || Number.isNaN(v)) ? '–' : Number(v).toFixed(d);
async function api(path, body) {
  const r = await fetch(path, body === undefined ? {} : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  const j = await r.json(); if (!r.ok) throw new Error(j.error || r.statusText); return j;
}
function status(msg, prog = null) {
  $('#statusText').textContent = msg; $('#progressBar').style.width = prog === null ? '0' : `${Math.round(prog * 100)}%`;
}
function clone(o) { return JSON.parse(JSON.stringify(o)); }

// ------------------------------------------------------------------------------------------------ state changes
function setAnalysis(a, push = true) {
  if (push && S.p) { S.undo.push({ p: S.p, a: S.a }); if (S.undo.length > 60) S.undo.shift(); S.redo = []; }
  S.prev = S.a; S.a = a; S.p = a.prescription; if (S.sel >= nElems()) S.sel = -1; render(); pageRefresh();
}
function pageRefresh() { if (typeof PG !== 'undefined' && PG.page !== 'design') refreshPage(); }
function nElems() { return S.p ? S.p.sequence.filter((it) => !it.stop).length : 0; }
async function analyse(p, push = true) {
  status('tracing…'); try { const a = await api('/api/analyse', { prescription: p }); setAnalysis(a, push); status('ready'); }
  catch (e) { status('error: ' + e.message); alert(e.message); }
}
function undo() { if (!S.undo.length) return; S.redo.push({ p: S.p, a: S.a }); const s = S.undo.pop(); S.prev = S.a; S.a = s.a; S.p = s.p; render(); pageRefresh(); }
function redo() { if (!S.redo.length) return; S.undo.push({ p: S.p, a: S.a }); const s = S.redo.pop(); S.prev = S.a; S.a = s.a; S.p = s.p; render(); pageRefresh(); }

async function runJob(path, body, label, onDone) {
  if (S.job) { status('busy: wait for the running job or cancel it'); return; }
  try {
    const { job } = await api(path, body); S.job = job; $('#btnCancel').classList.remove('hidden'); status(label, 0);
    while (true) {
      await new Promise((r) => setTimeout(r, 350));
      const J = await api('/api/job/' + job);
      status(`${label}: ${J.message || ''}`, J.progress);
      if (J.state === 'done') { S.job = null; $('#btnCancel').classList.add('hidden'); status(`${label}: done in ${(Date.now() / 1000 - J.t0).toFixed(0)} s`); onDone(J.result); return; }
      if (J.state === 'error') { S.job = null; $('#btnCancel').classList.add('hidden'); status(`${label}: ${J.error}`); return; }
    }
  } catch (e) { S.job = null; $('#btnCancel').classList.add('hidden'); status('error: ' + e.message); }
}

// ------------------------------------------------------------------------------------------------ render
function render() {
  if (!S.a) return;
  if (document.activeElement !== $('#newFno')) $('#newFno').value = (+S.p.f_number).toFixed(2);
  if (document.activeElement !== $('#bfMin')) $('#bfMin').value = S.p.back_focus_min ?? 15;
  if (document.activeElement !== $('#bfMax')) $('#bfMax').value = (S.p.back_focus_max ?? '') === null ? '' : (S.p.back_focus_max ?? '');
  renderChips(); renderSection(); renderMTF(); renderSpots(); renderHealth(); renderAberr(); renderPresc(); renderElemBar();
  $('#btnUndo').disabled = !S.undo.length; $('#btnRedo').disabled = !S.redo.length;
}

function renderChips() {
  const p = S.p, m = S.a.metrics, c = $('#specChips'); c.innerHTML = '';
  const chip = (h) => el('span', { class: 'chip', html: h }, c);
  chip(`<b>${p.name || 'lens'}</b>`); chip(`${fmt(p.focal_length, 0)} mm f/${fmt(p.f_number, 1)}`); chip(`±${fmt(p.half_field_deg, 1)}°`);
  chip(`${m.elements} elements · ${p.layout || ''}`); chip(`${fmt(m.mass_g, 0)} g`);
}

function flaggedElements() {
  const s = new Set(); for (const f of S.a.soundness) if (!f.ok) for (const i of f.elements) s.add(i); return s;
}

function renderSection() {
  const svg = $('#section'); svg.innerHTML = ''; drawSection(svg, S.a.section, { interactive: true, bad: flaggedElements(), sel: S.sel, rays: $('#showRays').checked });
}

function drawSection(svg, sec, opt = {}) {
  const W = svg.clientWidth || 600, Hh = svg.clientHeight || 300;
  const z0 = -0.1 * sec.zmax, z1 = sec.zmax * 1.03, hm = sec.hmax * 1.15;
  const sx = W / (z1 - z0), sy = Hh / (2 * hm), s = Math.min(sx, sy);
  const ox = (W - (z1 - z0) * s) / 2 - z0 * s, oy = Hh / 2;
  const X = (z) => ox + z * s, Y = (y) => oy - y * s;
  svg.setAttribute('viewBox', `0 0 ${W} ${Hh}`);
  sv('line', { x1: X(z0), x2: X(z1), y1: Y(0), y2: Y(0), stroke: '#c9ced6', 'stroke-dasharray': '4 4' }, svg);
  for (const e of sec.elements) {
    const d = e.poly.map((p, i) => `${i ? 'L' : 'M'}${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join('') + 'Z';
    const cls = 'elem' + (opt.bad && opt.bad.has(e.i) ? ' bad' : '') + (opt.sel === e.i ? ' sel' : '');
    const path = sv('path', { d, class: cls }, svg);
    if (opt.interactive) {
      path.addEventListener('click', () => { S.sel = S.sel === e.i ? -1 : e.i; render(); });
      const tt = sv('title', {}, path); tt.textContent = `element ${e.i + 1}: ${e.glass}`;
      const xs = e.poly.map((p) => p[0]); const xm = (Math.min(...xs) + Math.max(...xs)) / 2; const yb = Math.min(...e.poly.map((p) => p[1]));
      sv('text', { x: X(xm), y: Y(yb) + 12, 'text-anchor': 'middle', 'font-size': 10, fill: '#6b7480' }, svg).textContent = e.i + 1;
    }
  }
  const st = sec.stop; const top = sec.hmax * 1.1;
  sv('line', { x1: X(st.z), x2: X(st.z), y1: Y(st.h), y2: Y(top), stroke: '#111', 'stroke-width': 1.6 }, svg);
  sv('line', { x1: X(st.z), x2: X(st.z), y1: Y(-st.h), y2: Y(-top), stroke: '#111', 'stroke-width': 1.6 }, svg);
  sv('line', { x1: X(sec.image.z), x2: X(sec.image.z), y1: Y(sec.image.h * 1.05), y2: Y(-sec.image.h * 1.05), stroke: '#8a939e', 'stroke-dasharray': '3 2' }, svg);
  if (opt.rays !== false) {
    for (const r of sec.rays) {
      const k = r.q === 0 ? 0 : (r.q < 0.9 ? 1 : 2);
      const d = r.pts.map((p, i) => `${i ? 'L' : 'M'}${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join('');
      sv('path', { d, class: 'ray', stroke: FIELD_COL[k] }, svg);
    }
  }
  if (opt.interactive) {
    const lg = sv('g', { class: 'legend' }, svg); let x = 8;
    [['axis', 0], ['0.7 field', 1], ['corner', 2]].forEach(([t, k]) => { sv('line', { x1: x, x2: x + 16, y1: 12, y2: 12, stroke: FIELD_COL[k], 'stroke-width': 2 }, lg); sv('text', { x: x + 20, y: 16 }, lg).textContent = t; x += 78; });
    sv('text', { x: W - 8, y: Hh - 6, 'text-anchor': 'end', 'font-size': 10.5, fill: '#6b7480' }, svg).textContent = `length ${fmt(S.a.metrics.length, 1)} mm · back focus ${fmt(S.a.metrics.back_focus, 1)} mm · Ø ${fmt(S.a.metrics.diam, 1)} mm`;
  }
}

function renderMTF() {
  const svg = $('#mtf'); svg.innerHTML = '';
  const W = svg.clientWidth || 600, Hh = svg.clientHeight || 280, ml = 40, mr = 150, mt = 10, mb = 32;
  svg.setAttribute('viewBox', `0 0 ${W} ${Hh}`);
  const F = S.a.field_mtf, hmax = F.h[F.h.length - 1];
  const X = (h) => ml + (W - ml - mr) * h / hmax, Y = (v) => mt + (Hh - mt - mb) * (1 - v);
  const ax = sv('g', { class: 'axis' }, svg);
  for (let v = 0; v <= 1.001; v += 0.2) { sv('line', { x1: ml, x2: W - mr, y1: Y(v), y2: Y(v), 'stroke-opacity': v === 0 ? 1 : 0.5 }, ax); sv('text', { x: ml - 6, y: Y(v) + 3, 'text-anchor': 'end' }, ax).textContent = v.toFixed(1); }
  const step = hmax > 30 ? 5 : (hmax > 12 ? 2 : 1);
  for (let h = 0; h <= hmax + 1e-6; h += step) { sv('line', { x1: X(h), x2: X(h), y1: Y(0), y2: Y(0) + 4 }, ax); sv('text', { x: X(h), y: Y(0) + 15, 'text-anchor': 'middle' }, ax).textContent = h.toFixed(0); }
  sv('text', { x: (ml + W - mr) / 2, y: Hh - 3, 'text-anchor': 'middle' }, ax).textContent = 'image height (mm)';
  sv('text', { x: 10, y: mt + (Hh - mt - mb) / 2, transform: `rotate(-90 10 ${mt + (Hh - mt - mb) / 2})`, 'text-anchor': 'middle' }, ax).textContent = 'contrast';
  [0.7, 1.0].forEach((q) => sv('line', { x1: X(q * hmax), x2: X(q * hmax), y1: Y(0), y2: Y(1), stroke: '#e5e8ec', 'stroke-dasharray': '2 3' }, svg));
  const line = (hs, vs, col, dash, w, op) => sv('path', { d: vs.map((v, i) => `${i ? 'L' : 'M'}${X(hs[i]).toFixed(1)},${Y(Math.max(0, v)).toFixed(1)}`).join(''), fill: 'none', stroke: col, 'stroke-width': w, 'stroke-dasharray': dash, opacity: op }, svg);
  if (S.prev && S.prev.field_mtf && Math.abs(S.prev.field_mtf.h[S.prev.field_mtf.h.length - 1] - hmax) < 1e-6) {
    const P = S.prev.field_mtf; P.freqs.forEach((f, j) => { line(P.h, P.tan[j], '#9aa3ad', '', 1.2, 0.55); line(P.h, P.sag[j], '#9aa3ad', '5 4', 1.2, 0.55); });
  }
  F.freqs.forEach((f, j) => { line(F.h, F.tan[j], FREQ_COL[f], '', 2, 1); line(F.h, F.sag[j], FREQ_COL[f], '6 4', 2, 1); });
  const lg = sv('g', { class: 'legend' }, svg); let y = mt + 10;
  F.freqs.forEach((f) => { sv('line', { x1: W - mr + 14, x2: W - mr + 34, y1: y, y2: y, stroke: FREQ_COL[f], 'stroke-width': 2 }, lg); sv('text', { x: W - mr + 40, y: y + 4 }, lg).textContent = `${f} lp/mm`; y += 18; });
  y += 4; sv('line', { x1: W - mr + 14, x2: W - mr + 34, y1: y, y2: y, stroke: '#333', 'stroke-width': 1.5 }, lg); sv('text', { x: W - mr + 40, y: y + 4 }, lg).textContent = 'tangential'; y += 16;
  sv('line', { x1: W - mr + 14, x2: W - mr + 34, y1: y, y2: y, stroke: '#333', 'stroke-width': 1.5, 'stroke-dasharray': '6 4' }, lg); sv('text', { x: W - mr + 40, y: y + 4 }, lg).textContent = 'sagittal'; y += 22;
  sv('text', { x: W - mr + 14, y, 'font-size': 10.5, fill: '#6b7480' }, lg).textContent = 'full-frame-equivalent'; y += 13;
  sv('text', { x: W - mr + 14, y, 'font-size': 10.5, fill: '#6b7480' }, lg).textContent = 'd/F/C 2:1:1, full aperture';
}

// ------------------------------------------------------------------------------------------------ spots and drag
function spotScale() {
  let m = 5; for (const c of S.a.curves || []) for (const v of c.outer) m = Math.max(m, v);
  for (const c of S.a.curves || []) m = Math.max(m, Math.abs(c.yc) + 0.3 * Math.max(...c.outer));
  return m * 1.15;
}
function curvePts(c, r, Ccx, Ccy, s, theta, kind) {
  if (kind === 'outer' && !c.rot) return envelopePts(c, r, Ccx, Ccy, s, theta);
  const right = theta.map((t, k) => [Ccx + r[k] * Math.cos(t) * s, Ccy - (c.yc + r[k] * Math.sin(t)) * s]);
  const left = theta.map((t, k) => [Ccx - r[k] * Math.cos(t) * s, Ccy - (c.yc + r[k] * Math.sin(t)) * s]).reverse();
  return right.concat(left);
}
// The boundary numbers are support values (99% of the light lies on the near side of a line at that distance, per
// direction). Drawn as radii from the centre they bulge into lobes where there is no light; the curve they describe is
// the envelope of those lines: each corner is where two neighbouring lines cross.
function supportDirs(r, theta) {
  const R = theta.map((t, k) => [t, r[k]]); const L = theta.map((t, k) => [Math.PI - t, r[k]]).reverse();
  return R.concat(L.slice(1, -1));                    // full turn, the straight-down and straight-up directions once
}
function envelopeXY(c, r, theta) {
  const D = supportDirs(r, theta), n = D.length, pts = [];
  for (let i = 0; i < n; i++) {
    const [a, ha] = D[i], [b, hb] = D[(i + 1) % n]; const ca = Math.cos(a), sa = Math.sin(a), cb = Math.cos(b), sb = Math.sin(b);
    const det = ca * sb - sa * cb; let x, y;
    if (Math.abs(det) < 1e-9) { x = ha * ca; y = ha * sa; } else { x = (ha * sb - hb * sa) / det; y = (ca * hb - cb * ha) / det; }
    pts.push([x, y]);
  }
  return pts;                                         // corner i lies between directions i and i+1 (um, from the centre)
}
function envelopePts(c, r, Ccx, Ccy, s, theta) { return envelopeXY(c, r, theta).map(([x, y]) => [Ccx + x * s, Ccy - (c.yc + y) * s]); }
function envelopeHandle(c, r, theta, k, side) {        // middle of the stretch of boundary that faces direction k
  const P = envelopeXY(c, r, theta), n = P.length, K = theta.length;
  let idx = side > 0 ? k : (2 * (K - 1) - k) % n;   // index of direction k on the left half in supportDirs order
  const a = P[(idx - 1 + n) % n], b = P[idx]; return [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
}
const pathOf = (pts) => pts.map((p, i) => `${i ? 'L' : 'M'}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join('') + 'Z';

function renderSpots() {
  const box = $('#spots'); box.innerHTML = '';
  const theta = S.a.theta;
  S.a.spots.forEach((sp, fi) => {
    const cc = (S.a.curves || [])[fi]; const R = cc ? Math.max(4, Math.max(...cc.outer) * 1.25) : spotScale();
    const d = el('div', { class: 'spot' }, box); const size = d.clientWidth || 160; d.style.height = size + 'px';
    const cv = el('canvas', { width: size * 2, height: size * 2 }, d); const g = cv.getContext('2d');
    const c = (S.a.curves || [])[fi]; const s = size / (2 * R); const Ccx = size / 2, Ccy = size / 2 + (c ? c.yc * s : 0);
    g.scale(2, 2); g.globalAlpha = 0.55;
    for (let i = 0; i < sp.x.length; i++) { g.fillStyle = WAVE_COL[sp.w[i]]; g.fillRect(Ccx + sp.x[i] * s - 0.75, Ccy - sp.y[i] * s - 0.75, 1.5, 1.5); }
    const svg = sv('svg', { viewBox: `0 0 ${size} ${size}` }, d);
    const rot = c && c.rot;
    if (rot) { sv('line', { x1: Ccx - 6, x2: Ccx + 6, y1: Ccy, y2: Ccy, class: 'symline' }, svg); sv('line', { x1: Ccx, x2: Ccx, y1: Ccy - 6, y2: Ccy + 6, class: 'symline' }, svg); }
    else sv('line', { x1: Ccx, x2: Ccx, y1: 0, y2: size, class: 'symline' }, svg);
    el('div', { class: 'lab', text: fi === 0 ? 'axis · central symmetry' : `${fmt(sp.q, 2)} field · ${fmt(sp.y0, 1)} mm` }, d);
    const bar = niceBar(R * 0.5); el('div', { class: 'scale', html: `<svg width="${bar * s + 2}" height="6" style="vertical-align:middle"><line x1="1" x2="${bar * s + 1}" y1="3" y2="3" stroke="#555"/></svg> ${bar} µm` }, d);
    if (!c) return;
    const pin = sv('path', { d: pathOf(curvePts(c, c.inner, Ccx, Ccy, s, theta, 'inner')), class: 'curve-in' }, svg);
    const pout = sv('path', { d: pathOf(curvePts(c, c.outer, Ccx, Ccy, s, theta, 'outer')), class: 'curve-out' }, svg);
    const ghost = sv('path', { d: '', class: 'ghost' }, svg);
    for (const [kind, r] of [['inner', c.inner], ['outer', c.outer]]) {
      theta.forEach((t, k) => {
        if (rot && ![0, 3, 6, 9, 12].includes(k)) return;
        for (const side of [1, -1]) {
          if (rot && (k === 0 || k === 12) && side < 0) continue;
          let hx = Ccx + side * r[k] * Math.cos(t) * s, hy = Ccy - (c.yc + r[k] * Math.sin(t)) * s;
          if (kind === 'outer' && !rot) { const [ex, ey] = envelopeHandle(c, r, theta, k, side); hx = Ccx + ex * s; hy = Ccy - (c.yc + ey) * s; }
          const h = sv('circle', { cx: hx, cy: hy, r: 3.2, class: 'handle ' + kind }, svg);
          sv('title', {}, h).textContent = `${kind === 'inner' ? 'visible shape' : 'boundary'} · ${rot ? 'drag to resize the whole circle' : 'drag along the ray from the centre'}`;
          h.addEventListener('pointerdown', (ev) => startDrag(ev, { fi, kind, k, side, r, c, s, Ccx, Ccy, svg, ghost, theta, rot }));
        }
      });
    }
  });
}
function niceBar(v) { const p = Math.pow(10, Math.floor(Math.log10(v))); for (const m of [5, 2, 1]) if (m * p <= v) return m * p; return p; }

function startDrag(ev, D) {
  if (S.job) { status('busy: wait for the running job'); return; }
  ev.preventDefault(); const svg = D.svg; svg.setPointerCapture(ev.pointerId);
  const t = D.theta[D.k]; const ux = D.side * Math.cos(t), uy = Math.sin(t);
  let rNew = D.r[D.k];
  const move = (e) => {
    const rect = svg.getBoundingClientRect(); const sc = rect.width / svg.viewBox.baseVal.width;
    const mx = (e.clientX - rect.left) / sc - D.Ccx, my = -((e.clientY - rect.top) / sc - D.Ccy) - D.c.yc * D.s;
    rNew = Math.max(0.5, (mx * ux + my * uy) / D.s);
    const lim = D.r[D.k] * 0.5; rNew = Math.min(Math.max(rNew, D.r[D.k] - lim), D.r[D.k] + Math.max(lim, 5));   // one drag at most +-50%
    const rr = D.r.map((v, k) => v + (rNew - D.r[D.k]) * (D.rot ? 1 : Math.exp(-0.5 * ((k - D.k) / 1.2) ** 2)));
    D.ghost.setAttribute('d', pathOf(curvePts(D.c, rr, D.Ccx, D.Ccy, D.s, D.theta, D.kind)));
    $('#dragMsg').textContent = `${D.kind === 'inner' ? 'visible shape' : 'boundary'}: ${fmt(D.r[D.k], 1)} → ${fmt(rNew, 1)} µm`;
  };
  const up = () => {
    svg.removeEventListener('pointermove', move); svg.removeEventListener('pointerup', up);
    if (Math.abs(rNew - D.r[D.k]) < 0.3) { D.ghost.setAttribute('d', ''); $('#dragMsg').textContent = ''; return; }
    const locks = [...document.querySelectorAll('#locks input:checked')].map((i) => i.value);
    runJob('/api/drag', { prescription: S.p, field: D.fi, curve: D.kind, k: D.k, r_target: rNew, follow: $('#follow').checked, locks, hold: Math.pow(3, parseFloat($('#hold').value)) }, 'reshaping the spot', (res) => {
      const L = res.log; setAnalysis(res.analysis);
      $('#dragMsg').textContent = `reached ${fmt(L.reached * 100, 0)}% (${fmt(L.r0, 1)} → ${fmt(L.r_now, 1)} µm, asked ${fmt(L.r_target, 1)}): ${L.why}. Largest bend ${fmt(L.max_sag_mm * 1000, 0)} µm sag, air ${fmt(L.max_air_mm * 1000, 0)} µm.` +
        (L.reached < 0.6 ? ' For more, raise τ and Explore (structure moves).' : '');
    });
  };
  svg.addEventListener('pointermove', move); svg.addEventListener('pointerup', up);
}

// ------------------------------------------------------------------------------------------------ health, aberrations, prescription
function renderHealth() {
  const m = S.a.metrics, P = S.prev && S.prev.metrics, box = $('#metrics'); box.innerHTML = '';
  const row = (label, v, d, unit = '', better = null, pv = null) => {
    let delta = '';
    if (P && pv !== null && pv !== undefined && Math.abs(v - pv) > Math.pow(10, -d) / 2) {
      const up = v > pv; const good = better === null ? null : (better === 'up' ? up : !up);
      delta = ` <small class="${good === null ? '' : (good ? 'better' : 'worse')}">(${up ? '+' : ''}${fmt(v - pv, d)})</small>`;
    }
    el('div', { html: `<span>${label}</span><span>${fmt(v, d)}${unit}${delta}</span>` }, box);
  };
  const V = S.a.bar, vb = $('#verdict');
  if (V) {
    vb.className = 'verdict ' + V.level;
    const fails = V.rules.filter((r) => !r.ok_good);
    vb.innerHTML = `<b>lj17: ${V.level === 'good' ? 'good' : V.level === 'look' ? 'look (not good)' : 'fails'}</b> · MTF headroom ${fmt(V.headroom, 2)} (20 lp/mm ${fmt(V.headroom_20, 2)}; old lj16 ${fmt(V.headroom_lj16, 2)})` +
      (V.cells.fast_wide > 0 ? ` · fast-wide cell ${fmt(V.cells.fast_wide * 100, 0)}% (eased corner sagittal)` : '') +
      (fails.length ? '<br>misses: ' + fails.map((r) => `${r.label} ${fmt(r.value, 2)} (${r.sense === 'min' ? '≥' : '≤'} ${fmt(r.good, 2)})`).join('; ') : '');
  }
  row('MTF headroom, lj17 fields (0, 0.7, 0.9, corner)', m.mtf_headroom, 2, '', 'up', P && P.mtf_headroom);
  row('MTF headroom, whole field', m.field_headroom, 2, '', 'up', P && P.field_headroom);
  row('axis 10/20/40 figure t / s', m.mtf_fig['0.0'][0], 2, ` / ${fmt(m.mtf_fig['0.0'][1], 2)}`);
  row('corner figure t / s', m.mtf_fig['1.0'][0], 2, ` / ${fmt(m.mtf_fig['1.0'][1], 2)}`);
  row('axial colour blur', m.axial_colour_um, 0, ' µm', 'down', P && P.axial_colour_um);
  row('lateral colour, corner', m.lat_colour_um[1], 1, ' µm', 'down', P && P.lat_colour_um[1]);
  row('distortion', m.distortion_pct, 2, ' %', null, P && P.distortion_pct);
  const VG = S.a.vignetting, PVG = S.prev && S.prev.vignetting;
  if (VG) { const n = VG.ri_ev.length - 1; row('corner illumination (EV)', VG.ri_ev[n], 2, ` · pupil left ${fmt(VG.pupil_area[n] * 100, 0)}%`, 'up', PVG && PVG.ri_ev[n]); }
  row('glass mass', m.mass_g, 0, ' g', 'down', P && P.mass_g);
  row('glass cost (index)', m.cost, 0, '', 'down', P && P.cost);
  row('length', m.length, 1, ' mm', 'down', P && P.length);
  const fb = $('#flags'); fb.innerHTML = '';
  for (const f of S.a.soundness) {
    const d = el('div', { class: 'flag ' + (f.ok ? 'ok' : 'bad') }, fb);
    el('span', { class: 'dot' }, d);
    el('span', { text: f.label + (f.elements.length ? ` (element ${f.elements.map((i) => i + 1).join(', ')})` : '') }, d);
    const lim = f.sense === 'margin' ? 'margin ≥ 0' : (f.sense === 'min' ? `≥ ${fmt(f.limit, 2)}` : `≤ ${fmt(f.limit, 2)}`);
    el('span', { class: 'v', text: `${fmt(f.value, 2)}  (${lim})` }, d);
    if (!f.ok) el('span', { class: 'note', text: f.note }, d);
  }
  $('#barResult').innerHTML = '';
}

function renderAberr() {
  const A = S.a.seidel, box = $('#aberr'); box.innerHTML = ''; const N = S.a.metrics.elements;
  const per = ABER_ORDER.map((name) => { const j = A.names.indexOf(name); const v = new Array(N).fill(0); A.per_surface.forEach((r, s) => { const e = A.surface_element[s]; if (e >= 0) v[e] += r[j]; }); return [name, v, A.total[j]]; });
  const t = el('table', { class: 'ab' }, box); const hr = el('tr', {}, t); el('th', { text: '' }, hr);
  for (let e = 0; e < N; e++) el('th', { text: e + 1 }, hr); el('th', { text: 'sum' }, hr);
  for (const [name, v, tot] of per) {
    const r = el('tr', {}, t); el('td', { text: name }, r); const mx = Math.max(...v.map(Math.abs), 1e-9);
    v.forEach((x) => { const a = Math.min(1, Math.abs(x) / mx); const col = x > 0 ? `rgba(209,73,91,${0.12 + 0.55 * a})` : `rgba(47,111,222,${0.12 + 0.55 * a})`; el('td', { text: fmt(x, 0), style: `background:${col}` }, r); });
    el('td', { class: 'tot', text: fmt(tot, 0) }, r);
  }
  el('div', { class: 'hint', text: 'red / blue = opposite signs; big cells of opposite sign that cancel are the designed balances (and the sensitive spots).', style: 'margin-top:4px' }, box);
}

function glassSelect(value, onChange) {
  const s = el('select', {}); for (const g of S.glasses) { const o = el('option', { value: g.name, text: `${g.name}  ${g.nd.toFixed(3)}/${g.vd.toFixed(1)}${g.cut ? ' (cut)' : ''}` }, s); if (g.name === value) o.selected = true; }
  s.addEventListener('change', () => onChange(s.value)); return s;
}

function renderPresc() {
  const box = $('#presc'); box.innerHTML = ''; const t = el('table', { class: 'pr' }, box);
  const hr = el('tr', {}, t); ['#', 'R front', 'R back', 'thick', 'glass', 'air after'].forEach((h) => el('th', { text: h }, hr));
  let e = -1;
  S.p.sequence.forEach((it, ix) => {
    const r = el('tr', {}, t);
    if (it.stop) { r.className = 'stop'; el('td', { text: 'stop' }, r); el('td', {}, r); el('td', {}, r); el('td', {}, r); el('td', {}, r); const c = el('td', {}, r); if (it.air_after !== undefined) c.appendChild(num(it.air_after, (v) => edit(ix, 'air_after', v))); return; }
    e++; const ei = e; if (ei === S.sel) r.className = 'sel';
    const prevIt = S.p.sequence[ix - 1]; const fromPrev = !!(prevIt && !prevIt.stop && prevIt.cemented_to_next);
    el('td', { text: (fromPrev ? '⌒ ' : '') + (ei + 1) + (it.cemented_to_next ? ' ⌒' : ''), title: [fromPrev ? `cemented to element ${ei}` : '', it.cemented_to_next ? `cemented to element ${ei + 2}` : ''].filter(Boolean).join('; ') }, r);
    const td = (k) => { const c = el('td', {}, r); c.appendChild(num(it[k], (v) => edit(ix, k, v))); };
    td('radius_front'); td('radius_back'); td('thickness');
    el('td', {}, r).appendChild(glassSelect(it.glass, (g) => edit(ix, 'glass', g)));
    const c = el('td', {}, r); if (it.cemented_to_next) c.textContent = 'cemented'; else if (it.air_after !== undefined) c.appendChild(num(it.air_after, (v) => edit(ix, 'air_after', v))); else c.textContent = `${fmt(S.a.metrics.back_focus, 2)} (focus)`;
  });
}
function num(v, cb) {
  const i = el('input', { value: v === null ? 'flat' : fmt(v, 3) }); i.addEventListener('change', () => { const s = i.value.trim().toLowerCase(); cb(s === 'flat' || s === 'inf' ? null : parseFloat(s)); }); return i;
}
function edit(ix, key, v) {
  if (v !== null && Number.isNaN(v)) return;
  const p = clone(S.p); const it = p.sequence[ix]; it[key] = v;
  if (key === 'radius_back' && it.cemented_to_next && p.sequence[ix + 1]) p.sequence[ix + 1].radius_front = v;
  if (key === 'radius_front' && ix > 0 && p.sequence[ix - 1].cemented_to_next) p.sequence[ix - 1].radius_back = v;
  delete p.focus_shift_mm; analyse(p);
}

function renderElemBar() {
  const bar = $('#elemBar'); bar.innerHTML = '';
  if (S.sel < 0) { bar.classList.add('hidden'); return; } bar.classList.remove('hidden');
  const e = S.sel, ge = S.a.elements[e]; const seq = S.p.sequence.filter((it) => !it.stop); const it = seq[e];
  el('span', { class: 'title', text: `Element ${e + 1}` }, bar);
  el('span', { class: 'hint', text: `${ge.glass} · centre ${fmt(ge.centre, 1)} mm · edge ${fmt(ge.edge, 1)} mm · Ø ${fmt(ge.diam, 1)} · power ${fmt(ge.power_f, 2)}/f · bending ${fmt(ge.bending, 2)}` }, bar);
  const b = (label, move, extra = {}) => el('button', { class: 'small', text: label, on: { click: () => doMove(move, e, extra) } }, bar);
  b('Split', 'split'); b('Remove', 'remove'); b('Add element after', 'add');
  const idx = S.p.sequence.indexOf(it); const nxt = S.p.sequence[idx + 1];
  const prv = S.p.sequence[idx - 1]; const fromPrev = !!(prv && !prv.stop && prv.cemented_to_next);
  if (fromPrev || it.cemented_to_next) el('span', { class: 'hint', text: [fromPrev ? `cemented to element ${e}` : '', it.cemented_to_next ? `cemented to element ${e + 2}` : ''].filter(Boolean).join(' and ') }, bar);
  if (it.cemented_to_next) b('Un-cement from next', 'uncement'); else if (nxt && !nxt.stop && e < seq.length - 1) b('Cement to next', 'cement');
  if (fromPrev) el('button', { class: 'small', text: 'Un-cement from previous', on: { click: () => doMove('uncement', e - 1, {}) } }, bar);
  el('span', { class: 'hint', text: 'glass:' }, bar); bar.appendChild(glassSelect(it.glass, (g) => doMove('glass', e, { glass: g })));
}

async function doMove(move, e, extra) {
  if (['add', 'remove', 'cement', 'split', 'uncement'].includes(move)) {
    // structure edits run as a job: tried several ways, finished like the model's search, best kept, then polished
    runJob('/api/move', Object.assign({ prescription: S.p, move, element: e }, extra), move, (res) => {
      setAnalysis(res.analysis); status(`${move} done: kept "${res.how}" (best of ${res.tried} versions), then polished`);
    });
    return;
  }
  status(`${move}…`);
  try {
    const a = await api('/api/move', Object.assign({ prescription: S.p, move, element: e }, extra));
    setAnalysis(a); status(`${move} done`);
    if ($('#autoPolish').checked) polish();
  } catch (err) { status('error: ' + err.message); alert(err.message); }
}

function respec(fno) {
  if (!(fno > 0.5)) return;
  runJob('/api/respec', { prescription: S.p, f_number: fno }, `changing to f/${fno}`, (res) => {
    setAnalysis(res.analysis); const st = res.log.steps;
    status(`f-number changed in ${st.length} steps: ` + st.map((x) => `f/${x.f_number.toFixed(2)} headroom ${x.headroom.toFixed(2)}`).join(', ') + (st.length && st[st.length - 1].headroom < 1 ? '. Below the bar: try Explore at a higher τ (more elements).' : ''));
  });
}

function polish() { runJob('/api/polish', { prescription: S.p, iters: 20 }, 'polishing', (res) => setAnalysis(res.analysis)); }

// ------------------------------------------------------------------------------------------------ tau explore
function explore() {
  const tau = parseFloat($('#tau').value), engine = $('#engine').value; $('#cands').innerHTML = '';
  runJob('/api/explore', { prescription: S.p, tau, engine, n: 8, seed: Math.floor(Math.random() * 1e6) }, `exploring at τ = ${tau.toFixed(2)}`, (res) => {
    const box = $('#cands'); box.innerHTML = '';
    const b = res.base.metrics;
    el('div', { class: 'hint', style: 'grid-column:1/3', text: `${res.worked} of ${res.tried} candidates polished (${res.engine} engine). Current: headroom ${fmt(b.mtf_headroom, 2)}, ${b.elements} elements, ${res.base.flags.length} soundness flags. Click one to use it (Undo goes back).` }, box);
    for (const c of res.candidates) {
      const d = el('div', { class: 'cand' }, box); const sv_ = sv('svg', {}, d); setTimeout(() => drawSection(sv_, c.section, { rays: false }), 0);
      el('div', { class: 't', text: c.label }, d);
      const dh = c.metrics.mtf_headroom - b.mtf_headroom;
      el('div', { class: 'n', html: `headroom <b class="${dh >= 0 ? 'better' : 'worse'}">${fmt(c.metrics.mtf_headroom, 2)}</b> · ${c.metrics.elements} el. · ${fmt(c.metrics.mass_g, 0)} g · ${c.flags.length ? '<span class="worse">' + c.flags.join(', ') + '</span>' : '<span class="better">sound</span>'}` }, d);
      d.addEventListener('click', () => { const p = c.prescription; p.name = (S.p.name || 'lens') + ' · ' + c.label; analyse(p); });
    }
    if (!res.candidates.length) el('div', { class: 'hint', text: 'No candidate survived the polish. Try another τ.' }, box);
  });
}

// ------------------------------------------------------------------------------------------------ library
function renderLib(filter = '') {
  const box = $('#libList'); box.innerHTML = ''; const f = filter.toLowerCase().split(/\s+/).filter(Boolean); let g = null;
  for (const it of S.lib) {
    const hay = `${it.name} ${it.group} ${it.layout} ${it.N} el ${it.f} mm f/${it.fno}`.toLowerCase();
    if (f.some((w) => !hay.includes(w.replace('mm', '')))) continue;
    if (it.group !== g) { g = it.group; el('div', { class: 'libgroup', text: g }, box); }
    const d = el('div', { class: 'libitem' }, box);
    el('div', { html: `${it.name}` }, d);
    el('div', { class: 'm', text: `${it.flags && it.flags.length ? 'flags: ' + it.flags.join(', ') + ' · ' : ''}${it.headroom ? 'headroom ' + fmt(it.headroom, 2) : ''}` }, d);
    d.addEventListener('click', async () => { $('#drawer').classList.add('hidden'); const p = await api('/api/lens/' + it.id); S.undo = []; S.redo = []; S.prev = null; S.a = null; S.p = null; analyse(p, false); });
  }
}

// ------------------------------------------------------------------------------------------------ boot
async function boot() {
  const lk = $('#locks'); for (const n of LOCKS) { const l = el('label', {}, lk); const i = el('input', { type: 'checkbox', value: n }, l); i.checked = LOCK_DEFAULT.has(n); l.appendChild(document.createTextNode(' ' + n)); }
  $('#tau').addEventListener('input', () => { $('#tauVal').textContent = parseFloat($('#tau').value).toFixed(2); }); $('#tauVal').textContent = '0.40';
  $('#btnPolish').addEventListener('click', polish);
  $('#hold').addEventListener('input', () => { $('#holdVal').textContent = Math.pow(3, parseFloat($('#hold').value)).toFixed(1) + 'x'; });
  $('#btnRespec').addEventListener('click', () => respec(parseFloat($('#newFno').value)));
  $('#btnBf').addEventListener('click', async () => {
    const lo = parseFloat($('#bfMin').value), hiS = $('#bfMax').value.trim(), hi = hiS === '' ? null : parseFloat(hiS);
    if (!(lo >= 0) || (hi !== null && !(hi > lo))) { alert('back focus: give a minimum, and a maximum above it (or leave the maximum blank)'); return; }
    const p = JSON.parse(JSON.stringify(S.p)); p.back_focus_min = lo; p.back_focus_max = hi; delete p.focus_shift_mm;
    await analyse(p); if ($('#autoPolish').checked) polish();
  }); $('#btnExplore').addEventListener('click', explore);
  $('#btnUndo').addEventListener('click', undo); $('#btnRedo').addEventListener('click', redo);
  $('#btnCancel').addEventListener('click', () => S.job && api('/api/cancel', { job: S.job }));
  $('#showRays').addEventListener('change', renderSection);
  $('#btnLibrary').addEventListener('click', () => { $('#drawer').classList.remove('hidden'); $('#libSearch').focus(); });
  $('#btnCloseDrawer').addEventListener('click', () => $('#drawer').classList.add('hidden'));
  $('#libSearch').addEventListener('input', (e) => renderLib(e.target.value));
  $('#btnFromSpec').addEventListener('click', async () => {
    $('#drawer').classList.add('hidden'); status('finding a start…');
    try {
      const r = await api('/api/fromspec', { focal_length: +$('#sf').value, f_number: +$('#sn').value, elements: $('#se').value ? +$('#se').value : null, layout: $('#sl').value, engine: $('#engine').value });
      S.undo = []; S.redo = []; S.prev = null; S.a = null; setAnalysis(r.analysis, false);
      status(`start from ${r.source}${r.from_name ? ': ' + r.from_name : ''}. Polish it next (scaled lenses need it).`);
      if (r.open_to) respec(r.open_to);
    } catch (e) { status('error: ' + e.message); }
  });
  $('#btnSave').addEventListener('click', () => {
    const b = new Blob([JSON.stringify(S.p, null, 1)], { type: 'application/json' }); const a = el('a', { href: URL.createObjectURL(b), download: ((S.p.name || 'lens').replace(/[^\w.-]+/g, '_')) + '.json' }); a.click();
  });
  $('#btnOpenFile').addEventListener('click', () => $('#fileInput').click());
  $('#fileInput').addEventListener('change', async (e) => { const f = e.target.files[0]; e.target.value = ''; if (f) openFile(f); });
  document.addEventListener('dragover', (e) => e.preventDefault());
  document.addEventListener('drop', (e) => { e.preventDefault(); const f = e.dataTransfer.files[0]; if (f) openFile(f); });
  $('#btnBar').addEventListener('click', async () => {
    $('#barResult').textContent = 'checking with the package (1,024 rays)…';
    try {
      const r = await api('/api/barcheck', { prescription: S.p });
      if (!r.available) { $('#barResult').textContent = r.message; return; }
      $('#barResult').innerHTML = ['lj19', 'lj17', 'lj17r', 'lj16'].filter((b) => r[b]).map((b) => `<b>${b}</b>: ${r[b].level} (headroom ${fmt(r[b].headroom, 2)})${r[b].failed.length ? ' · fails: ' + r[b].failed.map((x) => x.rule).join('; ') : ''}`).join('<br>');
    } catch (e) { $('#barResult').textContent = e.message; }
  });
  document.addEventListener('keydown', (e) => { if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'z') { e.preventDefault(); e.shiftKey ? redo() : undo(); } });
  window.addEventListener('resize', () => render());
  [S.glasses, S.status, S.lib] = await Promise.all([api('/api/glasses'), api('/api/status'), api('/api/library')]);
  $('#engineInfo').textContent = S.status.model.message;
  fillNets();
  document.querySelector('.brand').textContent = `Lens design · build ${S.status.build || '?'}`;
  if (!S.status.model.available) { $('#engine').querySelector('option[value=model]').disabled = true; }
  if (!S.status.aimed) { const o = $('#engine').querySelector('option[value=aimed]'); o.disabled = true; o.textContent += ' (needs torch)'; }
  else $('#engine').value = 'aimed';
  if (!S.status.barcheck) { $('#btnBar').title = 'needs torch installed (exact package check)'; }
  renderLib();
  const p = await api('/api/lens/1'); analyse(p, false);
}
boot();

// ------------------------------------------------------------------------------------------------ which network
function fillNets() {
  const N = (S.status && S.status.model && S.status.model.nets) || [];
  for (const id of ['#netSel', '#netSel2']) {
    const s = $(id); s.innerHTML = '';
    if (N.length < 2) { s.classList.add('hidden'); continue; }
    s.classList.remove('hidden');
    for (const n of N) { const o = el('option', { value: n.key, text: `${n.key} (${n.file})` }, s); if (n.selected) o.selected = true; }
  }
}
for (const id of ['#netSel', '#netSel2']) $(id).addEventListener('change', async (e) => {
  try {
    const st = await api('/api/net', { key: e.target.value }); S.status.model = st; $('#engineInfo').textContent = st.message; fillNets();
    if (typeof genInfo === 'function') genInfo(); status(`network: ${st.key}`);
  } catch (err) { status('error: ' + err.message); }
});

// ------------------------------------------------------------------------------------------------ open a file (.json or Zemax .zmx)
async function openFile(f) {
  try {
    if (/\.(zmx|zda|zar)$/i.test(f.name)) {
      const buf = new Uint8Array(await f.arrayBuffer()); let bin = '';
      for (let i = 0; i < buf.length; i += 0x8000) bin += String.fromCharCode.apply(null, buf.subarray(i, i + 0x8000));
      status(`reading ${f.name}…`);
      const r = await api('/api/import', { name: f.name, data: btoa(bin) });
      S.undo = []; S.redo = []; S.prev = null; S.a = null; S.p = null; await analyse(r.prescription, false); showPage('design');
      status(`opened ${f.name} (Zemax)` + (r.notes.length ? ': ' + r.notes.join('; ') : ''));
      if (r.notes.length) alert(`Opened ${f.name}.\n\n` + r.notes.join('\n'));
    } else { const p = JSON.parse(await f.text()); analyse(p.prescription || p); }
  } catch (err) { status('error: ' + err.message); alert(`Could not open ${f.name}: ${err.message}`); }
}
