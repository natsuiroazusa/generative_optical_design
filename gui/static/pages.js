// Extra pages: aberrations, near focus, bokeh (and the vignetting card). Loaded after app.js.
'use strict';
const PG = { page: 'design', key: { aber: null, near: null, bokeh: null }, data: {} };
const LINE_COL = { d: '#2a9d5c', F: '#2f6fde', C: '#d1495b', g: '#8e44ad' };
const FLD_COL = ['#1f3f7a', '#1b998b', '#e07a1f'];

// generic line chart: series = [{x, y, col, dash, w, label}]
function chart(svg, o) {
  svg.innerHTML = ''; const W = svg.clientWidth || 500, Hh = svg.clientHeight || 260, ml = 52, mr = o.legend ? 110 : 14, mt = 10, mb = 34;
  svg.setAttribute('viewBox', `0 0 ${W} ${Hh}`);
  const all = (k) => o.series.flatMap((s) => s[k].filter((v) => v !== null && Number.isFinite(v)));
  let [x0, x1] = o.xlim || [Math.min(...all('x')), Math.max(...all('x'))]; let [y0, y1] = o.ylim || [Math.min(...all('y')), Math.max(...all('y'))];
  if (o.zeroX) { x0 = Math.min(x0, 0); x1 = Math.max(x1, 0); } if (o.zeroY) { y0 = Math.min(y0, 0); y1 = Math.max(y1, 0); }
  if (o.symX) { const m = Math.max(Math.abs(x0), Math.abs(x1)); x0 = -m; x1 = m; } if (o.symY) { const m = Math.max(Math.abs(y0), Math.abs(y1)); y0 = -m; y1 = m; }
  if (!(x1 > x0)) { x0 -= 1; x1 += 1; } if (!(y1 > y0)) { y0 -= 1; y1 += 1; }
  const px = (x1 - x0) * 0.04, py = (y1 - y0) * 0.06; if (!o.xlim) { x0 -= px; x1 += px; } if (!o.ylim) { y0 -= py; y1 += py; }
  const X = (v) => ml + (W - ml - mr) * (v - x0) / (x1 - x0), Y = (v) => mt + (Hh - mt - mb) * (1 - (v - y0) / (y1 - y0));
  const ax = sv('g', { class: 'axis' }, svg);
  const ticks = (a, b) => { const st = niceStep((b - a) / 5); const out = []; for (let v = Math.ceil(a / st) * st; v <= b + 1e-9; v += st) out.push(Math.abs(v) < st * 1e-6 ? 0 : v); return [out, st]; };
  const [yt, ys] = ticks(y0, y1); const [xt, xs] = ticks(x0, x1); const dg = (st) => Math.max(0, -Math.floor(Math.log10(st) + 1e-9));
  yt.forEach((v) => { sv('line', { x1: ml, x2: W - mr, y1: Y(v), y2: Y(v), 'stroke-opacity': v === 0 ? 0.9 : 0.35 }, ax); sv('text', { x: ml - 5, y: Y(v) + 3, 'text-anchor': 'end' }, ax).textContent = v.toFixed(dg(ys)); });
  xt.forEach((v) => { sv('line', { x1: X(v), x2: X(v), y1: mt, y2: Hh - mb, 'stroke-opacity': v === 0 ? 0.9 : 0.2 }, ax); sv('text', { x: X(v), y: Hh - mb + 14, 'text-anchor': 'middle' }, ax).textContent = v.toFixed(dg(xs)); });
  sv('text', { x: (ml + W - mr) / 2, y: Hh - 4, 'text-anchor': 'middle' }, ax).textContent = o.xlabel || '';
  sv('text', { x: 12, y: (mt + Hh - mb) / 2, transform: `rotate(-90 12 ${(mt + Hh - mb) / 2})`, 'text-anchor': 'middle' }, ax).textContent = o.ylabel || '';
  for (const s of o.series) {
    let d = '', pen = false;
    s.x.forEach((xv, i) => { const yv = s.y[i]; if (xv === null || yv === null || !Number.isFinite(xv) || !Number.isFinite(yv)) { pen = false; return; } d += `${pen ? 'L' : 'M'}${X(xv).toFixed(1)},${Y(Math.min(Math.max(yv, y0), y1)).toFixed(1)}`; pen = true; });
    sv('path', { d, fill: 'none', stroke: s.col || '#333', 'stroke-width': s.w || 1.8, 'stroke-dasharray': s.dash || '', opacity: s.op || 1 }, svg);
  }
  if (o.legend) {
    let y = mt + 8; for (const [lab, col, dash] of o.legend) { sv('line', { x1: W - mr + 10, x2: W - mr + 30, y1: y, y2: y, stroke: col, 'stroke-width': 2, 'stroke-dasharray': dash || '' }, svg); sv('text', { x: W - mr + 35, y: y + 4, 'font-size': 11 }, svg).textContent = lab; y += 16; }
  }
  return { X, Y };
}
function niceStep(v) { const p = Math.pow(10, Math.floor(Math.log10(Math.max(v, 1e-12)))); for (const m of [1, 2, 2.5, 5, 10]) if (m * p >= v) return m * p; return 10 * p; }
function putImage(cv, b64, n) {
  const raw = atob(b64); const g = cv.getContext('2d'); const im = g.createImageData(n, n);
  for (let i = 0, j = 0; i < n * n; i++, j += 3) { im.data[i * 4] = raw.charCodeAt(j); im.data[i * 4 + 1] = raw.charCodeAt(j + 1); im.data[i * 4 + 2] = raw.charCodeAt(j + 2); im.data[i * 4 + 3] = 255; }
  g.putImageData(im, 0, 0);
}

// ------------------------------------------------------------------------------------------------ tabs
function showPage(pg) {
  PG.page = pg; document.querySelectorAll('#tabs button').forEach((b) => b.classList.toggle('on', b.dataset.page === pg));
  document.querySelectorAll('.page').forEach((d) => d.classList.toggle('hidden', d.id !== 'page-' + pg));
  refreshPage();
}
function lensKey() { return S.p ? JSON.stringify(S.p) : null; }
async function refreshPage() {
  const pg = PG.page; if (pg === 'design' || !S.p) { if (pg === 'design') render(); return; }
  if (pg === 'gen' || pg === 'about') return;
  const key = lensKey() + (pg === 'bokeh' ? '|' + $('#bkBlur').value : '');
  if (PG.key[pg] === key) return;
  const path = { aber: '/api/aberrations', near: '/api/nearfocus', bokeh: '/api/bokeh' }[pg];
  status(`computing ${pg === 'aber' ? 'aberrations' : pg === 'near' ? 'the near-focus region' : 'bokeh'}…`);
  try {
    const body = { prescription: S.p }; if (pg === 'bokeh') body.blur_pct = parseFloat($('#bkBlur').value);
    const t0 = performance.now(); const d = await api(path, body); PG.data[pg] = d; PG.key[pg] = key;
    ({ aber: renderAberPage, near: renderNearPage, bokeh: renderBokehPage })[pg](d); status(`ready (${((performance.now() - t0) / 1000).toFixed(1)} s)`);
  } catch (e) { status('error: ' + e.message); }
}

// ------------------------------------------------------------------------------------------------ aberrations page
function renderAberPage(A) {
  const um = (v) => v === null ? null : v * 1000;
  chart($('#chLSA'), { xlabel: 'focus shift (µm)', ylabel: 'pupil height (fraction)', zeroX: true, ylim: [0, 1.02],
    series: ['d', 'F', 'C', 'g'].map((w) => ({ x: A.lsa[w].map(um), y: A.lsa.rho, col: LINE_COL[w], w: w === 'd' ? 2.2 : 1.5 })),
    legend: [['d 588 nm', LINE_COL.d], ['F 486 nm', LINE_COL.F], ['C 656 nm', LINE_COL.C], ['g 436 nm', LINE_COL.g]] });
  const d = A.lsa.d.map(um).filter((v) => v !== null); const zone = Math.min(...d), rim = d[d.length - 1];
  const fd = A.lsa.F.map(um), cd = A.lsa.C.map(um); const i7 = Math.round(0.7 * (A.lsa.rho.length - 1));
  $('#txtLSA').textContent = `d: rim ${fmt(rim, 0)} µm, extreme zone ${fmt(zone, 0)} µm (${rim < 0 ? 'under' : 'over'}-corrected at the rim). Spherochromatism F − C at the rim ${fmt(fd[fd.length - 1] - cd[cd.length - 1], 0)} µm, at 0.7 pupil ${fmt(fd[i7] - cd[i7], 0)} µm.`;
  const lines = { g: 435.8, F: 486.1, d: 587.6, C: 656.3 };
  chart($('#chSec'), { xlabel: 'wavelength (nm)', ylabel: 'focus shift (µm)', zeroY: true, series: [{ x: A.secondary.nm, y: A.secondary.um, col: '#444', w: 2 }].concat(
    Object.entries(lines).map(([k, v]) => ({ x: [v, v], y: [Math.min(...A.secondary.um), Math.max(...A.secondary.um)], col: LINE_COL[k], dash: '2 3', w: 1 }))) });
  const at = (nm) => { const i = A.secondary.nm.findIndex((v) => v >= nm); return A.secondary.um[Math.max(0, i)]; };
  $('#txtSec').textContent = `F − C ${fmt(at(486) - at(656), 0)} µm (primary colour), d vs mean of F and C ${fmt(-(at(486) + at(656)) / 2, 0)} µm (secondary spectrum), g ${fmt(at(436), 0)} µm. Blur on the sensor ≈ focus spread / f-number ≈ ${fmt((Math.max(...A.secondary.um) - Math.min(...A.secondary.um)) / A.fno, 0)} µm over 430–680 nm.`;
  const fb = $('#fans'); fb.innerHTML = '';
  A.fans.forEach((f) => {
    const box = el('div', {}, fb); el('div', { class: 'hint', text: f.q === 0 ? 'axis' : `${f.q} field` }, box);
    const s1 = sv('svg', {}, box); const all = ['d', 'F', 'C'].flatMap((w) => f.tan[w].concat(f.sag[w])).filter((v) => v !== null); const m = Math.max(5, ...all.map(Math.abs));
    setTimeout(() => {
      const ser = []; ['d', 'F', 'C'].forEach((w) => { ser.push({ x: f.pupil.map((p) => p - 1.15), y: f.tan[w], col: LINE_COL[w] }); ser.push({ x: f.pupil.map((p) => p + 1.15), y: f.sag[w], col: LINE_COL[w], dash: '5 3' }); });
      chart(s1, { xlabel: 'pupil: tangential | sagittal', ylabel: 'ray error (µm)', ylim: [-m * 1.05, m * 1.05], xlim: [-2.3, 2.3], series: ser });
    }, 0);
  });
  const fo = A.focus_um; const F = A.field;
  chart($('#chAst'), { xlabel: 'focus (µm)', ylabel: 'image height (mm)', zeroX: true, series: [
    { x: F.tan.map(um), y: F.h, col: '#1f3f7a', w: 2 }, { x: F.sag.map(um), y: F.h, col: '#1f3f7a', dash: '6 4', w: 2 }, { x: [fo, fo], y: [0, F.h[F.h.length - 1]], col: '#999', dash: '2 3', w: 1 }],
    legend: [['tangential', '#1f3f7a'], ['sagittal', '#1f3f7a', '6 4']] });
  const n = F.h.length - 1; $('#txtAst').textContent = `corner: tangential ${fmt(um(F.tan[n]), 0)} µm, sagittal ${fmt(um(F.sag[n]), 0)} µm, astigmatic difference ${fmt(um(F.tan[n] - F.sag[n]), 0)} µm; at 0.7 field ${fmt(um(F.tan[14] - F.sag[14]), 0)} µm.`;
  chart($('#chLat'), { xlabel: 'image height (mm)', ylabel: 'µm from d', zeroY: true, series: [{ x: F.h, y: F.latF, col: LINE_COL.F, w: 2 }, { x: F.h, y: F.latC, col: LINE_COL.C, w: 2 }, { x: F.h, y: F.latg, col: LINE_COL.g, w: 1.5 }],
    legend: [['F − d', LINE_COL.F], ['C − d', LINE_COL.C], ['g − d', LINE_COL.g]] });
  $('#txtLat').textContent = `corner F − C ${fmt(F.latF[n] - F.latC[n], 1)} µm, g − d ${fmt(F.latg[n], 1)} µm (full-frame scale).`;
  chart($('#chDist'), { xlabel: 'image height (mm)', ylabel: 'distortion (%)', zeroY: true, series: [{ x: F.h, y: F.distortion, col: '#333', w: 2 }] });
  const dm = F.distortion; let ext = 0; dm.forEach((v) => { if (Math.abs(v) > Math.abs(ext)) ext = v; });
  $('#txtDist').textContent = `corner ${fmt(dm[n], 2)} %, largest ${fmt(ext, 2)} %${(dm.some((v) => v > 0.05) && dm.some((v) => v < -0.05)) ? ' (wavy: changes sign over the field)' : ''}.`;
  renderVig(A.vignetting);
  const sb = $('#seidelSums'); sb.innerHTML = ''; const t = el('table', { class: 'sums' }, sb);
  A.seidel.forEach((r) => { const tr = el('tr', {}, t); el('td', { text: r.name }, tr); el('td', { class: 'v', text: fmt(r.total, 1) + ' µm' }, tr); });
}
function renderVig(V) {
  if (!V) return;
  chart($('#chVig'), { xlabel: 'image height (mm)', ylabel: 'EV', ylim: [Math.min(-1, Math.min(...V.ri_ev) - 0.2), 0.1], series: [
    { x: V.h, y: V.ri_ev, col: '#333', w: 2.2 }, { x: V.h, y: V.pupil_area.map((a) => Math.log2(Math.max(a, 1e-4))), col: '#e07a1f', w: 1.6 },
    { x: V.h, y: V.cos4.map((a) => Math.log2(a)), col: '#999', dash: '3 3', w: 1.2 }, { x: V.h, y: V.bar_pupil.map((a) => Math.log2(a)), col: '#2f6fde', dash: '6 3', w: 1.2 }],
    legend: [['illumination', '#333'], ['pupil left', '#e07a1f'], ['cos⁴ alone', '#999', '3 3'], ["bar's pupil", '#2f6fde', '6 3']] });
  const n = V.h.length - 1, i7 = Math.round(0.7 * n);
  $('#txtVig').textContent = `corner ${fmt(V.ri_ev[n], 2)} EV (${fmt(V.ri[n] * 100, 0)}%), 0.7 field ${fmt(V.ri_ev[i7], 2)} EV; pupil left at the corner ${fmt(V.pupil_area[n] * 100, 0)}%. The apertures are the clear apertures the bar sizes for its assumed corner pupil (0.45 × 0.8), so this is the vignetting the bar allowed.`;
  const fb = $('#foot'); fb.innerHTML = '';
  (V.footprints || []).forEach((f) => {
    const d = el('div', {}, fb); const cv = el('canvas', { width: 90, height: 90 }, d); el('span', { text: f.q === 0 ? 'axis' : `${f.q}` }, d);
    const g = cv.getContext('2d'); const s = 45 / V.pupil_r; g.fillStyle = '#e07a1f';
    for (let i = 0; i < f.x.length; i++) g.fillRect(45 + f.x[i] * s - 0.8, 45 - f.y[i] * s - 0.8, 1.6, 1.6);
    g.strokeStyle = '#999'; g.setLineDash([2, 2]); g.beginPath(); g.arc(45, 45, s, 0, 2 * Math.PI); g.stroke();
  });
}

// ------------------------------------------------------------------------------------------------ near focus page
function renderNearPage(N) {
  const fi = parseInt($('#tfFreq').value, 10); const ser = [];
  N.through.forEach((t, k) => { ser.push({ x: N.dz, y: t.tan[fi], col: FLD_COL[k], w: 2 }); ser.push({ x: N.dz, y: t.sag[fi], col: FLD_COL[k], dash: '6 4', w: 2 }); });
  const g = chart($('#chTF'), { xlabel: 'sensor position (µm; + = farther from the lens)', ylabel: 'contrast', ylim: [0, 1], series: ser, legend: [['axis', FLD_COL[0]], ['0.7 field', FLD_COL[1]], ['corner', FLD_COL[2]]] });
  const pk = N.through.map((t) => { let b = 0; t.tan[fi].forEach((v, i) => { if (v > t.tan[fi][b]) b = i; }); let c = 0; t.sag[fi].forEach((v, i) => { if (v > t.sag[fi][c]) c = i; }); return [N.dz[b], N.dz[c]]; });
  $('#txtTF').textContent = `Best focus at ${N.freqs[fi]} lp/mm (t / s): axis ${fmt(pk[0][0], 0)} / ${fmt(pk[0][1], 0)} µm, 0.7 field ${fmt(pk[1][0], 0)} / ${fmt(pk[1][1], 0)} µm, corner ${fmt(pk[2][0], 0)} / ${fmt(pk[2][1], 0)} µm. Asymmetry about the peak shows spherical aberration (focus shift when stopping down) and its bokeh side.`;
  renderNF();
  const box = $('#nfGrid'); box.innerHTML = ''; const cols = N.grid_dz.length; box.style.gridTemplateColumns = `70px repeat(${cols}, 1fr)`;
  el('div', {}, box); N.grid_dz.forEach((dz) => el('div', { class: 'lab', text: `${dz > 0 ? '+' : ''}${fmt(dz, 0)} µm` }, box));
  N.grid.forEach((row) => {
    el('div', { class: 'lab', text: row.q === 0 ? 'axis' : `${row.q} field` }, box);
    row.cells.forEach((c) => { const cv = el('canvas', { width: N.img_n, height: N.img_n }, box); putImage(cv, c.img, N.img_n); });
  });
  el('div', { class: 'hint', style: `grid-column: 1 / ${cols + 2}`, text: `each image ${fmt(2 * N.grid_half_um, 0)} µm wide; brightness per image (each scaled to its own peak).` }, box);
}
function renderNF() {
  const N = PG.data.near; if (!N) return; const k = parseInt($('#nfPlane').value, 10); const P = N.field_mtf[k];
  $('#nfPlaneVal').textContent = `${N.planes[k] > 0 ? '+' : ''}${fmt(N.planes[k], 0)} µm`;
  const ser = []; N.freqs.forEach((f, j) => { ser.push({ x: N.field_h, y: P.tan[j], col: FREQ_COL[f], w: 2 }); ser.push({ x: N.field_h, y: P.sag[j], col: FREQ_COL[f], dash: '6 4', w: 2 }); });
  const Z = N.field_mtf[4]; N.freqs.forEach((f, j) => { ser.unshift({ x: N.field_h, y: Z.tan[j], col: '#bbb', w: 1 }); });
  chart($('#chNF'), { xlabel: 'image height (mm)', ylabel: 'contrast', ylim: [0, 1], series: ser, legend: N.freqs.map((f) => [`${f} lp/mm`, FREQ_COL[f]]).concat([['at focus (t)', '#bbb']]) });
}

// ------------------------------------------------------------------------------------------------ bokeh page
function renderBokehPage(B) {
  const box = $('#bkGrid'); box.innerHTML = ''; const nf = B.fields.length; box.style.gridTemplateColumns = `90px repeat(${nf}, 1fr)`;
  el('div', {}, box); B.fields.forEach((c) => el('div', { class: 'lab', text: c.q === 0 ? 'centre' : (c.q === 1 ? 'corner' : `${c.q} field`) }, box));
  for (const side of ['back', 'front']) {
    el('div', { class: 'lab', text: side === 'back' ? 'background (behind)' : 'foreground (in front)' }, box);
    B.fields.forEach((c) => { const cv = el('canvas', { width: B.n, height: B.n }, box); putImage(cv, c[side].img, B.n); cv.title = `shape ${fmt(c[side].shape, 2)} (1 = round) · light ${fmt(c[side].light * 100, 0)}%`; });
  }
  const C = B.fields[nf - 1];
  $('#txtBk').textContent = `Disc ${fmt(B.disc_um, 0)} µm on axis (${B.blur_pct}% of the diagonal; sensor moved ${fmt(B.delta_mm * 1000, 0)} µm). Corner disc: ${fmt(C.back.shape, 2)} round (cat's eye), ${fmt(C.back.light * 100, 0)}% of the axis light. Rim / centre brightness on axis: background ${fmt(B.profile.back.rim_to_centre, 2)}, foreground ${fmt(B.profile.front.rim_to_centre, 2)} (above 1 = bright outline, below 1 = soft edge; spherical aberration makes one side bright-rimmed and the other soft).`;
  chart($('#chBk'), { xlabel: 'radius (fraction of the disc)', ylabel: 'brightness (1 = mean)', xlim: [0, 1.15], ylim: [0, Math.max(2, ...B.profile.back.v, ...B.profile.front.v) * 1.05],
    series: [{ x: B.profile.back.r, y: B.profile.back.v, col: '#1f3f7a', w: 2 }, { x: B.profile.front.r, y: B.profile.front.v, col: '#e07a1f', w: 2 }], legend: [['background', '#1f3f7a'], ['foreground', '#e07a1f']] });
}

// ------------------------------------------------------------------------------------------------ boot
document.querySelectorAll('#tabs button').forEach((b) => b.addEventListener('click', () => showPage(b.dataset.page)));
$('#tfFreq').addEventListener('change', () => PG.data.near && renderNearPage(PG.data.near));
$('#nfPlane').addEventListener('input', renderNF);
$('#bkBlur').addEventListener('input', () => { $('#bkBlurVal').textContent = `${$('#bkBlur').value}% of the diagonal`; });
$('#bkBlurVal').textContent = `${$('#bkBlur').value}% of the diagonal`;
$('#btnBokeh').addEventListener('click', refreshPage);
