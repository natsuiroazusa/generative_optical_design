// Reviewer build: generation page, export, notes, and the "How it's computed" page. Loaded after pages.js.
'use strict';

// ------------------------------------------------------------------------------------------------ export
$('#exportFmt').addEventListener('change', async (e) => {
  const fm = e.target.value; e.target.value = ''; if (!fm || !S.p) return;
  try {
    const r = await api('/api/export', { prescription: Object.assign({}, S.p, { notes: $('#noteText').value || undefined }), format: fm });
    const b = new Blob([r.text], { type: 'text/plain' }); const a = el('a', { href: URL.createObjectURL(b), download: r.filename }); a.click();
    status(`exported ${r.filename}`);
  } catch (err) { status('export failed: ' + err.message); }
});

// ------------------------------------------------------------------------------------------------ notes
let NOTE_KEY = null;
async function loadNote() {
  if (!S.p) return;
  try {
    const r = await api('/api/notes', { prescription: S.p, get: true }); NOTE_KEY = r.key;
    $('#noteText').value = r.note ? r.note.text : ''; if (r.note && r.note.reviewer) $('#noteWho').value = r.note.reviewer;
    $('#noteMsg').textContent = r.note ? `saved ${r.note.updated}` : (r.count ? `${r.count} lenses have notes` : '');
  } catch (e) { /* notes are optional */ }
}
$('#btnNote').addEventListener('click', async () => {
  try {
    const r = await api('/api/notes', { prescription: S.p, text: $('#noteText').value, reviewer: $('#noteWho').value });
    $('#noteMsg').textContent = `saved (${r.count} lenses have notes; file ${r.path})`; localStorage.setItem('lensReviewer', $('#noteWho').value);
  } catch (e) { $('#noteMsg').textContent = 'not saved: ' + e.message; }
});
$('#noteWho').value = localStorage.getItem('lensReviewer') || '';
const _render0 = render;
render = function () { _render0(); if (S.p && lensKey() !== NOTE_KEY_P) { NOTE_KEY_P = lensKey(); loadNote(); } };   // eslint-disable-line no-global-assign
let NOTE_KEY_P = null;

// ------------------------------------------------------------------------------------------------ generation
function genInfo() {
  const st = S.status && S.status.model;
  $('#genNet').textContent = st && st.available ? `network: ${st.label || st.message}. Raw samples as the network gives them, then the search's own finish.`
    : 'No network checkpoint is loaded, so generation is off. Put the network next to the GUI as gui/seqgen19_104M.pt (or start with --net path) and restart.';
  $('#btnGen').disabled = !(st && st.available);
}
function genCard(box, r, which) {
  const R = r[which]; const d = el('div', { class: 'gcard' }, box);
  const s1 = sv('svg', {}, d); setTimeout(() => drawSection(s1, R.section, { rays: false }), 0);
  s1.addEventListener('click', () => { const p = R.prescription; S.undo = []; S.redo = []; S.prev = null; S.a = null; S.p = null; analyse(p, false); showPage('design'); });
  el('div', { class: 't', html: `${{ raw: 'raw sample', finished: 'search finish', polished: 'GUI polish' }[which]} <span class="badge ${R.level}">${R.level}</span> · headroom ${fmt(R.metrics.mtf_headroom, 2)}` }, d);
  el('div', { class: 'n', text: `${R.metrics.elements} el. · ${fmt(R.metrics.mass_g, 0)} g · ${R.flags.length ? 'unsound: ' + R.flags.join(', ') : 'sound form'}` }, d);
  if (R.misses.length && R.level !== 'good') el('div', { class: 'n', text: 'misses: ' + R.misses.slice(0, 3).join('; ') }, d);
}
$('#btnGen').addEventListener('click', () => {
  const body = { focal_length: +$('#gf').value, f_number: +$('#gn').value, layouts: $('#gl').value, elements: +$('#gN').value || null, back_focus_min: parseFloat($('#gbf0').value) || 20, back_focus_max: $('#gbf1').value.trim() === '' ? null : parseFloat($('#gbf1').value), n_layouts: +$('#gnl').value || 3, n_per: +$('#gk').value, finish: $('#gfin').checked, polish: $('#gpol').checked ? 15 : 0, seed: Math.floor(Math.random() * 1e6) };
  $('#genGrid').innerHTML = ''; $('#genSum').textContent = '';
  runJob('/api/generate', body, 'generating', (res) => {
    const s = res.summary; const g = $('#genGrid'); g.innerHTML = '';
    $('#genSum').innerHTML = (res.outside ? `<div class="outside">${res.outside}</div>` : '') + `<b>${res.network}</b><br>${res.spec.f} mm f/${res.spec.fno}, back focus ${res.spec.bf_min}${res.spec.bf_max != null ? '-' + res.spec.bf_max : '+'} mm, layouts ${res.layouts.join(' ; ')}. ` +
      `Raw: ${s.traced} of ${s.asked} traced, ${s.raw_good} good and ${s.raw_look} look under lj17, ${s.raw_sound} sound form.` +
      (res.finish ? ` After the search's finish: ${s.fin_good} good, ${s.fin_look} look, ${s.fin_sound} sound.` : '') + (res.polish_iters ? ` After a ${res.polish_iters}-step exact polish: ${s.pol_good} good, ${s.pol_sound} sound.` : '') + ' Click a drawing to open that lens.' + (res.trial ? '<br>Tried one layout per element count (2 samples each, finished): ' + res.trial.map(t => `${t.elements} el. <code>${t.layout}</code> best ${t.best_level} (headroom ${fmt(t.best_headroom, 2)})`).join('; ') + '. Results below: the best ' + res.layouts.length + ', best lenses first.' : '');
    g.style.gridTemplateColumns = (res.finish && res.polish_iters) ? 'repeat(3, 1fr)' : 'repeat(4, 1fr)';
    for (const r of res.results) {
      if (!r.ok) { el('div', { class: 'gcard n', text: `${r.label}: ${r.error}` }, g); continue; }
      genCard(g, r, 'raw'); if (r.finished) genCard(g, r, 'finished'); if (r.polished) genCard(g, r, 'polished');
    }
  });
});

// ------------------------------------------------------------------------------------------------ how it's computed
$('#aboutText').innerHTML = `
<h2>How the numbers are computed</h2>
<p>Everything is computed on this computer with exact real-ray tracing (numpy), spherical surfaces only, object at infinity. The same rules are used by the
search that made the designs, and the GUI's numbers agree with that package's own judge (MTF figures to about 1e-5).</p>
<h3>Wavelengths and focus</h3>
<ul><li>d 587.6 nm, F 486.1 nm, C 656.3 nm, weighted 2 : 1 : 1 (0.5 / 0.25 / 0.25). The aberrations page also uses g 435.8 nm and a 430-680 nm sweep
(index from a 4-line dispersion fit of each SCHOTT glass).</li>
<li>One image plane for all fields, at the best weighted focus of the axis bundle (least squares over d, F, C).</li></ul>
<h3>MTF</h3>
<ul><li><b>Geometric MTF times the diffraction-limited MTF</b> of the f-number: the modulus of the mean phase of the ray intercepts (d, F, C weighted),
multiplied by the aberration-free MTF at the d line. Not a full wave-optics (Huygens) MTF: near the diffraction limit it is optimistic,
for strongly aberrated fields it is close.</li>
<li>Frequencies are <b>full-frame equivalent</b>: 10 / 20 / 40 lp/mm on a 21.63 mm half diagonal, rescaled to the lens's own image size.</li>
<li>Plotted as contrast vs image height (tangential solid, sagittal dashed).</li>
<li>The "MTF figure" is 30% x MTF(10) + 50% x MTF(20) + 20% x MTF(40), each azimuth separately.</li></ul>
<h3>Pupils and vignetting</h3>
<ul><li>The bar judges each field through an assumed vignetted pupil: axis 1 x 1, 0.7 field 0.75 (meridional) x 1 (sagittal), corner 0.45 x 0.8,
linear in between. Clear apertures are sized from the rays through those pupils, and every surface is clipped there.</li>
<li>The vignetting card traces a full, larger-than-paraxial pupil through those clear apertures: illumination = light through the apertures x
the image-side cos factors and the real chief-ray image area (distortion counts). So it shows the vignetting the bar allowed this design.</li></ul>
<h3>The bar (lj17) and soundness</h3>
<ul><li><b>Good</b> needs MTF figures above floors at the axis (0.5), 0.7 field (0.3), 0.9 field (0.2) and corner (0.15; sagittal eased to 0.08 for
fast wides), 20 lp/mm alone at least 0.08 at 0.9 field and corner, lateral colour at most 10 µm (more for wides, up to 35 µm at 24 mm),
axial colour blur at most 80 µm, distortion within 1.5% (up to 3% at 24 mm), and construction rules: glass centre at least 5% of the
clear diameter (0.8-1.2 mm), edge at least max(0.8 mm, 2.5% of the diameter), diameter / centre at most 35, air gaps not negative,
room for the iris, glass depth and shape factor within real lenses' 95th percentile. <b>Look</b> is a looser level of the same rules.
Limits come from 238 real lenses (rebuilds of patent examples) and are written up in docs/BAR_LJ17.md.</li>
<li>Sound-form flags compare each design with the 95th percentile of real lenses at its f-number: thickness / diameter, bending,
total element power, rim slope (wides), glass mass vs real lenses of the spec.</li>
<li>Glass: the 112-glass SCHOTT subset the search uses; cost index = glass volume x catalogue price class.</li></ul>
<h3>Where the designs come from</h3>
<ul><li><b>Library, "lookjob14"</b>: designs of an earlier network round, each polished by the search; 283 of thousands were kept (good under
the older lj16 bar and sound by the form check), so they are the top slice, not typical output.</li>
<li><b>Generate</b>: raw samples of the newest network (named on that page), judged as they come out; the optional polish is the GUI's own
local optimiser (same glasses and layout).</li>
<li><b>Real</b>: a few published patent examples read by OCR and checked against the patent's stated focal length and back focus
(public record).</li></ul>
<h3>What is not modelled</h3>
<ul><li>Aspheres, close focus (bokeh is the lens at infinity focus with the sensor moved), tolerances, ghosts and flare, coatings, mechanical
vignetting beyond the clear apertures, polychromatic diffraction, sensor cover glass.</li></ul>
<h3>Export</h3>
<ul><li>Zemax .zmx and CODE V .seq: entrance pupil f / N, fields 0 / 0.7 / 0.9 / 1.0 of the half angle, d/F/C 1 : 2 : 1 with d primary, vignetting
factors set to the pupils above, semi-diameters = clear apertures, image at the GUI's focus. The plain table has every number.</li></ul>`;

genInfo();
setTimeout(genInfo, 1500);

// trained-range note next to the spec inputs (lookjob15 / Job B: 21-135 mm, f/1.4-f/8, full-frame field)
function genRange() {
  const f = +$('#gf').value, n = +$('#gn').value, w = [];
  if (f < 21 || f > 135) w.push(`${f} mm is outside the trained 21-135 mm`);
  if (n < 1.4 || n > 8) w.push(`f/${n} is outside the trained f/1.4-f/8`);
  $('#genRange').innerHTML = w.length ? `<span class="outside">${w.join('; ')}: expect atypical, usually poor results.</span>` : 'inside the range the network was trained on (21-135 mm, f/1.4-f/8, full-frame field)';
}
['#gf', '#gn'].forEach(id => $(id).addEventListener('input', genRange)); genRange();
