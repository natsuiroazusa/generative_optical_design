"""The contrast hammer: keep improving a lens that already works (lens/hammer.c, one C file, no dependencies, one core).

It knocks the lens (nudges every number, or swaps a glass), re-optimises, and keeps the change when the mean contrast rose
and every rule still holds; then again, until the time is up. The layout, the element count, the cemented groups and the
place of the stop never change. Goal: the mean contrast over the picture (9 fields, tangential and sagittal, 10 to 40
lp/mm, in the light that gets through the stop). The rules are the bar's (network 19's, lj19), with the glass price and the
glass weight allowed to grow at most 25 %. A limit that the start already misses may not get worse.

    from lens import api, hammer
    lens = api.load('my_lens.json')
    better, info = hammer.run(lens, seconds=10)      # info: contrast before / after, whether it passes the package's check

Arms: 'P' polish only (a few seconds), 'N' nudges, 'G' nudges and glass swaps (the default; most of the gain comes in the
first 5 to 10 s, glass swaps keep it climbing for minutes). The result is judged again by the package's own check
(lens.pipeline.labels: verdict bar lj19bfadi at 1,024 rays and the sound-form check); when the last lens the hammer kept
fails it, the walk goes back through every lens it kept, newest first, to the best one that passes.

Needs a C compiler (cc, gcc or clang; set CC to choose) on Linux or macOS; on Windows use WSL. The program is built once
per source version into ~/.cache/lens-hammer (LENS_HAMMER_CACHE to change).

Known limits: full-frame lenses only (image half-diagonal 19.5 to 24 mm), up to 18 elements, f/1 to f/16; the contrast
gain sits in the outer picture (the centre at 40 lp/mm can drop a little); glass weight, price and distortion tend to
run up to their limits."""
import os, json, math, shutil, subprocess, tempfile, hashlib, threading
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, 'hammer.c')
FLAGS = ['-O3', '-fno-math-errno', '-fno-trapping-math', '-fno-signed-zeros', '-fassociative-math']
FX = (0, .15, .3, .45, .6, .7, .8, .9, 1.)
GROW = 1.25                     # glass price and glass weight may grow this much over the start's, no more
MAX_ELEMENTS = 18
LAT, DIST, AXC = 10.0, 1.5, 80.0                     # lateral colour (um), distortion (%), axial colour (um): good level, before the wide easing
BEND = ((2.95, 7.1), (99.0, 14.0))                   # bending limit by f-number
_JUDGE = threading.Lock()                            # hammers may run in threads; the judge (torch, shared models) one at a time


def binary(cc=None):
    """Path of the compiled hammer (built on first use)."""
    code = open(SRC, 'rb').read(); tag = hashlib.sha256(code).hexdigest()[:12]
    d = os.environ.get('LENS_HAMMER_CACHE') or os.path.join(os.path.expanduser('~'), '.cache', 'lens-hammer'); os.makedirs(d, exist_ok=True)
    exe = os.path.join(d, f'hammer-{tag}')
    if os.path.exists(exe): return exe
    cc = cc or os.environ.get('CC') or next((c for c in ('cc', 'gcc', 'clang') if shutil.which(c)), None)
    if not cc: raise RuntimeError('the hammer needs a C compiler (cc, gcc or clang); set CC to its path')
    tmp = exe + f'.tmp{os.getpid()}'; r = subprocess.run([cc, *FLAGS, '-o', tmp, SRC, '-lm'], capture_output=True, text=True)
    if r.returncode: raise RuntimeError(f'compiling the hammer failed:\n{r.stderr[-2000:]}')
    os.replace(tmp, exe); return exe


def _ramp(x, a, b): return float(np.clip((x - a) / (b - a), 0.0, 1.0))


def shares(f, n):
    """Judged beams: (meridional, sagittal) share of the stop at 0.7 field and at the corner; wider for long lenses (lj19)."""
    w = np.clip(np.log(f / 100) / np.log(2), 0, 1); u = np.clip((n - 2.8) / 1.2, 0, 1)
    b, fast, slow = (np.array(v) for v in ((.75, 1, .45, .8), (.90, 1, .65, .93), (.95, 1, .79, .95)))
    return [float(v) for v in b + w * (fast + u * (slow - fast) - b)]


def floors(hf, n, x):
    """(tangential, sagittal) floor of the MTF figure at field fraction x (lj19)."""
    t = np.interp(x, (0, .3, .7, 1), (.5, .5, .3, .15)); end = .15 - .07 * np.interp(hf, (26, 31), (0, 1)) * np.interp(n, (2.8, 4), (1, 0)); s = np.interp(x, (0, .3, .7, 1), (.5, .5, .3, end))
    k = np.interp(x, (0, .15, .3, .6, 1), (1, .99, .97, .97, .9)) if 26 < hf <= 42.6 else 1.0; return float(t * k), float(s * k)


def length_limit(f):
    """Longest overall length (mm) by focal length (lj19)."""
    k = 1.0 if f >= 134.5 else 1.2 if f >= 74.5 else 1.4 if f >= 49.5 else None
    return k * f if k else 2.5 * max(f, 47.6)


def why_not(p):
    """Empty, or why the hammer cannot take this prescription."""
    els = [e for e in p['sequence'] if not e.get('stop')]; f, n = float(p['focal_length']), float(p['f_number']); hf = float(p['half_field_deg'])
    h = f * math.tan(math.radians(hf))
    if len(els) > MAX_ELEMENTS: return f'more than {MAX_ELEMENTS} elements'
    if not 19.5 <= h <= 24.0: return f'made for full-frame pictures; this lens covers an image half-diagonal of {h:.1f} mm'
    if not 1.0 <= n <= 16: return 'f-number outside f/1 to f/16'
    return ''


def _glasses(p):
    """Glass table (name, nd, nF, nC, vd, price, density): the catalogue's glasses that the search uses, and the lens's own."""
    from lens import glass as TG
    rho = json.load(open(os.path.join(HERE, 'data', 'glass_density.json')))
    used = {e['glass'] for e in p['sequence'] if not e.get('stop')}
    rows = [g for g, cut in zip(TG.CAT, TG.CUT) if not cut or g['name'] in used]
    return [(g['name'], g['nd'], g['nF'], g['nC'], g['vd'], g.get('price', 3.0), rho.get(g['name'], 3.2)) for g in rows]


def _spec_text(p):
    f, n, hf = float(p['focal_length']), float(p['f_number']), float(p['half_field_deg']); wc = _ramp(hf, 26.0, 42.0)
    s7m, s7s, s1m, s1s = shares(f, n)
    v = dict(f=f, N=n, hf=hf, m7=s7m, s7=s7s, m1=s1m, s1=s1s, fine30=.5, fine40=.5 if f >= 149.5 else 1 / 3, l20=.08,
             dist=DIST * (1 + wc), lat=LAT * (1 + 2.5 * wc), ax=AXC, bf=float(p.get('back_focus_min') or 20.0), tmin=.8, tmax=.4 * max(f, 47.6),
             bend=next(b for edge, b in BEND if n <= edge), room=min(5.8, .106 * f), length=length_limit(f), price=-GROW, weight=-GROW)
    fl = [floors(hf, n, x) for x in FX]
    return ''.join(f'{k} {x:.6f}\n' for k, x in v.items()) + 'T ' + ' '.join('%.5f' % a for a, _ in fl) + '\nS ' + ' '.join('%.5f' % b for _, b in fl) + '\n'


def _lens_text(p):
    els, k, s1, s2 = [], 0, 0.0, 0.0
    for e in p['sequence']:
        if e.get('stop'): k, s2 = len(els), float(e.get('air_after') or 0.0); s1 = float(els[-1].get('air_after') or 0.0) if els else 0.0; continue
        els.append(e)
    c = lambda r: 0.0 if r is None else 1.0 / float(r)
    rows = [f"{e['glass']} {c(e['radius_front']):.12f} {c(e['radius_back']):.12f} {float(e['thickness']):.7f} "
            f"{(0.0 if e.get('cemented_to_next') or i == len(els) - 1 else float(e.get('air_after') or 0.0)):.7f} {int(bool(e.get('cemented_to_next')))}\n" for i, e in enumerate(els)]
    return f'{len(els)} {k} {s1:.9f} {s2:.9f}\n' + ''.join(rows)


def _to_p(lines, p):
    """hammer.c numbers -> prescription with name, spec and limits as in p."""
    n, k, s1, s2 = lines[0].split(); n, k, s1, s2 = int(n), int(k), float(s1), float(s2); seq = []
    r = lambda c: None if abs(float(c)) < 1e-12 else 1.0 / float(c)
    for i in range(n):
        g, c1, c2, t, air, cem = lines[1 + i].split()
        if i == k: seq.append(dict(stop=True, air_after=s2))
        e = dict(radius_front=r(c1), radius_back=r(c2), thickness=float(t), glass=g)
        if int(cem): e['cemented_to_next'] = True
        elif i < n - 1: e['air_after'] = s1 if i + 1 == k else float(air)
        elif k == n: e['air_after'] = s1
        seq.append(e)
    if k == n: seq.append(dict(stop=True))
    q = {a: b for a, b in p.items() if a not in ('sequence', 'back_focus', 'layout')}; q['sequence'] = seq; return q


def _trace(path):
    """Every lens the hammer kept, oldest first: (time s, score, penalty, tag, number lines)."""
    out, cur = [], None
    for ln in open(path):
        if ln.startswith('#'):
            t, s, pen, *tag = ln[1:].split(); cur = [float(t), float(s), float(pen), ' '.join(tag), []]; out.append(cur)
        elif cur is not None and ln.strip(): cur[4].append(ln)
    return out


def judge(lens):
    """(passes, headroom): the package's verdict for network 19's lenses (lj19bfadi at 1,024 rays, sound form)."""
    from lens import pipeline as P
    with _JUDGE:
        S = np.asarray(lens.S, float)[None]; L = P.labels(lens.N, np.asarray(lens.X, float)[None], np.asarray(lens.G)[None], np.array([int(lens.T)]), S, 1024, P.PROCEDURES['net19']['bar'])
        return bool(L['good'][0] and L['sound'][0]), float(np.nan_to_num(L['headroom'][0]))


def run(lens, seconds=10.0, seed=1, arm='G', check=True, keep=None, tries=24):
    """Hammer a lens (lens.api.Lens or prescription dict) for `seconds` of CPU time on one core.

    Returns (lens.api.Lens, info): the best lens the hammer kept that passes the package's check (check=True; the start
    itself when none does), with info: contrast before / after (mean contrast in %, the hammer's own measure), passes,
    which kept lens was taken, and the number kept. Tried in this order: the final lens, the same with firm rules, then
    the others it kept by contrast, at most `tries`. keep: a folder to leave the hammer's files in (trace, hops, best)."""
    from lens import api
    p = api.to_prescription(lens) if isinstance(lens, api.Lens) else dict(lens); p.setdefault('half_field_deg', float(api.PL.hf_of(float(p['focal_length']))))
    why = why_not(p)
    if why: raise ValueError(f'the hammer cannot take this lens: {why}')
    exe = binary(); d = keep or tempfile.mkdtemp(prefix='hammer-'); os.makedirs(d, exist_ok=True)
    rows = _glasses(p)
    open(os.path.join(d, 'spec.txt'), 'w').write(_spec_text(p))
    open(os.path.join(d, 'glasses.csv'), 'w').write('glass,nd,nF,nC,vd,price,density_g_cm3\n' + ''.join(f'SCHOTT {g},{a},{b},{c},{v},{pr},{rho}\n' for g, a, b, c, v, pr, rho in rows))
    open(os.path.join(d, 'start.txt'), 'w').write(_lens_text(p))
    out = os.path.join(d, 'out')
    try:
        r = subprocess.run([exe, os.path.join(d, 'spec.txt'), os.path.join(d, 'glasses.csv'), os.path.join(d, 'start.txt'), out, str(float(seconds)), str(int(seed)), str(arm)],
                           capture_output=True, text=True, timeout=4 * float(seconds) + 120)
        if r.returncode == 5: raise ValueError('the start lens does not trace in the hammer')
        if r.returncode: raise RuntimeError(f'the hammer stopped with code {r.returncode}: {r.stderr[-500:]}')
        kept = _trace(out + '.trace')
        start = next((k for k in kept if k[3] == 'start'), None); s0 = start[1] if start else float('nan')
        pref = {'final': 0, 'safe': 1}; order = sorted((k for k in kept if k[3] != 'start'), key=lambda k: (pref.get(k[3], 2), -k[1]))[:tries]
        info = dict(contrast_start=s0, kept=len(kept), arm=arm, seconds=float(seconds))
        for k in order:
            try: L = api.from_prescription(_to_p(k[4], p))
            except (ValueError, KeyError): continue
            if not check: return L, dict(info, contrast=k[1], taken=k[3], passes=None)
            ok, head = judge(L)
            if ok: return L, dict(info, contrast=k[1], taken=k[3], passes=True, headroom=head)
        L0 = lens if isinstance(lens, api.Lens) else api.from_prescription(p)
        return L0, dict(info, contrast=s0, taken='start', passes=judge(L0)[0] if check else None)
    finally:
        if keep is None: shutil.rmtree(d, ignore_errors=True)
