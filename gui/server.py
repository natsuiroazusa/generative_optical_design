"""Lens design GUI: a local web app (this machine only, 127.0.0.1). numpy is the only requirement; torch and the
package's network are optional (exact bar check, Job B model edits).

    python3 gui/server.py [--port 8765] [--net path/to/net.pt] [--library path/to/found14.npz] [--no-browser]

Then open http://127.0.0.1:8765 (the launcher opens it for you).
"""
import argparse, json, math, os, sys, threading, time, traceback, uuid, webbrowser
from concurrent.futures import ProcessPoolExecutor
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(1, os.path.dirname(HERE))
import numpy as np
import optics as O, solve as SV, library as LB, model_plugin as MP, views as V, export as EX

STATIC = os.path.join(HERE, 'static')
BUILD = '2026-12-20 04:00Z'   # GUI build stamp shown in the header: bump with every update handed out
LIB = []                     # list of prescriptions (samples + optional npz picks)
NPZ = None                   # optional full search output (found*.npz)
JOBS = {}
POOL = None
ARGS = None


def lens_from(p):
    L = O.Lens(p); L.dz = float(p.get('focus_shift_mm', 0.0)) if p.get('focus_shift_mm') is not None else 0.0
    if p.get('focus_shift_mm') is None: L.refocus()
    return L


def full_analysis(p, nray=256):
    L = lens_from(p); a = O.analyse(L, nray)
    try:
        F = SV.features(L, 300); a['curves'] = SV.curves_json(F)
    except Exception as e:
        a['curves'] = None; a['curves_error'] = str(e)
    qs = np.array(a['field_mtf']['h']) / max(a['field_mtf']['h'][-1], 1e-9)
    T = np.array(a['field_mtf']['tan']); S = np.array(a['field_mtf']['sag']); w = np.array([O.MTF_W[k] for k in O.MTF_FREQS])
    fl = np.array([SV.floor_at(q, L) for q in qs]); figt = (T * w[:, None]).sum(0) / fl[:, 0]; figs = (S * w[:, None]).sum(0) / fl[:, 1]
    j = int(np.argmin(np.minimum(figt, figs)))
    a['metrics']['field_headroom'] = float(min(figt.min(), figs.min())); a['metrics']['field_headroom_at_mm'] = float(a['field_mtf']['h'][j])
    a['prescription']['focus_shift_mm'] = round(L.dz, 5); a['prescription']['layout'] = LB.layout_name(a['prescription'])
    a['theta'] = SV.THETA.tolist(); a['fields'] = O.FIELDS
    try:
        a['vignetting'] = V.vignetting(L, nq=11, nray=2000, footprints=False)
    except Exception as e:
        a['vignetting'] = None
    return a


# ------------------------------------------------------------------------------------------------ jobs
def new_job(kind, fn):
    jid = uuid.uuid4().hex[:10]; J = dict(id=jid, kind=kind, state='running', progress=0.0, message='starting', result=None, error=None, t0=time.time(), cancel=False)
    JOBS[jid] = J
    def run():
        try:
            J['result'] = fn(J); J['state'] = 'done'; J['progress'] = 1.0
        except Exception as e:
            J['state'] = 'error'; J['error'] = f'{type(e).__name__}: {e}'; traceback.print_exc()
    threading.Thread(target=run, daemon=True).start(); return J


def job_polish(p, iters):
    def fn(J):
        L = lens_from(p)
        def prog(i, n, c): J['progress'] = i / n; J['message'] = f'polish step {i} of at most {n}'
        L2, log = SV.polish(L, iters=iters, progress=prog, stop=lambda: J['cancel'])
        p2 = L2.prescription(); p2['focus_shift_mm'] = L2.dz; p2['name'] = p.get('name', '')
        return dict(prescription=p2, log=log, analysis=full_analysis(p2))
    return fn


def job_drag(p, a):
    def fn(J):
        L = lens_from(p)
        def prog(i, n, m): J['progress'] = i / n; J['message'] = m
        L2, log = SV.drag(L, int(a['field']), a['curve'], int(a['k']), float(a['r_target']), follow=bool(a.get('follow', True)),
                          locks=tuple(a.get('locks', ['axial colour', 'distortion'])), progress=prog, stop=lambda: J['cancel'],
                          mapper=POOL.map, hold=float(a.get('hold', 1.0)))
        p2 = L2.prescription(); p2['focus_shift_mm'] = L2.dz; p2['name'] = p.get('name', '')
        return dict(prescription=p2, log=log, analysis=full_analysis(p2))
    return fn


def job_respec(p, fno):
    def fn(J):
        L = lens_from(p)
        def prog(i, n, m): J['progress'] = i / n; J['message'] = m
        L2, log = SV.respec(L, fno, progress=prog, stop=lambda: J['cancel'])
        p2 = L2.prescription(); p2['focus_shift_mm'] = L2.dz; p2['name'] = (p.get('name') or 'lens') + f' opened to f/{fno:g}' if fno < L.fno else (p.get('name') or 'lens')
        return dict(prescription=p2, log=log, analysis=full_analysis(p2))
    return fn


def pick_layouts(f, fno, k=4, n_el=None):
    """Layouts for Generate, from the library lenses nearest to the spec (our designs and real lenses alike).
    n_el given: the commonest layouts with that many elements. Otherwise: the commonest layout at each element count,
    best counts first, so one run mixes element counts instead of repeating the one most common form."""
    nel = lambda p: sum(1 for it in p['sequence'] if not it.get('stop'))
    sc = []
    for p in LIB:
        if n_el and nel(p) != int(n_el): continue
        d = abs(math.log(p['focal_length'] / f)) * 3 + abs(math.log(p['f_number'] / fno)) * 2; sc.append((d, p.get('layout') or LB.layout_name(p), nel(p)))
    sc.sort(key=lambda t: t[0]); cnt = {}; N_of = {}
    for d, lay, N in sc[:60]: cnt[lay] = cnt.get(lay, 0) + 1.0 / (1 + d); N_of[lay] = N
    ranked = [l for l, _ in sorted(cnt.items(), key=lambda t: -t[1])]
    if n_el and not ranked:                            # no library lens with that many elements (11-14): the model's layouts
        try:
            os.environ.setdefault('LENS_GLASS', 'lj11'); os.environ.setdefault('TESSAR_DEVICE', 'cpu')
            from lens import models
            names = list(models.get(int(n_el)).NAMES); rng = np.random.default_rng(int(f * 100 + fno * 10 + int(n_el)))
            return [names[i] for i in rng.choice(len(names), min(k, len(names)), replace=False)]
        except Exception:
            return []
    if n_el: return ranked[:k]
    out, seen = [], set()
    for l in ranked:                                   # first pass: one layout per element count
        if N_of[l] not in seen: out.append(l); seen.add(N_of[l])
    out += [l for l in ranked if l not in out]
    return out[:k]


def _gen_batch(J, f, fno, lays, n_per, seed, finish, iters, stage='', bf=(20.0, None)):
    """Sample n_per per layout, optionally finish them as the search does, judge raw / finished / GUI-polished."""
    J['message'] = f'{stage}network sampling ({len(lays)} layouts x {n_per})'
    props = MP.generate(f, fno, lays, n_per=n_per, seed=seed, bf=bf)
    fin = [None] * len(props)
    if finish and props:
        J['message'] = f'{stage}search finish of {len(props)} samples (pre-opt + 30-step polish)'
        fin = MP.search_finish([q for _, q in props], iters=30)
    out = []; futs = [POOL.submit(SV.raw_worker, (q, lab, iters)) for lab, q in props]
    ffut = [POOL.submit(SV.raw_worker, (q, lab + ', search finish', 0)) if q is not None else None for (lab, _), q in zip(props, fin)]
    for i, fu in enumerate(futs):
        if J['cancel']: break
        r = fu.result(); J['message'] = f'{stage}{i + 1} of {len(futs)} judged'
        r['layout'] = lays[i // n_per] if n_per else ''
        if r.get('ok') and ffut[i] is not None:
            rf = ffut[i].result()
            if rf.get('ok'): r['finished'] = rf['raw']
        out.append(r)
    return out


LEVEL_RANK = dict(good=2, look=1)


def _best(r):
    """How promising one result is: best level, then lj17 MTF headroom, of its finished (else raw) version."""
    if not r.get('ok'): return (-1, -9.0)
    R = r.get('finished') or r['raw']; return (LEVEL_RANK.get(R['level'], 0), float(R['metrics'].get('mtf_headroom') or -9))


TRAINED = dict(f=(21.0, 135.0), fno=(1.4, 8.0))     # lookjob15 bank / Job B spec grid (lens/specs.py FMM x FNO), full-frame field


def outside_training(f, fno):
    """Plain note when a spec lies outside what the network was trained on (None inside)."""
    why = []
    if f < TRAINED['f'][0] or f > TRAINED['f'][1]: why.append(f'focal length {f:g} mm is outside 21-135 mm')
    if fno < TRAINED['fno'][0] - 1e-6 or fno > TRAINED['fno'][1] + 1e-6: why.append(f'f/{fno:g} is outside f/1.4-f/8')
    return ('OUTSIDE THE TRAINED RANGE: ' + '; '.join(why) + '. The network never saw such lenses, so these results are not typical of it.') if why else None


def job_generate(b):
    def fn(J):
        f = float(b['focal_length']); fno = float(b['f_number']); n_per = int(b.get('n_per', 4)); iters = int(b.get('polish', 0))
        finish = bool(b.get('finish', True)); seed = int(b.get('seed', 0)); bf = (float(b.get('back_focus_min') or 20.0), None if b.get('back_focus_max') in (None, '') else float(b['back_focus_max'])); nl = int(b.get('n_layouts', 3)); el = b.get('elements') or None
        typed = [l.strip() for l in (b.get('layouts') or '').split(';') if l.strip()]
        trial = None
        if typed or el:
            lays = typed or pick_layouts(f, fno, nl, el)
            J['progress'] = 0.1; out = _gen_batch(J, f, fno, lays, n_per, seed, finish, iters, bf=bf)
        else:
            # pick for this spec: one layout per element count (4-10, or 4-14 with the lookjob17 network), two samples each, finished and judged;
            # then the rest of the budget goes to the layouts that did best at this spec
            cand = [l for N in range(4, MP.n_max() + 1) for l in pick_layouts(f, fno, 1, N)]
            J['progress'] = 0.05; first = _gen_batch(J, f, fno, cand, 2, seed, True, 0, stage='trying element counts: ', bf=bf)
            by = {}
            for r in first: by.setdefault(r['layout'], []).append(_best(r))
            rank = sorted(cand, key=lambda l: max(by.get(l, [(-1, -9.0)])), reverse=True)
            trial = [dict(layout=l, elements=LB.layout_elements(l) if hasattr(LB, 'layout_elements') else sum(ch.isalpha() for ch in l),
                          best_level=['fail', 'look', 'good'][max(0, max(by.get(l, [(-1, -9.0)]))[0])], best_headroom=max(by.get(l, [(-1, -9.0)]))[1]) for l in rank]
            lays = rank[:nl]; J['progress'] = 0.5
            out = _gen_batch(J, f, fno, lays, n_per, seed + 1, finish, iters, stage='best layouts: ', bf=bf)
            out += [r for r in first if r['layout'] in lays]
        out.sort(key=_best, reverse=True)
        ok = [r for r in out if r.get('ok')]
        cnt = lambda k, lv: sum(1 for r in ok if k in r and r[k]['level'] == lv)
        summ = dict(asked=len(out), traced=len(ok), raw_good=cnt('raw', 'good'), raw_look=cnt('raw', 'look'),
                    raw_sound=sum(1 for r in ok if not r['raw']['flags']),
                    fin_good=cnt('finished', 'good') if finish else None, fin_look=cnt('finished', 'look') if finish else None,
                    fin_sound=sum(1 for r in ok if 'finished' in r and not r['finished']['flags']) if finish else None,
                    pol_good=cnt('polished', 'good') if iters else None, pol_sound=sum(1 for r in ok if 'polished' in r and not r['polished']['flags']) if iters else None)
        return dict(network=MP.status()['message'], outside=outside_training(f, fno), layouts=lays, trial=trial, summary=summ, results=out, spec=dict(f=f, fno=fno, bf_min=bf[0], bf_max=bf[1]), polish_iters=iters, finish=finish)
    return fn


def job_move(p, mv, e):
    """A structure edit done so the lens survives it: the edit tried several ways (solve.structure_variants), each finished
    as the model's search finishes its lenses (pre-opt + 30-step polish; needs torch), the best kept, then the GUI's own
    20-step polish. Without torch: each variant gets the GUI polish only."""
    def fn(J):
        V = SV.structure_variants(p, mv, e)
        if not V: raise ValueError(f'{mv}: not possible here (no room or no neighbour)')
        J['message'] = f'{mv}: {len(V)} ways, finishing each'; J['progress'] = 0.1
        cands = list(V)
        if MP.barcheck_available():
            fin = MP.search_finish([{k: v for k, v in q.items() if k != 'focus_shift_mm'} for _, q in V], iters=30)
            cands += [(lab + ', finished', z) for (lab, _), z in zip(V, fin) if z is not None]
        J['progress'] = 0.6; J['message'] = f'{mv}: judging {len(cands)} versions'
        best = None
        for lab, q in cands:
            try:
                h = SV.metrics_quick(O.Lens(q))
            except Exception:
                continue
            if best is None or h > best[0]: best = (h, lab, q)
        if best is None: raise ValueError(f'{mv}: every version failed to trace')
        J['message'] = f'{mv}: polishing the best ({best[1]})'; J['progress'] = 0.75
        L = O.Lens(best[2]); L.refocus(); L2, lg = SV.polish(L, iters=20)
        q = L2.prescription(); q['focus_shift_mm'] = L2.dz; q['layout'] = LB.layout_name(q)
        for k in ('back_focus_min', 'back_focus_max', 'name'):
            if k in p: q[k] = p[k]
        return dict(analysis=full_analysis(q), how=best[1], tried=len(cands))
    return fn


def job_explore(p, tau, n, seed, engine):
    def fn(J):
        base = lens_from(p); s0, m0, bad0 = SV.score(base)
        J['message'] = 'planning moves'
        cands = []
        if engine == 'aimed' and MP.editsearch_available():
            J['message'] = 'aimed moves (third order)'
            cands = MP.propose_aimed(p, tau, n=n, seed=seed)
            tasks = [(q, lab, '_identity', (), 14) for lab, q in cands]
        elif engine == 'model' and MP.available():
            J['message'] = 'network proposals'
            cands = MP.propose(p, tau, n=n, seed=seed)                 # list of (label, prescription)
            tasks = [(q, lab, '_identity', (), 12) for lab, q in cands]
        else:
            plan = SV.plan_moves(p, tau, n=n, seed=seed)
            tasks = [(p, lab, fname, fargs, 14) for lab, fname, fargs in plan]
        out = []; done = 0
        futs = [POOL.submit(SV.candidate_worker, t) for t in tasks]
        for f in futs:
            if J['cancel']: break
            r = f.result(); done += 1; J['progress'] = done / len(futs); J['message'] = f'{done} of {len(futs)} candidates polished'
            if r.get('ok') and math.isfinite(r.get('score', float('nan'))): out.append(r)
        out.sort(key=lambda r: r['score'])
        seen = set(); top = []
        for r in out:
            key = (r['prescription']['layout'], round(r['metrics']['mtf_headroom'], 2))
            if key in seen: continue
            seen.add(key); top.append(r)
        return dict(base=dict(score=s0, metrics=m0, flags=bad0), candidates=top[:4], tried=len(tasks), worked=len(out), engine=engine if cands else 'exact')
    return fn


# ------------------------------------------------------------------------------------------------ HTTP
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def _send(self, code, body, ctype='application/json'):
        b = body if isinstance(body, (bytes, bytearray)) else json.dumps(_clean(body), default=_jd).encode()
        self.send_response(code); self.send_header('Content-Type', ctype); self.send_header('Content-Length', str(len(b)))
        self.send_header('Cache-Control', 'no-store'); self.end_headers(); self.wfile.write(b)

    def _body(self):
        n = int(self.headers.get('Content-Length') or 0); return json.loads(self.rfile.read(n) or b'{}')

    def do_GET(self):
        u = urlparse(self.path).path
        try:
            if u == '/' or u == '/index.html': return self._file('index.html')
            if u.startswith('/static/'): return self._file(u[len('/static/'):])
            if u == '/api/library':
                return self._send(200, [dict(id=i, name=p.get('name', ''), group=p.get('group', ''), f=p['focal_length'], fno=p['f_number'],
                                             N=sum(1 for it in p['sequence'] if not it.get('stop')), layout=p.get('layout') or LB.layout_name(p),
                                             flags=p.get('form_flags'), headroom=p.get('headroom_lj15')) for i, p in enumerate(LIB)])
            if u.startswith('/api/lens/'): return self._send(200, LIB[int(u.split('/')[-1])])
            if u.startswith('/api/job/'):
                J = JOBS.get(u.split('/')[-1])
                if J is None: return self._send(404, dict(error='no such job'))
                return self._send(200, {k: v for k, v in J.items() if k != 'cancel'})
            if u == '/api/glasses':
                return self._send(200, [dict(name=g['name'], nd=g['nd'], vd=g['vd'], price=g['price'], cut=bool(g['nd'] >= 1.845 or g['name'].startswith('P-'))) for g in O.CAT])
            if u == '/api/notes': return self._send(200, notes_load())
            if u == '/api/notes.md':
                return self._send(200, notes_markdown().encode(), 'text/markdown; charset=utf-8')
            if u == '/api/status':
                return self._send(200, dict(build=BUILD, model=MP.status(), aimed=MP.editsearch_available(), barcheck=MP.barcheck_available(), library=len(LIB), npz=(NPZ or {}).get('path')))
            return self._send(404, dict(error='not found'))
        except Exception as e:
            traceback.print_exc(); return self._send(500, dict(error=str(e)))

    def _file(self, name):
        path = os.path.normpath(os.path.join(STATIC, name))
        if not path.startswith(STATIC) or not os.path.isfile(path): return self._send(404, dict(error='not found'))
        ct = {'.html': 'text/html; charset=utf-8', '.js': 'application/javascript', '.css': 'text/css', '.png': 'image/png', '.svg': 'image/svg+xml'}.get(os.path.splitext(path)[1], 'application/octet-stream')
        return self._send(200, open(path, 'rb').read(), ct)

    def do_POST(self):
        u = urlparse(self.path).path
        try:
            b = self._body()
            if u == '/api/analyse': return self._send(200, full_analysis(b['prescription']))
            if u == '/api/polish': return self._send(200, dict(job=new_job('polish', job_polish(b['prescription'], int(b.get('iters', 20))))['id']))
            if u == '/api/drag': return self._send(200, dict(job=new_job('drag', job_drag(b['prescription'], b))['id']))
            if u == '/api/explore':
                eng = b.get('engine', 'exact')
                return self._send(200, dict(job=new_job('explore', job_explore(b['prescription'], float(b.get('tau', 0.5)), int(b.get('n', 8)), int(b.get('seed', 0)), eng))['id']))
            if u == '/api/cancel':
                J = JOBS.get(b.get('job'))
                if J: J['cancel'] = True
                return self._send(200, dict(ok=True))
            if u == '/api/move' and b.get('move') in ('add', 'remove', 'cement', 'split', 'uncement') and b.get('finish', True):
                return self._send(200, dict(job=new_job('move', job_move(b['prescription'], b['move'], int(b.get('element', 0))))['id']))
            if u == '/api/move':
                p = b['prescription']; mv = b['move']; e = int(b.get('element', 0))
                fn = dict(split=SV.move_split, remove=SV.move_remove, cement=SV.move_cement, uncement=SV.move_uncement)
                if mv == 'glass': q = SV.move_glass(p, e, b['glass'])
                elif mv == 'add': q = SV.move_add(p, e)
                else: q = fn[mv](p, e)
                q.pop('focus_shift_mm', None); q['layout'] = LB.layout_name(q)
                return self._send(200, full_analysis(q))
            if u == '/api/fromspec': return self._send(200, from_spec(b))
            if u == '/api/import':
                import base64, zmx_import as ZI
                raw = base64.b64decode(b['data']); nm = os.path.splitext(os.path.basename(b.get('name') or 'lens'))[0]
                p, notes = ZI.parse(raw, nm)
                return self._send(200, dict(prescription=p, notes=notes))
            if u == '/api/net':
                MP.select(b['key']); return self._send(200, MP.status())
            if u == '/api/generate':
                if not MP.available(): return self._send(200, dict(error=MP.status()['message']))
                return self._send(200, dict(job=new_job('generate', job_generate(b))['id']))
            if u == '/api/export':
                L = lens_from(b['prescription']); p = dict(b['prescription']); fm = b.get('format', 'txt')
                txt = {'zmx': EX.to_zmx, 'seq': EX.to_seq}.get(fm, EX.to_txt)(p, L)
                return self._send(200, dict(text=txt, filename=_safe_name(p.get('name')) + '.' + ('txt' if fm not in ('zmx', 'seq') else fm)))
            if u == '/api/notes':
                return self._send(200, notes_save(b))
            if u == '/api/respec': return self._send(200, dict(job=new_job('respec', job_respec(b['prescription'], float(b['f_number'])))['id']))
            if u == '/api/barcheck': return self._send(200, MP.barcheck(b['prescription']))
            if u == '/api/aberrations':
                L = lens_from(b['prescription']); r = V.aberrations(L); r['vignetting'] = V.vignetting(L); return self._send(200, r)
            if u == '/api/nearfocus': return self._send(200, V.near_focus(lens_from(b['prescription']), b.get('span_mm')))
            if u == '/api/bokeh': return self._send(200, V.bokeh(lens_from(b['prescription']), float(b.get('blur_pct', 4.0))))
            if u == '/api/save':
                d = os.path.join(HERE, 'saved'); os.makedirs(d, exist_ok=True)
                name = ''.join(ch for ch in (b.get('name') or 'lens') if ch.isalnum() or ch in '-_ .').strip().replace(' ', '_')[:60] or 'lens'
                path = os.path.join(d, time.strftime('%Y%m%d-%H%M%S-') + name + '.json'); json.dump(b['prescription'], open(path, 'w', encoding='utf-8'), indent=1)
                return self._send(200, dict(path=path))
            return self._send(404, dict(error='not found'))
        except Exception as e:
            traceback.print_exc(); return self._send(400, dict(error=f'{type(e).__name__}: {e}'))


NOTES = os.path.join(HERE, 'notes', 'notes.json')


def _safe_name(n):
    return ''.join(ch for ch in (n or 'lens') if ch.isalnum() or ch in '-_ .').strip().replace(' ', '_')[:60] or 'lens'


def _lens_key(p):
    import hashlib
    seq = json.dumps([{k: (round(v, 3) if isinstance(v, float) else v) for k, v in it.items()} for it in p['sequence']], sort_keys=True)
    return hashlib.sha1((seq + str(p.get('focal_length')) + str(p.get('f_number'))).encode()).hexdigest()[:12]


def notes_load():
    try:
        return json.load(open(NOTES, encoding='utf-8'))
    except Exception:
        return {}


def notes_save(b):
    """One note per lens (keyed by its prescription), with the prescription itself, so the notes file is self-contained."""
    d = notes_load(); p = b['prescription']; k = _lens_key(p); txt = (b.get('text') or '').strip()
    if b.get('get'): return dict(key=k, note=d.get(k), count=len(d))
    if not txt: d.pop(k, None)
    else:
        d[k] = dict(name=p.get('name') or 'lens', spec=f"{p['focal_length']:g} mm f/{p['f_number']:g}", layout=p.get('layout') or LB.layout_name(p),
                    text=txt, reviewer=(b.get('reviewer') or '').strip(), updated=time.strftime('%Y-%m-%d %H:%M'), prescription=p)
    os.makedirs(os.path.dirname(NOTES), exist_ok=True); json.dump(d, open(NOTES, 'w', encoding='utf-8'), indent=1); return dict(key=k, count=len(d), path=NOTES)


def notes_markdown():
    d = notes_load(); out = ['# Lens review notes', '']
    for k, n in sorted(d.items(), key=lambda t: t[1]['updated']):
        out += [f"## {n['name']}", f"{n['spec']} · layout {n['layout']} · {n['updated']}" + (f" · {n['reviewer']}" if n.get('reviewer') else ''), '', n['text'], '']
    return '\n'.join(out)


def _clean(o):
    """NaN / inf -> None, so the browser's JSON parser accepts the reply."""
    if isinstance(o, float): return o if math.isfinite(o) else None
    if isinstance(o, dict): return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [_clean(v) for v in o]
    if isinstance(o, np.ndarray): return _clean(o.tolist())
    if isinstance(o, np.generic): return _clean(o.item())
    return o


def _jd(o):
    if isinstance(o, np.generic): return o.item()
    if isinstance(o, np.ndarray): return o.tolist()
    raise TypeError(type(o))


def scale_prescription(p, f_new, fno_new=None, hf_new=None):
    """Scale every length by f_new / f; set a new f-number and field (the design is then polished by the user)."""
    import copy
    q = copy.deepcopy(p); k = f_new / float(p['focal_length'])
    for it in q['sequence']:
        for key in ('radius_front', 'radius_back', 'thickness', 'air_after'):
            if it.get(key) is not None: it[key] = it[key] * k
    q['focal_length'] = float(f_new)
    if fno_new: q['f_number'] = float(fno_new)
    q['half_field_deg'] = float(hf_new) if hf_new else math.degrees(math.atan(O.FF_HALF_DIAG / f_new))
    for key in ('focus_shift_mm', 'back_focus', 'metrics', 'headroom_lj15', 'form_flags', 'source'): q.pop(key, None)
    return q


def from_spec(b):
    """A starting lens for a spec: the network's proposal when available, else the nearest library lens (by focal length,
    f-number, element count and layout), scaled to the focal length and given the f-number."""
    f = float(b['focal_length']); fno = float(b['f_number']); N = b.get('elements'); lay = (b.get('layout') or '').strip()
    if MP.available() and b.get('engine') == 'model':
        p = MP.from_spec(f, fno, N, lay)
        if p is not None: return dict(source='network', analysis=full_analysis(p))
    best = None
    for p in LIB:
        n_el = sum(1 for it in p['sequence'] if not it.get('stop')); L_ = p.get('layout') or LB.layout_name(p)
        d = abs(math.log(p['focal_length'] / f)) * 3 + abs(math.log(p['f_number'] / fno)) * 2
        if p['f_number'] > fno * 1.05: d += 6 * math.log(p['f_number'] / fno)      # opening a lens up rarely works; stopping down does
        if N: d += 0.6 * abs(n_el - int(N))
        if lay: d += 0 if L_.replace(' ', '') == lay.replace(' ', '') else 2.0
        d += 0.3 * len(p.get('form_flags') or [])
        if best is None or d < best[0]: best = (d, p)
    own = float(best[1]['f_number']); slower = own > fno * 1.02
    q = scale_prescription(best[1], f, own if slower else fno); q['name'] = f'{f:g} mm f/{fno:g} from {best[1].get("name", "library")}'
    q['layout'] = LB.layout_name(q)
    return dict(source='library', from_name=best[1].get('name'), analysis=full_analysis(q), open_to=fno if slower else None)


def main():
    global LIB, NPZ, POOL, ARGS
    ap = argparse.ArgumentParser(); ap.add_argument('--port', type=int, default=8765); ap.add_argument('--net', default=os.environ.get('LENS_NET15')); ap.add_argument('--net2', action='append', default=[])
    ap.add_argument('--library', default=None, help='a found*.npz to add its best lenses per spec cell'); ap.add_argument('--no-browser', action='store_true')
    ap.add_argument('--workers', type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    ARGS = ap.parse_args()
    LIB = LB.load_samples() + LB.load_real()
    if ARGS.library and os.path.exists(ARGS.library):
        NPZ = LB.load_npz(ARGS.library)
    MP.configure(ARGS.net, ARGS.net2)
    # The workers run numpy one lens at a time and are already parallel to each other: one BLAS thread each. Without
    # this every worker starts a full set of OpenBLAS threads with their buffers (~0.8 GB of committed memory per worker
    # on a 24-thread CPU); Windows does not overcommit, so next to another big job the workers died with "OpenBLAS
    # error: Memory allocation failed" (BrokenProcessPool). The workers inherit these from this process's environment.
    for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(k, '1')
    POOL = ProcessPoolExecutor(max_workers=ARGS.workers)
    srv = None
    for port in range(ARGS.port, ARGS.port + 20):                    # the port is taken (another program): use the next free one
        try:
            srv = ThreadingHTTPServer(('127.0.0.1', port), H); break
        except OSError:
            print(f'port {port} is in use, trying {port + 1}', flush=True)
    if srv is None: raise SystemExit('no free port found')
    url = f'http://127.0.0.1:{port}/'
    print(f'Lens design GUI at {url}  (library {len(LIB)} lenses; model: {MP.status()["message"]}; Ctrl-C to stop)', flush=True)
    if not ARGS.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try: srv.serve_forever()
    except KeyboardInterrupt: pass


if __name__ == '__main__':
    main()
