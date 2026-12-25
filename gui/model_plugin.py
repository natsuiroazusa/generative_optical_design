"""Plug-in point for the trained network (lookjob15 Job B, lens.seqgen15.Denoiser15) and the package's exact bar check.

Everything here is optional: the GUI runs on numpy alone, with the exact (no-network) edit search. When torch and the
lens package import and a checkpoint is given (gui/server.py --net path/to/net.pt, or LENS_NET15=...), the tau knob's
"network" engine proposes edits with the network:

- tau < 0.35: re-noise the whole lens to t0 = 0.15 + 0.6 tau and denoise (same structure): bends, spaces and glasses
  move, more with larger tau.
- tau >= 0.35: a structure move (split / remove / add / cement / uncement, lens.tokens) and infilling of the tokens the
  move touched (and their neighbours when tau > 0.7), every other field given at noise level t_known = 0.5 (tau - 0.35)
  (soft-known: larger tau lets the rest of the lens adapt too). Asked for "good under lj16" (split guidance, 2 / 1).
Each proposal then goes through the same exact polish and ranking as the exact search (gui/solve.py).

from_spec(): a fresh lens for a spec and layout (plain sampling, as the gate's network arm).
"""
import os, threading
import numpy as np

_NET = dict(path=None, obj=None, err=None, key=None); _LOCK = threading.Lock()
NETS = {}          # key -> dict(path, label, obj): every checkpoint found; _NET mirrors the selected one
GUI_DIR = os.path.dirname(os.path.abspath(__file__))
# checkpoints looked for next to the GUI (and in ~/Downloads), newest round first
AUTO = [('net19', ('seqgen19_104M.pt', 'net19.pt')), ('lookjob17', ('seqgen17_102M.pt', 'net17.pt')), ('lookjob16', ('net_lookjob16.pt', 'net16.pt')), ('lookjob15', ('net15.pt', 'net.pt'))]
N_MAX = {'net19': 14, 'lookjob17': 14}        # element counts a network proposes (older rounds: 4-10)
LABELS = {'net19': 'network 19 (Denoiser15 1024x8, 104.4M, 4-14 elements, 14-400 mm, trained 2026-12-24; buildable cemented groups, colour and length asks)',
          'lookjob17': 'lookjob17 network (Denoiser15 1024x8, 102.4M, 4-14 elements, trained 2026-12-21; asked for "good under lj16", aberrations 0 from 6 elements)',
          'lookjob16': 'lookjob16 Job B network (Denoiser15 576x12, 48.5M, sound forms + aberration inputs, bar lj17fa)',
          'lookjob15': 'lookjob15 Job B network (Denoiser15, trained 2026-12-17, 45,776 steps; asked for "good under lj16")'}


def _torch_ok():
    try:
        import torch  # noqa
        return True
    except Exception:
        return False


def device():
    """The torch device for the network: LENS_NET_DEVICE if set, else cuda when a CUDA GPU is there (Windows / Linux
    desktops), else cpu (the Mac). The rest of the package (bar check, aimed moves, search finish) stays on the CPU as on
    the Mac: lens.editsearch is CPU-only, and one lens at a time is faster there than on a GPU."""
    if _NET.get('dev') is None:
        dev = os.environ.get('LENS_NET_DEVICE', 'auto')
        if dev == 'auto':
            try:
                import torch; dev = 'cuda' if torch.cuda.is_available() else 'cpu'
            except Exception:
                dev = 'cpu'
        _NET['dev'] = dev
    return _NET['dev']


def _lens_pkg():
    os.environ.setdefault('LENS_GLASS', 'lj11'); os.environ.setdefault('TESSAR_DEVICE', 'cpu')
    from lens import api, tokens as TK, seqgen15 as S15, glass as TG, specs as PL
    return api, TK, S15, TG, PL


def _round_of(path):
    """'net19' when the checkpoint takes 16-element token rows and knows the colour limits (45 quality numbers),
    'lookjob17' with 16-element rows and fewer, 'lookjob16' when it has the aberration inputs (26 quality numbers), else
    'lookjob15'."""
    try:
        import torch
        d = torch.load(path, map_location='cpu', weights_only=True); cfg = d.get('cfg', {}); nq = cfg.get('nq') or (len(d['qmu']) if 'qmu' in d else 10)
        if int(cfg.get('lmax', 12)) > 12: return 'net19' if int(nq) >= 45 else 'lookjob17'
        return 'lookjob16' if int(nq) > 10 else 'lookjob15'
    except Exception:
        return _round_of_name(path)


def _round_of_name(path):
    name = os.path.basename(path)
    return 'net19' if '19' in name else 'lookjob17' if '17' in name else 'lookjob16' if '16' in name else 'lookjob15'


def configure(path, extra=()):
    """Register the given checkpoint(s) and any found next to the GUI; select the newest round."""
    paths = [p for p in [path, *extra] if p]
    for p in paths:
        if not os.path.exists(p): _NET['err'] = f'checkpoint not found: {p}'
    for key, names in AUTO:
        for d in (GUI_DIR, os.path.expanduser('~/Downloads')):
            for n in names:
                f = os.path.join(d, n)
                if os.path.exists(f) and f not in paths: paths.append(f)
    for p in paths:
        if not os.path.exists(p): continue
        key = _round_of(p) if _torch_ok() else _round_of_name(p)
        if key in NETS: continue
        NETS[key] = dict(path=p, label=LABELS.get(key, key), obj=None)
    for key, _ in AUTO:
        if key in NETS: select(key); break


def select(key):
    if key not in NETS: raise ValueError(f'no network {key}')
    with _LOCK:
        _NET.update(path=NETS[key]['path'], obj=NETS[key]['obj'], key=key)


def n_max():
    """Most elements the selected network proposes."""
    return N_MAX.get(_NET.get('key'), 10)


def _rows(net):
    """Token rows the network takes (lookjob17: 18, older networks: 12)."""
    _, _, S15, _, _ = _lens_pkg(); return int(getattr(net, 'lmax', S15.L_MAX))


def nets():
    return [dict(key=k, label=v['label'], file=os.path.basename(v['path']), selected=(k == _NET['key'])) for k, v in NETS.items()]


def barcheck_available():
    if not _torch_ok(): return False
    try:
        _lens_pkg(); return True
    except Exception:
        return False


def available():
    return bool(_NET['path']) and barcheck_available()


def status():
    if not _torch_ok(): return dict(available=False, message='network off (torch not installed; exact search only)')
    if not _NET['path']: return dict(available=False, message=_NET['err'] or 'network off (no checkpoint given; exact search only)', device=device())
    lab = NETS[_NET['key']]['label']
    return dict(available=True, message=f'network: {os.path.basename(_NET["path"])} ({lab}) on {device()}', label=lab, key=_NET['key'], nets=nets(), device=device())


def _load():
    with _LOCK:
        if _NET['obj'] is None:
            api, TK, S15, TG, PL = _lens_pkg(); _NET['obj'] = S15.load_net(_NET['path'], device=device())
            if _NET['key'] in NETS: NETS[_NET['key']]['obj'] = _NET['obj']
        return _NET['obj']


def barcheck(p):
    """The package's own judge (lens.api.check, 1,024 rays) under lj19 (network 19's verdict: lj19bfadi with the sound
    form), lj17, lj17r (and lj16 for reference)."""
    if not barcheck_available(): return dict(available=False, message='needs torch (pip install torch) for the exact bar check')
    api, TK, S15, TG, PL = _lens_pkg()
    q = {k: v for k, v in p.items() if k not in ('focus_shift_mm',)}
    lz = api.from_prescription(q); out = dict(available=True)
    for key, bar, sound in (('lj19', 'lj19bfadi', True), ('lj17', 'lj17', False), ('lj17r', 'lj17r', False), ('lj16', 'lj16', False)):
        r = api.check(lz, bar=bar, sound=sound); out[key] = dict(level=r['level'], headroom=r['mtf_headroom'], failed=r['failed_rules'], checks=r['checks'])
    return out


def _tokens(p):
    api, TK, S15, TG, PL = _lens_pkg(); lz = api.from_prescription({k: v for k, v in p.items() if k not in ('focus_shift_mm',)})
    tok = TK.to_tokens(lz.X[None], lz.G[None], np.array([lz.T]), lz.N)[0]
    # to_tokens gives millimetres (EFL = f); the network works at the bank's scale (EFL ~0.4-0.9 token units).
    # Without this the network sees a lens ~70x too big and returns flat slabs hundreds of mm thick (2026-12-18 bug).
    from lens import editsearch as ES
    K = TK.K; k = F_TOK / max(ES.efl(tok), 1e-9); tok = tok.copy()
    tok[:, K['c_front']] /= k; tok[:, K['c_back']] /= k; tok[:, K['thick']] *= k; tok[:, K['space']] *= k
    return tok, np.asarray(lz.S, float)


F_TOK = 0.6   # focal length the network's rows are put at (bank rows sit at ~0.4-0.9)


def _to_presc(rows, S, names):
    api, TK, S15, TG, PL = _lens_pkg(); out = []
    for b, (r, lab) in enumerate(zip(rows, names)):
        try:
            from lens import editsearch as ES
            rr = r[r[:, TK.K['kind']] != TK.PAD]; fe = ES.efl(rr)
            if not (0.15 < fe < 3.0): continue                # broken row (EFL far off the network's scale): never shown
            (X, G, T, ix), = TK.from_tokens(r[None]).values(); N = TK.structure(r)[0]
            lz = api.Lens(int(N), X[0], G[0], int(T[0]), S); p = api.to_prescription(lz); p['name'] = lab; out.append((lab, p))
        except Exception:
            continue
    return out


def propose(p, tau, n=8, seed=0):
    """(label, prescription) proposals of the network for lens p at freedom tau."""
    api, TK, S15, TG, PL = _lens_pkg(); import torch; from lens import seqgen as SG
    net, norm, qn, _ = _load(); tok, S = _tokens(p); rng = np.random.default_rng(seed); L = _rows(net)
    rows, known, labels, t_known = [], [], [], 0.0
    el = np.flatnonzero(tok[:, TK.K['kind']] == TK.ELEM); E = len(el)
    if tau < 0.35:
        st = np.zeros((n, L, TK.NF)); st[:, :len(tok)] = tok; t0 = 0.15 + 0.6 * tau
        with torch.no_grad():
            out, _ = S15.sample(net, norm, qn, st, np.repeat(S[None], n, 0), steps=50, seed=seed, init_tok=st, t0=t0)
        return _to_presc(out, S, [f'network re-noise t0 = {t0:.2f}'] * n)
    moves = []
    for j in range(n):
        kind = rng.choice(['split', 'remove', 'add', 'cement', 'uncement']); e = int(rng.integers(E))
        r = None
        if kind == 'split': r = TK.split(tok, e); touched = [el[e], el[e] + 1]
        elif kind == 'remove': r = TK.remove(tok, e); touched = [max(el[e] - 1, 0)]
        elif kind == 'add': pos = int(rng.integers(len(tok) + 1)); r = TK.add(tok, pos, int(TG.ALLOWED[rng.integers(len(TG.ALLOWED))])); touched = [pos]
        elif kind == 'cement': r = TK.cement(tok, e); touched = [el[e], el[e] + 1]
        else: r = TK.uncement(tok, e); touched = [el[e], el[e] + 1]
        if r is None or len(r) > L or (r[:, TK.K['kind']] == TK.ELEM).sum() > n_max(): continue
        row = np.zeros((L, TK.NF)); row[:len(r)] = r
        k = SG.field_mask(row[None])[0].copy()            # known = every real field of the row (as lens.editsearch's refiller)
        span = set(touched) | ({t - 1 for t in touched} | {t + 1 for t in touched} if tau > 0.7 else set())
        for t in span:
            if 0 <= t < len(r):
                k[t] = False
                if t > 0: k[t - 1, SG.CONT.index('space')] = False
        rows.append(row); known.append(k); labels.append(f'network: {kind} element {e + 1}')
    if not rows: return []
    st = np.array(rows); kn = np.array(known); t_known = 0.0   # soft-known (t_known > 0) drifted to garbage rows (2026-12-18); larger tau frees more tokens instead
    with torch.no_grad():
        out, _ = S15.sample(net, norm, qn, st, np.repeat(S[None], len(st), 0), steps=50, seed=seed, known=kn, known_tok=st, t_known=t_known)
    return _to_presc(out, S, labels)


def _layout_tokens(layout, L):
    """Structure-only token row for a layout string such as 'A B | C DE F'."""
    api, TK, S15, TG, PL = _lens_pkg(); rows = []
    for part in layout.split():
        if part == '|':
            r = np.zeros(TK.NF); r[TK.K['kind']] = TK.STOP; rows.append(r); continue
        for j, ch in enumerate(part):
            r = np.zeros(TK.NF); r[TK.K['kind']] = TK.ELEM; r[TK.K['glass']] = -1
            if j < len(part) - 1: r[TK.K['cem']] = 1
            rows.append(r)
    out = np.zeros((L, TK.NF)); out[:len(rows)] = rows; return out


def from_spec(f, fno, N=None, layout=None, n=8, seed=0):
    if not available() or not layout: return None
    api, TK, S15, TG, PL = _lens_pkg(); import torch
    net, norm, qn, _ = _load(); st = np.repeat(_layout_tokens(layout, _rows(net))[None], n, 0)
    S = np.array([f, fno, float(PL.hf_of(f)), 20.0, 1e9])
    with torch.no_grad():
        out, _ = S15.sample(net, norm, qn, st, np.repeat(S[None], n, 0), steps=50, seed=seed)
    props = _to_presc(out, S, [f'network proposal {i + 1}' for i in range(n)])
    if not props: return None
    import optics as O
    best = max(props, key=lambda lp: O.metrics(O.Lens(lp[1]), 128)['mtf_headroom'] if _safe(lp[1]) else -1)
    return best[1]


def _safe(p):
    import optics as O
    try:
        O.Lens(p); return True
    except Exception:
        return False


# ------------------------------------------------------------------------------------------------ aimed edit search
def editsearch_available():
    """lens.editsearch: third-order-aimed moves, CPU, no checkpoint."""
    try:
        _lens_pkg(); from lens import editsearch  # noqa
        return True
    except Exception:
        return False


def propose_aimed(p, tau, n=8, seed=0):
    """(label, prescription) proposals of lens.editsearch; with a checkpoint configured, its network refiller."""
    _lens_pkg(); from lens import editsearch as ES
    q = {k: v for k, v in p.items() if k not in ('focus_shift_mm',)}
    kw = {}
    if _NET['path'] and hasattr(ES, 'NetworkRefiller'):
        net, norm, qn, _ = _load(); kw['refiller'] = ES.NetworkRefiller(net=(net, norm, qn))   # the loaded network, on device()
    return list(ES.propose_prescriptions(q, tau, n=n, seed=seed, **kw))


# ------------------------------------------------------------------------------------------------ generation (raw network samples)


def generate(f, fno, layouts, n_per=4, seed=0, hf=None, bf=(20.0, None)):
    """Raw samples of the network for a spec: for each layout string, n_per lenses (plain sampling with the layout as
    the structure, as the lookjob15 gate's network arm). Returns [(label, prescription)], unpolished."""
    if not available(): return []
    api, TK, S15, TG, PL = _lens_pkg(); import torch
    net, norm, qn, _ = _load(); out = []
    S = np.array([f, fno, float(hf if hf else PL.hf_of(f)), float(bf[0] if bf[0] is not None else 20.0), float(bf[1]) if bf[1] is not None else 1e9])
    for j, lay in enumerate(layouts):
        st = np.repeat(_layout_tokens(lay, _rows(net))[None], n_per, 0)
        with torch.no_grad():
            rows, _ = S15.sample(net, norm, qn, st, np.repeat(S[None], n_per, 0), steps=50, seed=seed + 101 * j)
        out += _to_presc(rows, S, [f'raw sample {k + 1}, layout {lay}' for k in range(n_per)])
    return out


def search_finish(presc, iters=30):
    """The search's own finish of raw samples, by the selected network's test (lens.pipeline.finish, no screen): network
    19 pre-optimises (real-ray blur stage up to 36.5 mm) and polishes under lj19befadi the samples that do not pass yet;
    lookjob17 pre-optimises and polishes every sample under lj17fa. Returns prescriptions (None where a lens fails to
    convert). CPU: a few seconds per lens."""
    api, TK, S15, TG, PL = _lens_pkg(); from lens import preopt as PO, models, pipeline as PIPE
    lz = []
    for p in presc:
        try: lz.append(api.from_prescription({k: v for k, v in p.items() if k not in ('focus_shift_mm',)}))
        except Exception: lz.append(None)
    out = [None] * len(presc); groups = {}
    for i, z in enumerate(lz):
        if z is not None: groups.setdefault(int(z.N), []).append(i)
    for N, idx in groups.items():
        X = np.stack([np.asarray(lz[i].X, float) for i in idx]); G = np.stack([np.asarray(lz[i].G) for i in idx])
        T = np.array([int(lz[i].T) for i in idx]); S = np.stack([np.asarray(lz[i].S, float) for i in idx])
        try:
            X1 = PIPE.finish(N, X, G, T, S, cut=0.0, iters=iters, procedure='net19' if _NET.get('key') == 'net19' else 'lookjob17')[0]
            X1 = X1.detach().cpu().numpy() if hasattr(X1, 'detach') else np.asarray(X1)
        except Exception:
            continue
        for j, i in enumerate(idx):
            try:
                q = api.to_prescription(api.Lens(N, X1[j], G[j], int(T[j]), S[j])); q['name'] = (presc[i].get('name') or '') + ', search finish'; out[i] = q
            except Exception:
                pass
    return out
