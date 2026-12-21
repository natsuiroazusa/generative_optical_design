"""Edit search: start from a given lens and edit it, nudging its numbers or changing its structure, with one freedom
knob tau (0 = small nudges only, 1 = free structure changes: split, merge, add, remove, cement, glass and stop moves).

Every candidate edit is judged by what it does to the lens, not by a learned quality number:

  1. aberrations: exact third-order image errors (lens.tokphys, um at the image, full-frame scale) grouped as the
     owner's priority list, each scored by its DISTANCE FROM A TARGET (not its size), weights 6:5:4:3:2:1:
         spherical, axial colour, coma, astigmatism (with field curvature), lateral colour, distortion.
     The default targets keep the start lens's own balance of spherical and axial colour (a designed balance against
     higher orders, bokeh, spherochromatism) and pull coma, astigmatism, lateral colour and distortion into the band
     real lenses keep (+-6 tolerances); every target can be set by the caller (keep / zero / a number in um / a scale).
  2. sound form, against real lenses (limits from 238 real spherical lenses, aggregate only: lens/data/form_limits.json): element
     thickness / diameter, bending |q|, total |power| x f per f-number bin (real 95th percentile), and for wide lenses
     (<= 35 mm) the rim slope opened to f/2 (<= 0.8).
  3. construction: glass mass against the real-lens mass fit (lookjob15 mass15), edge floor max(1 mm, 0.025 D),
     glass cost, overall length, the bar's validity rules.
  4. how far the edit moved the lens (a change cost that shrinks as tau grows).
A learned predictor (the network's polish head) is only a last filter before the ray-traced polish, never the score.

Pipeline (search()):  propose moves where the aberration load sits -> refill the touched tokens (third-order refiller
on the CPU, or the lookjob15 network's infilling when its checkpoint is reachable) -> score -> beam of the best
(sampled at temperature tau) -> repeat for depth 1 + round(2 tau) -> polish the best few with the ray-traced
Levenberg-Marquardt polish plus sound-form barriers -> check under the bar (lj16), form and field MTF.

Plain use (see docs/EDIT_SEARCH.md):

    from lens import editsearch as ES
    d = ES.Design.from_prescription(json.load(open('my_lens.json')))      # or ES.Design(tok_row, S)
    res = ES.search(d, tau=0.5)                                            # list of Result, best first
    res[0].design.prescription(); res[0].report; res[0].moves

All rows are kept at focal length 1 (model units); S = (focal mm, f-number, half field deg, back focus min, max mm)."""
import os, json, math, copy
from dataclasses import dataclass, field
import numpy as np, torch
from lens import tokens as TK, tokphys as TP, glass as TG, models

K = TK.K; F64 = torch.float64
if TG.DEV == 'cpu': torch.set_default_device(None)      # lens.glass sets it even for the CPU; the device mode costs ~4x per op there
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
BAR = 'lj16'

# ---------------------------------------------------------------------------------------------------- aberration groups
GROUPS = ('spherical', 'axial colour', 'coma', 'astigmatism', 'lateral colour', 'distortion')
WEIGHTS = dict(zip(GROUPS, (6.0, 5.0, 4.0, 3.0, 2.0, 1.0)))       # the owner's priority order (2026-12-16)
# columns of tokphys.image_errors: 0 spherical; per field (0.7, 1.0): coma, tangential, sagittal, lateral colour;
# 9 distortion (fraction); 10 axial colour
COLS = {'spherical': [0], 'axial colour': [10], 'coma': [1, 5], 'astigmatism': [2, 3, 6, 7], 'lateral colour': [4, 8], 'distortion': [9]}
COL_NAMES = ['spherical (rim)', 'coma 0.7', 'tangential 0.7', 'sagittal 0.7', 'lateral colour 0.7', 'coma corner', 'tangential corner',
             'sagittal corner', 'lateral colour corner', 'distortion', 'axial colour']
TOL = np.array(TP.TOL)                                             # um (distortion: fraction 0.03)
BAND = 6.0          # tolerances: real lenses keep 6-12 tolerances of third order (median of the largest per lens)
DEAD = 1.0          # tolerances: no cost within one tolerance of the target
KEEP_DEFAULT = ('spherical', 'axial colour')                       # designed balances kept by default

# ---------------------------------------------------------------------------------------------------- form limits
_FL = json.load(open(os.path.join(DATA, 'form_limits.json')))
_FBINS = sorted({float(k.split('|')[0]) for k in _FL})
TD_REAL_MEDIAN = {0.0: 0.19, 2.05: 0.24, 2.95: 0.21, 4.6: 0.19}   # real lenses' median thickness / diameter (form-check)
RIM_WIDE = 0.8      # steepest |c x marginal height| opened to f/2, lenses <= 35 mm (real wide median 0.62, none >= 1)
EDGE_MIN_MM, EDGE_K = 1.0, 0.025
MASS_COEF = np.array([-4.624, 0.782, 1.369, 0.610, 0.242])        # ln(mass g) fit on 238 real lenses (mass15), sd 0.59


def form_limits(fno):
    b = max(x for x in _FBINS if fno + 1e-9 >= x); k = f'{b:g}' if b else '0'
    key = lambda m: _FL.get(f'{k}|{m}', _FL.get(f'{b}|{m}'))
    return dict(td=key('td'), bend=key('bendmax'), phisum=key('phisum'), td_median=TD_REAL_MEDIAN[b])


# ---------------------------------------------------------------------------------------------------- the design
def _clean(row):
    r = np.asarray(row, float); return r[r[:, K['kind']] != TK.PAD].copy()


def _tensors(rows):
    tok, _ = TK.pad([_clean(r) for r in rows])
    x = torch.tensor(tok[..., [K[f] for f in ('c_front', 'c_back', 'thick', 'space', 'nd', 'vd', 'dpgf')]], dtype=F64)
    return x, torch.tensor(tok[..., K['kind']]).long(), torch.tensor(tok[..., K['cem']] > 0.5)


def efl(row):
    x, kind, cem = _tensors([row]); S = torch.tensor([[50.0, 2.0, 20.0, 0.0, 1e3]], dtype=F64)
    with torch.no_grad(): return float(TP.optics(x, kind, cem, S)['f0'][0])


def normalize(row):
    """The row scaled to focal length 1 (curvatures x f, thicknesses and spaces / f); scale-free for everything here."""
    r = _clean(row); f = efl(r)
    if not np.isfinite(f) or f <= 0: return None
    r[:, K['c_front']] *= f; r[:, K['c_back']] *= f; r[:, K['thick']] /= f; r[:, K['space']] /= f; return r


def elements(row): return np.flatnonzero(row[:, K['kind']] == TK.ELEM)


def stop_index(row): return int(np.flatnonzero(row[:, K['kind']] == TK.STOP)[0])


def set_glass(r, i, g):
    r[i, K['nd']], r[i, K['vd']] = TG.NDVD[g]; r[i, K['glass']] = g; r[i, K['dpgf']] = TG.DPGF[g]


@dataclass
class Design:
    """A lens: one token row (focal length 1) and its spec S (focal mm, f-number, half field deg, back focus min, max)."""
    row: np.ndarray
    S: np.ndarray
    name: str = ''
    f_tok: float = None       # focal length of the row as given (token units); the network's bank rows sit at ~0.4-0.9

    def __post_init__(self):
        f = efl(self.row) if len(_clean(self.row)) else float('nan')
        if self.f_tok is None: self.f_tok = f if 0.2 < f < 2.0 else 0.6
        r = normalize(self.row); self.row = r if r is not None else _clean(self.row); self.S = np.asarray(self.S, float).copy()
        if len(self.S) < 5: self.S = np.concatenate([self.S, [15.0, 1e9]][:5 - len(self.S)])

    @property
    def N(self): return len(elements(self.row))

    def structure(self): return TK.structure(self.row)

    def layout(self):
        N, cem, p = TK.structure(self.row); M = models.get(N); return M.NAMES[M.TOPO_ID[(cem, p)]]

    def lens(self):
        """lens.api.Lens of the package's N-element model (for check(), draw(), the polish)."""
        from lens import api
        (N, (X, G, T, _)), = TK.from_tokens(self.row[None]).items(); return api.Lens(N, X[0], G[0], int(T[0]), self.S.copy(), name=self.name)

    @staticmethod
    def from_lens(L, name=''):
        return Design(TK.to_tokens(np.asarray(L.X, float)[None], np.asarray(L.G)[None], np.array([int(L.T)]), L.N)[0], L.S, name or L.name)

    @staticmethod
    def from_prescription(p):
        from lens import api
        return Design.from_lens(api.from_prescription(p), p.get('name', ''))

    def prescription(self):
        from lens import api
        return api.to_prescription(self.lens())

    def copy(self, row=None): return Design(self.row.copy() if row is None else row, self.S.copy(), self.name, self.f_tok)


# ---------------------------------------------------------------------------------------------------- physics
def optics(designs):
    """tokphys numbers for a list of designs (one batch): image errors (B, 11), per-token error contributions (B, L, 11),
    and the paraxial ray heights (f units) per slot."""
    x, kind, cem = _tensors([d.row for d in designs]); S = torch.tensor(np.stack([d.S for d in designs]), dtype=F64)
    with torch.no_grad():
        o = TP.optics(x, kind, cem, S); e = TP.image_errors(o, S).numpy()
        B, S2, _ = o['per'].shape; L = S2 // 2; per = o['per'].reshape(B, L, 2, 7).sum(2)          # Seidel sums per token
        rep = lambda a: a[:, None].expand(B, L).reshape(-1)
        oo = dict(sums=per.reshape(B * L, 7), nk=rep(o['nk']), uk=rep(o['uk']))
        tok_e = TP.image_errors(oo, S.repeat_interleave(L, 0)).reshape(B, L, -1).numpy()
    return dict(e=e, tok_e=tok_e, o={k: (v.numpy() if torch.is_tensor(v) else v) for k, v in o.items()}, kind=kind.numpy())


def targets_for(start_e, spec=None):
    """Target per image-error column (B=1 vector of 11) from the start's errors and the caller's spec:
    spec maps a group name to 'keep' (the start's value), 'zero', 'band' (the start's value clipped into +-BAND
    tolerances), a number (um; fraction for distortion) or ('scale', k) (k x the start's value).
    Default: spherical and axial colour 'keep', the rest 'band'."""
    spec = dict(spec or {}); t = np.zeros(11)
    for g in GROUPS:
        how = spec.get(g, 'keep' if g in KEEP_DEFAULT else 'band'); c = COLS[g]; v = start_e[c]
        if how == 'keep': t[c] = v
        elif how == 'zero': t[c] = 0.0
        elif how == 'band': t[c] = np.clip(v, -BAND * TOL[c], BAND * TOL[c])
        elif isinstance(how, (tuple, list)) and how[0] == 'scale': t[c] = float(how[1]) * v
        else: t[c] = float(how)
    return t


def _huber(a): return np.where(a < 1, 0.5 * a * a, a - 0.5)


def aberration_cost(e, target, weights=None):
    """(total, per group) distance from the target: weighted mean over each group's columns of Huber(max(|e - t| / tol
    - DEAD, 0)); total normalised by the sum of weights (so one tolerance outside the dead zone everywhere ~ 0.5)."""
    w = dict(WEIGHTS, **(weights or {})); e = np.atleast_2d(e); d = np.maximum(np.abs(e - target) / TOL - DEAD, 0.0); h = _huber(d)
    per = {g: h[:, COLS[g]].mean(1) for g in GROUPS}; tot = sum(w[g] * per[g] for g in GROUPS) / sum(w.values())
    return tot, per


def group_values(e):
    """Signed value per group (um; distortion in %): the column of largest size within each group (field-wise)."""
    e = np.asarray(e); out = {}
    for g in GROUPS:
        c = COLS[g]; v = e[c] * (100.0 if g == 'distortion' else 1.0); out[g] = float(v[np.argmax(np.abs(v))])
    return out


def token_load(ph, b, weights=None):
    """Aberration load per token of design b: sum over the priority groups of weight x |contribution| / tolerance.
    High load = a token doing a lot of the correcting (or the damage): where moves are worth trying."""
    w = dict(WEIGHTS, **(weights or {})); te = np.abs(ph['tok_e'][b]) / TOL; return sum(w[g] * te[:, COLS[g]].sum(1) for g in GROUPS)


# ---------------------------------------------------------------------------------------------------- form
def form(d, ph=None, b=0):
    """Sound-form numbers (scale-free, paraxial, as form-check/form.py and rim-check/rim.py) and per-element arrays."""
    ph = ph or optics([d]); o = ph['o']; r = d.row; L = len(r)
    Y = np.abs(o['Y'][b][:2 * L]); YB = np.abs(o['YB'][b][:2 * L]); h = Y + YB              # marginal at f-number, chief at full field
    el = elements(r); fno = d.S[1]
    c1 = r[el, K['c_front']]; c2 = r[el, K['c_back']]; t = r[el, K['thick']]; nd = r[el, K['nd']]
    h1 = h[2 * el]; h2 = h[2 * el + 1]
    cp = np.array([i > 0 and r[i - 1, K['kind']] == TK.ELEM and r[i - 1, K['cem']] > 0.5 for i in el])
    D = 2 * np.where(cp, h2, np.maximum(h1, h2)); td = t / np.maximum(D, 1e-9)   # as form-check/form.py: a cemented element's diameter from its own back surface
    bend = np.where(np.abs(c1 - c2) > 1e-9, (c1 + c2) / np.where(np.abs(c1 - c2) > 1e-9, c1 - c2, 1.0), 0.0); bend = np.clip(np.abs(bend), 0, 50)
    phi = (nd - 1) * (c1 - c2)
    rim = max(np.max(np.abs(c1) * Y[2 * el]), np.max(np.abs(c2) * Y[2 * el + 1])) * fno / 2
    sag = lambda c, y: c * y * y / (1 + np.sqrt(np.clip(1 - (c * y) ** 2, 0, 1)))
    R = np.maximum(h1, h2); edge_f = t - sag(c1, np.minimum(R, h1)) + sag(c2, np.minimum(R, h2))   # paraxial clear apertures, flats beyond
    edge_mm = edge_f * d.S[0]; floor = np.maximum(EDGE_MIN_MM, EDGE_K * D * d.S[0])
    return dict(td=float(td.max()), bend=float(bend.max()), phisum=float(np.abs(phi).sum()), rim=float(rim), td_el=td, bend_el=bend, phi_el=phi,
                D=float(D.max()), edge_short_mm=float(np.maximum(floor - edge_mm, 0).max()), edge_el=edge_mm, wide=bool(d.S[0] <= 35.5))


def form_cost(fm, fno):
    """Barrier-like cost: 0 well inside the real lenses' 95th percentiles, rising from 85% of each limit; plus a soft
    pull of the thickest element towards the real median thickness / diameter; plus the wide-lens rim slope."""
    L = form_limits(fno); r = lambda v, lim: max(v / lim - 0.85, 0.0) / 0.15
    c = r(fm['td'], L['td']) ** 2 + r(fm['bend'], L['bend']) ** 2 + r(fm['phisum'], L['phisum']) ** 2
    c += 0.5 * max(fm['td'] / L['td_median'] - 1.0, 0.0)
    if fm['wide']: c += r(fm['rim'], RIM_WIDE) ** 2
    return float(c)                     # edges: the ray-traced shortfall is in construction_cost (paraxial apertures overstate vignetted ones)


def sound_flags(fm, fno):
    """Which form-check limits a design breaks (the form-check's 'sound' = none)."""
    L = form_limits(fno); f = []
    if fm['td'] > L['td']: f.append('thick/diameter')
    if fm['bend'] > L['bend']: f.append('bending')
    if fm['phisum'] > L['phisum']: f.append('power')
    if fm['wide'] and fm['rim'] > RIM_WIDE: f.append('wide rim')
    return f


# ---------------------------------------------------------------------------------------------------- construction
_RHO = None


def densities():
    global _RHO
    if _RHO is None:
        dd = json.load(open(os.path.join(DATA, 'glass_density.json'))); _RHO = np.array([dd.get(g['name'], 3.0) for g in TG.CAT])
    return _RHO


def _sag(c, r): return c * r * r / (1 + np.sqrt(1 - np.clip((c * r) ** 2, 0, 1)))


def construction(d, bar=BAR):
    """Ray-traced build numbers under the bar (64 rays, no MTF): valid, worst rule margin, glass mass (g) and its
    residual against the real-lens fit, mounting diameter (mm), thinnest edge vs the floor max(1 mm, 0.025 D), glass
    cost, length (mm), back focus (mm). None if the row is not a layout of the package's models."""
    return construction_many([d], bar)[0]


def construction_many(designs, bar=BAR):
    """construction() for many designs, traced in one batch per layout."""
    out = [None] * len(designs); groups = {}
    for k, d in enumerate(designs):
        try: (N, (X, G, T, _)), = TK.from_tokens(d.row[None]).items()
        except (KeyError, ValueError, AssertionError): continue
        groups.setdefault((N, int(T[0])), []).append((k, X[0], G[0]))
    for (N, t), items in groups.items():
        M = models.get(N); M.set_bar(bar); X = np.stack([i[1] for i in items]); G = np.stack([i[2] for i in items]); S = np.stack([designs[i[0]].S for i in items])
        with torch.no_grad(): o = M.evaluate(X, G, np.full(len(X), t), S, nray=64, mtf=False)
        g = lambda k: o[k].detach().cpu().numpy().astype(float); fmm = S[:, :1]
        c1, c2, th_, h1, h2 = g('el_c1') / fmm, g('el_c2') / fmm, g('el_t') * fmm, g('el_h1') * fmm, g('el_h2') * fmm
        R = np.maximum(h1, h2); rr = R[..., None] * np.linspace(0, 1, 49)
        th = th_[..., None] - _sag(c1[..., None], np.minimum(rr, h1[..., None])) + _sag(c2[..., None], np.minimum(rr, h2[..., None]))
        vol = np.trapezoid(2 * np.pi * rr * np.clip(th, 0, None), rr, axis=-1) / 1000; real = th_ > 0; rho = densities()[G]
        marg = g('margins'); valid = o['valid'].cpu().numpy(); rays = o['rays_ok'].cpu().numpy(); cost = g('cost'); trk = g('track_f'); bf = g('bf_mm')
        for j, (k, _, _) in enumerate(items):
            f, fno, hf = S[j, :3]; mass = float((vol[j] * rho[j])[real[j]].sum()); floor = np.maximum(EDGE_MIN_MM, EDGE_K * 2 * R[j])
            resid = math.log(max(mass, 1e-6)) - (MASS_COEF[0] + MASS_COEF[1] * math.log(f) + MASS_COEF[2] * math.log(f / fno) + MASS_COEF[3] * math.log(math.tan(math.radians(hf))) + MASS_COEF[4] * N)
            mj = marg[j]; fin = np.isfinite(mj)
            out[k] = dict(valid=bool(valid[j]), rays_ok=bool(rays[j]), margin=float(mj[fin].min()) if fin.any() else -10.0, mass_g=mass, mass_resid=float(resid),
                          diam_mm=float(2 * R[j][real[j]].max()), edge_short_mm=float(np.maximum(floor - th[j, :, -1], 0)[real[j]].max()), cost=float(cost[j]),
                          length_mm=float(trk[j] * f), bf_mm=float(bf[j]), N=N)
    return out


def construction_cost(c, c0):
    """Cost of the build numbers, relative to the start's c0: invalid rules, mass above the real fit (and above the
    start), edge-floor shortfall, glass cost and length growth."""
    if c is None: return 50.0
    k = 0.0 if c['valid'] else 3.0 + min(-c['margin'], 5.0)
    k += max(c['mass_resid'], 0.0) + 2.0 * max(c['mass_resid'] - c0['mass_resid'], 0.0)     # 2x the glass of the start costs 1.4
    k += (c['edge_short_mm'] / 0.5) ** 2 + 0.5 * max(math.log(max(c['cost'], 1e-3) / max(c0['cost'], 1e-3)), 0.0)
    k += max(c['length_mm'] / c0['length_mm'] - 1.1, 0.0) * 2
    return float(k)


# ---------------------------------------------------------------------------------------------------- moves
@dataclass
class Move:
    kind: str                 # nudge, bend, thin, glass, stop, cement, uncement, split, merge, remove, add
    where: int = -1           # element number (0-based) or token position
    arg: object = None
    level: int = 0            # 0 nudge-size, 1 discrete swap, 2 structure change
    refill: tuple = ()        # token indices of the NEW row to refill (re-solve)
    note: str = ''

    def text(self):
        return self.note or f'{self.kind} {self.where}'


LEVEL = dict(nudge=0, bend=0, thin=0, glass=1, stop=1, cement=1, uncement=1, split=2, merge=2, remove=2, add=2)
TAU_LEVEL = (0.0, 0.25, 0.5)                   # smallest tau at which each move level is allowed


def _power(r, i): return (r[i, K['nd']] - 1) * (r[i, K['c_front']] - r[i, K['c_back']])


def _cem_prev(r, i): return i > 0 and r[i - 1, K['kind']] == TK.ELEM and r[i - 1, K['cem']] > 0.5


def _cem_next(r, i): return r[i, K['cem']] > 0.5


def bend(row, e, dq):
    """Element e keeps its thin-lens power, shape factor q -> q + dq; a shared cemented surface moves with it."""
    r = row.copy(); i = elements(r)[e]; c1, c2 = r[i, K['c_front']], r[i, K['c_back']]
    if abs(c1 - c2) < 1e-6: return None
    q = (c1 + c2) / (c1 - c2) + dq; s = (c1 - c2) / 2; r[i, K['c_front']], r[i, K['c_back']] = s * (q + 1), s * (q - 1)
    if _cem_prev(r, i): r[i - 1, K['c_back']] = r[i, K['c_front']]
    if _cem_next(r, i): r[i + 1, K['c_front']] = r[i, K['c_back']]
    return r


def thin(row, e, frac):
    """Element e's centre thickness x frac (>= 0.005 f); the space after it takes up the difference, so the rest stays put."""
    r = row.copy(); i = elements(r)[e]; t = r[i, K['thick']]; t2 = max(t * frac, 0.005); r[i, K['thick']] = t2
    if not _cem_next(r, i) and i < len(r) - 1: r[i, K['space']] += t - t2
    return r


def swap_glass(row, e, g):
    """Element e's glass -> catalogue glass g; curvatures scaled so its thin-lens power stays (shared surfaces follow)."""
    r = row.copy(); i = elements(r)[e]; k = (r[i, K['nd']] - 1) / (TG.NDVD[g, 0] - 1)
    r[i, K['c_front']] *= k; r[i, K['c_back']] *= k; set_glass(r, i, g)
    if _cem_prev(r, i): r[i - 1, K['c_back']] = r[i, K['c_front']]
    if _cem_next(r, i): r[i + 1, K['c_front']] = r[i, K['c_back']]
    return r


def move_stop(row, j):
    """The stop moved into the air gap after token j of the row without the stop (split half and half)."""
    r = row.copy(); s = stop_index(r); st = r[s].copy(); sp = st[K['space']]
    if s > 0: r[s - 1, K['space']] += sp
    r = np.delete(r, s, 0)
    if j < 0 or j >= len(r) - 1 or r[j, K['cem']] > 0.5: return None
    g = max(r[j, K['space']], 0.004); r[j, K['space']] = g / 2; st[K['space']] = g / 2
    return np.concatenate([r[:j + 1], st[None], r[j + 1:]], 0)


def merge(row, e, keep='stronger'):
    """Elements e and e + 1 (neighbours, no stop between) -> one element of one of their glasses with their summed
    thin-lens power; the outer surfaces keep their curvature where they are cemented to a neighbour. Thickness 0.7 x
    the pair's; the space after it keeps the rest of the train in place."""
    r = row.copy(); el = elements(r)
    if e + 1 >= len(el) or el[e + 1] != el[e] + 1 or len(el) <= models.N_MIN: return None
    i, j = el[e], el[e + 1]; P = _power(r, i) + _power(r, j)
    gi = i if (keep == 'stronger' and abs(_power(r, i)) >= abs(_power(r, j))) or keep == 'first' else j
    new = r[gi].copy(); n = new[K['nd']]
    if _cem_next(r, j):                                  # back surface fixed by the next element's front
        c2 = r[j, K['c_back']]; c1 = c2 + P / (n - 1)
        if _cem_prev(r, i): return None
    else:
        c1 = r[i, K['c_front']]; c2 = c1 - P / (n - 1)
    new[K['c_front']], new[K['c_back']] = c1, c2
    span = r[i, K['thick']] + r[i, K['space']] + r[j, K['thick']]; t = 0.7 * (r[i, K['thick']] + r[j, K['thick']])
    new[K['thick']] = t; new[K['cem']] = r[j, K['cem']]
    new[K['space']] = 0.0 if new[K['cem']] > 0.5 else (r[j, K['space']] + span - t if j < len(r) - 1 else 0.0)
    if new[K['cem']] > 0.5 and j + 1 < len(r): pass                    # remaining span goes nowhere: cemented train shortens
    if j == len(r) - 1: new[K['space']] = 0.0
    return np.concatenate([r[:i], new[None], r[j + 1:]], 0)


def _glass_neighbours(g, kind, k=2, rng=None):
    """Allowed catalogue glasses near g in a direction: 'index' (higher nd, similar vd), 'disp_lo' / 'disp_hi' (lower /
    higher dispersion at similar nd), 'cheaper', 'anomalous' (largest |dPgF| of the same sign of vd side)."""
    nd, vd = TG.NDVD[g]; ok = ~TG.CUT.copy(); ok[g] = False; N_, V_ = TG.NDVD[:, 0], TG.NDVD[:, 1]; pr = TG.PRICE.cpu().numpy() if torch.is_tensor(TG.PRICE) else np.asarray(TG.PRICE)
    dist = ((N_ - nd) / 0.05) ** 2 + ((V_ - vd) / 8.0) ** 2
    if kind == 'index': m = ok & (N_ > nd + 0.02) & (np.abs(V_ - vd) < 8)
    elif kind == 'disp_lo': m = ok & (V_ > vd + 3) & (np.abs(N_ - nd) < 0.08)
    elif kind == 'disp_hi': m = ok & (V_ < vd - 3) & (np.abs(N_ - nd) < 0.08)
    elif kind == 'cheaper': m = ok & (pr < pr[g] - 1e-9)
    elif kind == 'anomalous':
        m = ok & (np.abs(V_ - vd) < 12) & (np.abs(TG.DPGF) > abs(TG.DPGF[g]) + 0.005); dist = dist - 50 * np.abs(TG.DPGF)
    else: raise ValueError(kind)
    c = np.flatnonzero(m); return list(c[np.argsort(dist[c])][:k])


def _add_glass(power):
    """A plain catalogue glass for an added element: a lanthanum crown for a positive one, a dense flint for a negative one."""
    names = ('N-LAK9', 'N-LAK10', 'N-SK16') if power > 0 else ('N-SF6', 'N-SF5', 'SF2')
    by = {gg['name']: i for i, gg in enumerate(TG.CAT)}
    for n in names:
        if n in by and not TG.CUT[by[n]]: return by[n]
    return int(np.flatnonzero(~TG.CUT)[0])


def propose(d, ph, b, tau, rng, n_max=40, weights=None):
    """Candidate moves for design d (batch row b of optics ph), the more and bigger the larger tau. Element moves are
    aimed at the tokens that carry the most aberration load and at the elements that break the form limits."""
    r = d.row; el = elements(r); N = len(el); load = token_load(ph, b, weights)[:len(r)]; fm = form(d, ph, b); L = form_limits(d.S[1])
    eload = load[el]; order = list(np.argsort(-eload)); top = order[:max(2, int(round(2 + 4 * tau)))]
    nbr = lambda i: tuple(sorted({max(i - 1, 0), i, min(i + 1, len(r) - 1)})) if tau >= 0.5 else (i,)
    out = [Move('nudge', -1, None, 0, tuple(range(len(r))), 'nudge every number (third-order re-balance)')]
    dqs = [0.3 * (0.5 + tau), -0.3 * (0.5 + tau)] + ([1.0, -1.0] if tau >= 0.5 else [])
    for e in top:                                                     # bending where the load is
        for dq in dqs: out.append(Move('bend', int(e), dq, 0, (int(el[e]),), f'bend element {e + 1} (q {dq:+.2f})'))
    over = [e for e in range(N) if fm['td_el'][e] > 0.85 * L['td'] or fm['td_el'][e] > 1.3 * L['td_median']]
    for e in over or list(np.argsort(-fm['td_el'])[:1]):              # thinning the thick ones
        out.append(Move('thin', int(e), 0.75, 0, nbr(int(el[e])), f'thin element {e + 1} to 75%'))
    for e in [e for e in range(N) if fm['bend_el'][e] > 0.85 * L['bend']]:
        q = (r[el[e], K['c_front']] + r[el[e], K['c_back']]) / (r[el[e], K['c_front']] - r[el[e], K['c_back']] + 1e-12)
        out.append(Move('bend', int(e), -0.4 * q, 0, (int(el[e]),), f'unbend element {e + 1} (|q| {abs(q):.1f} -> {0.6 * abs(q):.1f})'))
    if fm['wide'] and fm['rim'] > 0.85 * RIM_WIDE:                  # wide lens too curved to open up: the steepest element
        Y = np.abs(ph['o']['Y'][b][:2 * len(r)]); sr = np.maximum(np.abs(r[el, K['c_front']]) * Y[2 * el], np.abs(r[el, K['c_back']]) * Y[2 * el + 1])
        e = int(np.argmax(sr)); top = [e] + [x for x in top if x != e]
        for dq in (0.5, -0.5): out.append(Move('bend', e, dq, 0, (int(el[e]),), f'bend steep element {e + 1} (q {dq:+.2f}, rim slope)'))
        out.append(Move('thin', e, 0.85, 0, nbr(int(el[e])), f'thin steep element {e + 1} (rim slope)'))
        if tau >= TAU_LEVEL[2] and N < models.N_MAX: out.append(Move('split', e, None, 2, (int(el[e]), int(el[e]) + 1), f'split steep element {e + 1} (rim slope)'))
    if tau >= TAU_LEVEL[1]:
        for e in top[:max(2, int(round(1 + 3 * tau)))]:              # glass moves
            g = int(r[el[e], K['glass']])
            for kind in ('index', 'disp_lo', 'disp_hi', 'anomalous', 'cheaper'):
                for g2 in _glass_neighbours(g, kind, 1 if tau < 0.75 else 2):
                    out.append(Move('glass', int(e), int(g2), 1, nbr(int(el[e])), f'element {e + 1} glass {TG.CAT[g]["name"]} -> {TG.CAT[g2]["name"]} ({kind})'))
        s = stop_index(r); rs = np.delete(r, s, 0)                    # stop one gap forward / back
        gaps = [j for j in range(len(rs) - 1) if rs[j, K['cem']] < 0.5]; here = max(s - 1, -1)
        for j in gaps:
            if j != here and abs(j - here) <= (1 if tau < 0.75 else 2): out.append(Move('stop', j, None, 1, (), f'stop to the gap after token {j + 1}'))
        for e in range(N - 1):
            i = el[e]
            if el[e + 1] == i + 1 and r[i, K['cem']] < 0.5 and r[i, K['space']] < 0.02 and np.sign(_power(r, i)) != np.sign(_power(r, el[e + 1])):
                out.append(Move('cement', e, None, 1, (int(i), int(i) + 1), f'cement elements {e + 1}+{e + 2}'))
            if r[i, K['cem']] > 0.5: out.append(Move('uncement', e, None, 1, (int(i), int(i) + 1), f'uncement elements {e + 1}+{e + 2}'))
    if tau >= TAU_LEVEL[2]:
        if N < models.N_MAX:
            for e in top[:3]: out.append(Move('split', int(e), None, 2, (int(el[e]), int(el[e]) + 1), f'split element {e + 1}'))
        if N > models.N_MIN:
            for e in range(N - 1):
                if el[e + 1] == el[e] + 1:
                    out.append(Move('merge', e, 'stronger', 2, (int(el[e]),) + ((int(el[e]) + 1,) if el[e] + 1 < len(r) - 1 else ()), f'merge elements {e + 1}+{e + 2}'))
            low = list(np.argsort(np.abs([_power(r, i) for i in el]))[:2]) + list(np.argsort(eload)[:1])
            for e in sorted(set(int(x) for x in low)):
                out.append(Move('remove', e, None, 2, (max(int(el[e]) - 1, 0), min(int(el[e]), len(r) - 2)), f'remove element {e + 1}'))
        if N < models.N_MAX:
            s = stop_index(r)
            for pos, P in ((s, 0.15), (s + 1, 0.15), (len(r) - 1, -0.2), (0, -0.1)):
                if 0 <= pos < len(r) and not (pos > 0 and r[pos - 1, K['cem']] > 0.5):
                    out.append(Move('add', pos, P, 2, (pos,), f'add a {"positive" if P > 0 else "negative"} element at token {pos + 1}'))
    if len(out) > n_max:                                              # keep the nudge, sample the rest (structure moves kept)
        keep = [out[0]] + [m for m in out[1:] if m.level == 2]; rest = [m for m in out[1:] if m.level < 2]
        k = max(n_max - len(keep), 0); idx = rng.choice(len(rest), min(k, len(rest)), replace=False) if rest else []
        out = keep + [rest[i] for i in sorted(idx)]
    return out


def apply(d, m):
    """The new row of move m on design d (None if it cannot be made), and the move with its refill tokens fixed."""
    r = d.row
    try:
        if m.kind == 'nudge': return r.copy(), m
        if m.kind == 'bend': return bend(r, m.where, m.arg), m
        if m.kind == 'thin': return thin(r, m.where, m.arg), m
        if m.kind == 'glass': return swap_glass(r, m.where, m.arg), m
        if m.kind == 'stop':
            n = move_stop(r, m.where)
            if n is None: return None, m
            s = stop_index(n); m.refill = tuple(i for i in (s - 1, s) if 0 <= i < len(n)); return n, m
        if m.kind == 'cement': return TK.cement(r, m.where), m
        if m.kind == 'uncement': return TK.uncement(r, m.where, gap=0.003), m
        if m.kind == 'split': return TK.split(r, m.where), m
        if m.kind == 'merge':
            n = merge(r, m.where, m.arg)
            if n is None: return None, m
            m.refill = tuple(i for i in m.refill if i < len(n)); return n, m
        if m.kind == 'remove':
            n = TK.remove(r, m.where)
            if n is None or len(elements(n)) < models.N_MIN: return None, m
            m.refill = tuple(i for i in m.refill if i < len(n)) or (0,); return n, m
        if m.kind == 'add':
            n = TK.add(r, m.where, _add_glass(m.arg), power=m.arg, thick=0.02, gap=0.003); return n, m
    except (IndexError, ValueError):
        return None, m
    raise ValueError(m.kind)


# ---------------------------------------------------------------------------------------------------- refill
class PhysicsRefiller:
    """CPU refill: damped Gauss-Newton on the curvatures, thicknesses and spaces of the chosen tokens (all tokens for a
    nudge) so the third-order errors return to the targets, the form stays inside the real-lens limits, edges stay above
    the floor, the back focus stays in its window, with a pull towards the edited numbers (it repairs, it does not
    redesign). Exact tokphys optics with autograd; glass fixed. Returns [(row, None)]."""
    def __init__(self, iters=8, pull=0.3, lam=1e-2):
        self.iters, self.pull, self.lam = iters, pull, lam; self._edge0 = None

    def _resid(self, x, kind, cem, S, tgt, w, x0, scale, lim):
        """Residuals (B, R) of B variants x (B, L, 7) of one row (kind, cem, S of that row, broadcast)."""
        B = len(x); kb = kind.expand(B, -1); cb = cem.expand(B, -1); Sb = S.expand(B, -1)
        o = TP.optics(x, kb, cb, Sb); e = TP.image_errors(o, Sb); tol = torch.tensor(TOL, dtype=F64)
        d = (e - tgt) / tol; r = [torch.sign(d) * torch.relu(d.abs() - DEAD) * w]
        relu = torch.relu; el = (kb == TP.ELEM).to(F64)
        Y = o['Y'].abs(); YB = o['YB'].abs(); h = Y + YB
        c1 = x[..., TP.C_FRONT]; c2 = x[..., TP.C_BACK]; t = x[..., TP.THICK]; f0 = o['f0'][:, None]
        hh1, hh2 = h[:, 0::2] * f0, h[:, 1::2] * f0                                   # in the row's own units
        cp = torch.zeros_like(cb); cp[:, 1:] = cb[:, :-1] & (kb[:, :-1] == TP.ELEM)
        D = 2 * torch.where(cp, hh2, torch.maximum(hh1, hh2))
        td = t / D.clamp(min=1e-9) * el
        r.append(relu(td / lim['td'] - 0.85) / 0.15 * el)
        dc = c1 - c2; q = torch.where(dc.abs() > 1e-9, (c1 + c2) / torch.where(dc.abs() > 1e-9, dc, torch.ones_like(dc)), torch.zeros_like(c1))
        r.append(relu(q.abs() / lim['bend'] - 0.85) / 0.15 * el)
        sag = lambda c, y: c * y * y / (1 + torch.sqrt((1 - (c * y) ** 2).clamp(min=1e-6)))
        R = torch.maximum(hh1, hh2)
        edge = (t - sag(c1, torch.minimum(R, hh1)) + sag(c2, torch.minimum(R, hh2))) / f0 * Sb[:, :1]
        floor = torch.clamp(EDGE_K * 2 * R / f0 * Sb[:, :1], min=EDGE_MIN_MM)
        if self._edge0 is None: self._edge0 = edge[:1].detach().clone()        # paraxial edges overstate vignetted apertures:
        floor = torch.minimum(floor, self._edge0.expand_as(floor))              # only forbid making an edge shorter than it was
        r.append(relu(floor - edge) / 0.3 * el)
        if float(Sb[0, 0]) <= 35.5:                                               # wide: rim slope opened to f/2 <= RIM_WIDE
            cs = o['curv']; rim = (cs * o['Y']).abs() * Sb[:, 1:2] / 2
            r.append(relu(rim - 0.95 * RIM_WIDE) / 0.05)
        r.append(10 * relu(-o['f0'])[:, None])
        bfm = o['bf'] * Sb[:, 0]; r.append(torch.stack([relu(Sb[:, 3] - bfm), relu(bfm - Sb[:, 4])], 1) / 2.0)
        r.append(relu(0.005 * f0 - t) / (0.005 * f0) * el)
        r.append(self.pull * ((x - x0)[..., :4] / scale).flatten(1))
        return torch.nan_to_num(torch.cat(r, 1), nan=1e3, posinf=1e3, neginf=-1e3)

    def refill(self, d, row, free, tgt, n=1, seed=0, weights=None):
        x, kind, cem = _tensors([row]); S = torch.tensor(d.S[None], dtype=F64); tgt = torch.tensor(tgt, dtype=F64)
        wg = dict(WEIGHTS, **(weights or {})); w = np.zeros(11)
        for g in GROUPS: w[COLS[g]] = math.sqrt(wg[g] / len(COLS[g]))
        w = torch.tensor(w, dtype=F64); lim = form_limits(d.S[1]); x0 = x.clone()
        el = kind[0] == TP.ELEM; L = x.shape[1]
        mask = torch.zeros(L, 7, dtype=torch.bool); free = [i for i in free if 0 <= i < L] or list(range(L))
        for i in free:
            if el[i]: mask[i, [TP.C_FRONT, TP.C_BACK, TP.THICK]] = True
            if i < L - 1: mask[i, TP.SPACE] = True
            if i > 0: mask[i - 1, TP.SPACE] = True
        for i in range(L):                                            # cemented gaps are not free; last token's space is solved
            if cem[0, i] or i == L - 1: mask[i, TP.SPACE] = False
        for i in range(L - 1):                                        # a cemented joint is one surface: the front of i + 1 follows i
            if cem[0, i] and el[i]:
                if mask[i + 1, TP.C_FRONT]: mask[i, TP.C_BACK] = True
                mask[i + 1, TP.C_FRONT] = False
        idx = mask.flatten().nonzero()[:, 0]
        if len(idx) == 0: return [(row, None)]
        scale = torch.tensor([0.5, 0.5, 0.02, 0.02], dtype=F64); col = idx % 7
        tie = [i for i in range(L - 1) if cem[0, i] and el[i]]

        def build(P):                                                 # P (B, p) -> x (B, L, 7)
            xx = x0.reshape(1, -1).repeat(len(P), 1); xx[:, idx] = P; xx = xx.reshape(len(P), L, 7)
            for i in tie: xx[:, i + 1, TP.C_FRONT] = xx[:, i, TP.C_BACK]
            return xx
        f = lambda P: self._resid(build(P), kind, cem, S, tgt, w, x0, scale, lim)
        self._edge0 = None; f(x0.reshape(1, -1)[:, idx])                      # sets the start's edges
        p = x0.reshape(-1)[idx].clone(); lam = self.lam; rr = f(p[None])[0]; cost = float((rr ** 2).sum()); np_ = len(p)
        with torch.no_grad():
            for _ in range(self.iters):
                hstep = 1e-6 * p.abs().clamp(min=1e-2)
                Pp = p[None].repeat(np_, 1) + torch.diag(hstep)
                J = ((f(Pp) - rr[None]) / hstep[:, None]).T                        # (R, p)
                J = torch.nan_to_num(J, nan=0.0, posinf=0.0, neginf=0.0)
                A = J.T @ J; g = J.T @ rr; A = A + lam * torch.diag(torch.diag(A).clamp(min=1e-9)) + 1e-12 * torch.eye(np_, dtype=F64)
                st = -torch.linalg.solve(A, g)
                lim_ = 0.2 * p.abs().clamp(min=0.01); st = torch.maximum(torch.minimum(st, lim_), -lim_); pn = p + st
                pn = torch.where((col == TP.SPACE) & (pn < 0), torch.zeros_like(pn), pn)
                pn = torch.where((col == TP.THICK) & (pn < 0.003), torch.full_like(pn, 0.003), pn)
                rn = f(pn[None])[0]; cn = float((rn ** 2).sum())
                if np.isfinite(cn) and cn < cost: p, rr, cost, lam = pn, rn, cn, lam * 0.3
                else: lam *= 10
                if lam > 1e6: break
        xx = build(p[None]).numpy()[0]; out = row.copy()
        for j, k in enumerate(('c_front', 'c_back', 'thick', 'space')): out[:, K[k]] = xx[:, j]
        return [(out, None)]


class NetworkRefiller:
    """Refill with the lookjob15 network (lens.seqgen15.Denoiser15, infilling): every field of the chosen tokens (and the
    space in front of them) is generated, the rest of the lens is given exactly; asks for 'good under lj16' with split
    guidance as the job's gate. keep_glass: the move's glass choice is given (default); otherwise the network picks the
    glass of the refilled tokens. Each call returns n samples [(row, polish-head chance)]. The polish head is the
    learned predictor used only as the search's last filter."""
    def __init__(self, net_path=None, net=None, device='cpu', steps=30, keep_glass=True, t_known=0.0, split=(2.0, 1.0), heads_at=0.3):
        from lens import seqgen15 as SG15
        self.SG15 = SG15
        if net is None: net, norm, qn, _ = SG15.load_net(net_path, device)
        else: net, norm, qn = net
        self.net, self.norm, self.qn = net, norm, qn; self.steps, self.keep_glass, self.t_known, self.split, self.heads_at = steps, keep_glass, t_known, split, heads_at

    def refill(self, d, row, free, tgt=None, n=2, seed=0, weights=None):
        from lens import seqgen as SG
        SG15 = self.SG15; L = SG.L_MAX
        if len(row) > L: return []
        row = _clean(row).copy(); k = d.f_tok / max(efl(row), 1e-9)                # to the bank's scale (the network's units)
        row[:, K['c_front']] /= k; row[:, K['c_back']] /= k; row[:, K['thick']] *= k; row[:, K['space']] *= k
        st = np.zeros((n, L, TK.NF)); st[:, :len(row)] = row
        fm = SG.field_mask(st); known = fm.copy(); free = [i for i in free if 0 <= i < len(row)] or list(range(len(row)))
        for i in free:
            known[:, i, :] = False
            if self.keep_glass and row[i, K['kind']] == TK.ELEM: known[:, i, SG15.GLS] = fm[:, i, SG15.GLS]
            if i > 0: known[:, i - 1, SG.CONT.index('space')] = False
        S = np.repeat(d.S[None], n, 0)
        out, h = SG15.sample(self.net, self.norm, self.qn, st, S, known=known, known_tok=st, t_known=self.t_known, steps=self.steps,
                             split=self.split, seed=seed, heads_at=self.heads_at, snap_glass_at=0.3 if not self.keep_glass else None)
        res = []
        for b in range(n):
            r = out[b][:len(row)].copy(); el = r[:, K['kind']] == TK.ELEM; bad = el & (r[:, K['glass']] < 0)
            if bad.any():
                gi = TG.snap_glass3(r[bad][:, [K['nd'], K['vd'], K['dpgf']]]); r[bad, K['glass']] = gi
                for j, g in zip(np.flatnonzero(bad), gi): set_glass(r, j, int(g))
            for j in np.flatnonzero(el): set_glass(r, j, int(r[j, K['glass']]))      # exact catalogue numbers
            r[:, K['thick']] = np.where(el, np.maximum(r[:, K['thick']], 0.003), 0); r[:, K['space']] = np.maximum(r[:, K['space']], 0)
            for j in range(len(r) - 1):
                if el[j] and r[j, K['cem']] > 0.5: r[j + 1, K['c_front']] = r[j, K['c_back']]; r[j, K['space']] = 0
            res.append((r, None if h is None else float(1 / (1 + math.exp(-h[b, 0])))))
        return res


# ---------------------------------------------------------------------------------------------------- polish and checks
def sound_polish(designs, iters=30, bar=BAR, form_w=1.0, targets=None, aberr_w=0.5, weights=None, push_mtf=None, hold=True, form_hold=False, hold_q=None):
    """The package's ray-traced Levenberg-Marquardt polish (criteria.polish, the good floor, pushed targets) with extra
    residuals: sound form from the traced clear apertures (thickness / diameter and bending above 85% of the real-lens
    95th percentile, edges below max(1 mm, 0.025 D)), and, with targets (one 11-vector per design, from targets_for),
    the third-order image errors held at their targets outside the dead zone (weights 6:5:4:3:2:1 x aberr_w), so the
    polish keeps the designed balance instead of trading it for the bar's minimum. Layout and glasses fixed; a design
    counts as done only when it also meets the form limits.
    hold (default): back focus kept 0.02 mm above its minimum (it sat on it and failed by rounding); in
    safe mode (hold_q) air clearances and back focus are held at the input's margin clipped to 0.02-0.1 mm (tight
    0.2 mm air gaps closed between the 64-ray polish and the 1024-ray check). Holding them in bank repair cost
    rescues on non-wides (10 -> 6-7 of 12, also a flat 0.02 mm on every rule) but cut invalid wide results 7 -> 1 of 24,
    so bank repair does it for wides (f <= 35.5 mm, plus every glass rule 0.02 mm inside) and safe mode for all.
    form_hold (bool, or one per design): the form barriers start at max(85% of the limit, the input's own value) per
    element, i.e. the polish may not make the form worse but does not force a lens that passes the bar into the
    real-lens 95th percentile either (the Zuiko 28/2's 6.8 mm cemented flint is above it; forcing it cost 40% headroom).
    hold_q (vector of figure / floor ratios, as _ratios): hold every figure separately at 98% of these and push by ratio (so corner figures, with low floors, weigh
    as much as the axis): the safe mode for a sound, good start, where the polish may raise figures but not trade one for another (the Zuiko's corner sagittal fell 0.21 -> 0.12 while the eased
    fast-wide floor still passed it). Returns new designs (input order)."""
    out = [None] * len(designs); groups = {}
    for k, d in enumerate(designs):
        (N, (X, G, T, _)), = TK.from_tokens(d.row[None]).items(); groups.setdefault((N, int(T[0])), []).append((k, X[0], G[0]))
    wg = dict(WEIGHTS, **(weights or {})); wcol = np.zeros(11)
    for g in GROUPS: wcol[COLS[g]] = math.sqrt(wg[g] / len(COLS[g]))
    wcol = torch.tensor(wcol * aberr_w, dtype=F64); tolt = torch.tensor(TOL, dtype=F64)
    for (N, t), items in groups.items():                             # one layout per polish call: rows stay in input order
        M = models.get(N); C = models.criteria(N); M.set_bar(bar)
        X = np.stack([i[1] for i in items]); G = np.stack([i[2] for i in items]); T = np.full(len(items), t); S = np.stack([designs[i[0]].S for i in items])
        lims = [form_limits(s[1]) for s in S]; td_l = torch.tensor([l['td'] for l in lims]); bd_l = torch.tensor([l['bend'] for l in lims])
        tg = None if targets is None else torch.tensor(np.stack([targets[i[0]] for i in items]), dtype=F64)
        wide = bool(S[0, 0] <= 35.5) and tg is not None and form_w > 0
        orig = C.resid2; pm = push_mtf or C.PUSH['mtf']
        fhm = np.array([form_hold[i[0]] if isinstance(form_hold, (list, tuple, np.ndarray)) else bool(form_hold) for i in items])
        fh = None
        if hold or fhm.any():
            with torch.no_grad(): o0 = M.evaluate(TG.T(X, TG.DT), TG.T(G, torch.long), T, TG.T(S, TG.DT))
        if fhm.any():
            a0, b0, d0, _ = _form_terms(o0, TG.T(S, TG.DT), td_l[:, None], bd_l[:, None]); mk = torch.tensor(fhm)[:, None]
            fh = tuple(torch.where(mk, torch.nan_to_num(torch.clamp(v, min=0.0), nan=0.0), torch.zeros_like(v)) for v in (a0, b0, d0))
        if hold:
            with torch.no_grad(): q0 = _ratios(M, o0, C.FLOOR_STRICT)
            if hold_q is not None: hold_t = torch.clamp(0.98 * torch.as_tensor(np.asarray(hold_q), dtype=q0.dtype)[None].expand_as(q0), min=0.0)   # uncapped: no figure traded
            else: hold_t = torch.clamp(0.98 * q0.min(1).values, min=0.0, max=pm)[:, None]
            m0 = torch.nan_to_num(o0['margins'], nan=0.0)
            from lens import api as _api
            nm = _api.rule_names(M, int(t), S[0]); air = torch.tensor([i < len(nm) and ('air space' in nm[i] or 'back focus' in nm[i]) for i in range(m0.shape[1])])
            bfm = torch.tensor([i < len(nm) and 'back focus' in nm[i] for i in range(m0.shape[1])])
            marg_t = torch.where(bfm[None], torch.full_like(m0, 0.02), torch.full_like(m0, -1e9))   # back focus 0.02 mm inside (sat at -1e-14)
            if hold_q is not None or S[0, 0] <= 35.5:                          # safe mode, and wides: air and back focus held (<= 0.1 mm)
                marg_t = torch.where(air[None], torch.clamp(m0, min=0.02, max=0.10), torch.full_like(m0, 0.02))

        def resid2(Xb, Gb, Tb, Sb, floor, look=None, tol=None, push=None):
            o = M.evaluate(Xb, Gb, Tb, Sb); r, acc = C._parts(o, floor, None, look, tol)
            if push is not None: rp, accp = C._parts(o, floor, push, look, tol)
            reps = len(Xb) // len(td_l); tdl = td_l.repeat(reps)[:, None]; bdl = bd_l.repeat(reps)[:, None]
            a, b, dfc, real = _form_terms(o, Sb, tdl, bdl)
            if fh is not None:                                                  # form hold: no element worse than the input
                a = a - fh[0].repeat(reps, 1).to(a.dtype); b = b - fh[1].repeat(reps, 1).to(b.dtype); dfc = dfc - fh[2].repeat(reps, 1).to(dfc.dtype)
            fr = torch.cat([torch.relu(a) / 0.15 * real, torch.relu(b) / 0.15 * real, torch.relu(dfc) / 0.3 * real], 1) * form_w
            fr = torch.nan_to_num(fr, nan=1.0, posinf=1.0); fok = (fr.max(1).values <= 0) if form_w > 0 else torch.ones_like(acc)
            extra = [fr]
            if hold:
                qq = _ratios(M, o, floor); ht = hold_t.repeat(reps, 1).to(qq.dtype)
                if hold_q is not None: extra.append(torch.relu(ht - qq) / 0.02 * 2.0)   # safe mode: no figure below the start's
                if hold_q is not None: extra.append(torch.relu(pm - qq) / 0.2)     # safe mode: push by ratio (all figures alike)
                mt = marg_t.repeat(reps, 1).to(o['margins'].dtype)
                extra.append(torch.nan_to_num(torch.relu(mt - o['margins']) / 0.01, nan=10.0, posinf=10.0))
            if tg is not None:
                tok = TK.to_tokens(Xb.detach().cpu().numpy(), Gb.detach().cpu().numpy(), np.asarray(Tb), N); x, kind, cem = _tensors(list(tok))
                with torch.no_grad(): e = TP.image_errors(TP.optics(x, kind, cem, Sb.to(F64)), Sb.to(F64))
                dd = (e - tg.repeat(reps, 1)) / tolt; extra.append(torch.nan_to_num(torch.sign(dd) * torch.relu(dd.abs() - DEAD) * wcol, nan=10.0).to(r.dtype))
                if wide:                                                          # rim slope opened to f/2 (paraxial marginal heights)
                    with torch.no_grad(): oo = TP.optics(x, kind, cem, Sb.to(F64))
                    rim = (oo['curv'] * oo['Y']).abs() * Sb[:, 1:2].to(F64) / 2
                    rr = torch.relu(rim - 0.95 * RIM_WIDE) / 0.05; extra.append(torch.nan_to_num(rr, nan=10.0).to(r.dtype) * form_w)
                    fok = fok & (rim.max(1).values <= RIM_WIDE).to(fok.device)
            if push is None: return torch.cat([r] + extra, 1), acc, acc & fok
            if hold_q is not None: accp = accp & (_ratios(M, o, floor).min(1).values >= 0.98 * pm)          # keep pushing until the ratio target
            return torch.cat([rp] + extra, 1), acc, accp & fok
        C.resid2 = resid2
        push = dict(C.PUSH, mtf=1.0) if hold_q is not None else (dict(C.PUSH, mtf=push_mtf) if push_mtf else C.PUSH)
        try: X1, _ = C.polish(X, G, T, S, iters, C.FLOOR_STRICT, push=push, chunk=len(X))
        finally: C.resid2 = orig
        for j, (k, _, g) in enumerate(items):
            row = TK.to_tokens(X1[j:j + 1], np.asarray(g)[None], np.array([t]), N)[0]; out[k] = designs[k].copy(row)
    return out


def bar_ratios(d, bar=BAR, nray=1024):
    """Every MTF figure / its good floor under the bar as the level uses it (lj17: fast-wide eased floors, 0.9 field)."""
    L = d.lens(); M = models.get(L.N); M.set_bar(bar); C = models.criteria(L.N)
    with torch.no_grad(): o = M.evaluate(TG.T(np.asarray(L.X, float)[None], TG.DT), TG.T(np.asarray(L.G)[None], torch.long), np.array([int(L.T)]), TG.T(d.S[None], TG.DT), nray=nray)
    return _ratios(M, o, C.FLOOR_STRICT).numpy()[0]


def _sound_and_good(d, bar=BAR):
    """True if d passes the bar at the look or good level (1024 rays) and its thickness index (if the bar's model has one)
    is <= 0.60: a working, sound lens (every real fast wide that passes look) that the search must not break."""
    try:
        if check(d, bar=bar)['level'] not in ('good', 'look'): return False
        L = d.lens(); M = models.get(L.N); M.set_bar(bar)
        with torch.no_grad(): o = M.evaluate(TG.T(np.asarray(L.X, float)[None], TG.DT), TG.T(np.asarray(L.G)[None], torch.long), np.array([int(L.T)]), TG.T(d.S[None], TG.DT))
        return 'tix' not in o or float(o['tix'][0]) <= 0.60
    except Exception:
        return False


def _form_terms(o, Sb, tdl, bdl):
    """Per element from the traced clear apertures: thickness/diameter over 85% of its limit, |bending| over 85% of its
    limit (both as fractions of the limit, > 0 = over), edge deficit below max(1 mm, 0.025 D) in mm, and the real-element mask."""
    t_, h1, h2, c1, c2 = o['el_t'], o['el_h1'], o['el_h2'], o['el_c1'], o['el_c2']; real = t_ > 0; fmm = Sb[:, :1]
    td = t_ / (2 * torch.maximum(h1, h2)).clamp(min=1e-9); q = (c1 + c2) / torch.where((c1 - c2).abs() > 1e-9, c1 - c2, torch.ones_like(c1))
    R = torch.maximum(h1, h2); sg = lambda c, y: c * y * y / (1 + torch.sqrt((1 - (c * y) ** 2).clamp(min=1e-9)))
    edge = (t_ - sg(c1, torch.minimum(R, h1)) + sg(c2, torch.minimum(R, h2))) * fmm; floor_e = torch.clamp(EDGE_K * 2 * R * fmm, min=EDGE_MIN_MM)
    return td / tdl - 0.85, q.abs() / bdl - 0.85, floor_e - edge, real


def _ratios(M, o, floor):
    """MTF figure / its good floor for every checked figure (axis, 0.7, corner t/s; 0.9 field t/s under lj17), 0 if rays fail."""
    fm = M.mtf_floors(o, floor) if M.BAR.get('cells') else torch.as_tensor(floor, dtype=o['mtf'].dtype)[None].expand(o['mtf'].shape[0], 6)
    q = M.mtf_score(o) / fm
    if M.BAR.get('field9'): q = torch.cat([q, M.mtf9_score(o) / M.mtf9_floors(o, floor)], 1)
    return torch.where(o['rays_ok'][:, None], torch.nan_to_num(q, nan=0.0), torch.zeros_like(q))


def plain_polish(designs, iters=30, bar=BAR):
    """The package's polish as the jobs use it (no form terms), for comparison."""
    return sound_polish(designs, iters, bar, form_w=0.0, hold=False)


def check(d, bar=BAR, nray=1024):
    """lens.api.check under the bar (level, MTF headroom, every rule)."""
    from lens import api
    return api.check(d.lens(), nray=nray, bar=bar)


def field_mtf(d, freqs=(10, 20, 40), n=21, bar=BAR, nray=1024):
    """MTF vs image height (contrast on y, image height on x; tangential and sagittal; wide open), as the project's
    fieldmtf.py: the field is swept with the pupils interpolated from the lens's own 0.7-field and corner vignetting
    and the frequencies rescaled by tan(half field). Returns (image heights mm (n,), M (n, 2, len(freqs)))."""
    from lens import draw as DR
    L = d.lens(); M = models.get(L.N); M.set_bar(bar); X = np.asarray(L.X, float)[None]; G = np.asarray(L.G)[None]; T = np.array([int(L.T)]); S = d.S[None].copy()
    with torch.no_grad():
        o = M.evaluate(X, G, T, S, nray=256); pu = o['pupils'][0].cpu().numpy()
        ref = DR.mtf_curves(M, X, G, T, S, list(freqs), nray=nray)[0]
    qs = np.linspace(0, 1, n); pm = lambda q: np.interp(q, [0, 0.7, 1], [1, pu[0], pu[2]]); ps = lambda q: np.interp(q, [0, 0.7, 1], [1, pu[1], pu[3]])
    base = {k: v for k, v in M.BARS[bar].items() if k != 'ri'}; out = np.zeros((n, 2, len(freqs)))
    try:
        for k, q in enumerate(qs):
            if q == 0: out[k] = ref[0:2]; continue
            M.BARS['_fm'] = dict(base, pupil7=(pm(0.7 * q), ps(0.7 * q)), corner=(pm(q), ps(q))); M.set_bar('_fm')
            S2 = S.copy(); S2[0, 2] = S[0, 2] * q; sc = np.tan(np.deg2rad(S2[0, 2])) / np.tan(np.deg2rad(S[0, 2]))
            with torch.no_grad(): out[k] = DR.mtf_curves(M, X, G, T, S2, np.array(freqs) * sc, nray=nray)[0][4:6]
    finally:
        M.set_bar(bar); M.BARS.pop('_fm', None)
    return d.S[0] * np.tan(np.deg2rad(d.S[2] * qs)), out


# ---------------------------------------------------------------------------------------------------- search
@dataclass
class Result:
    design: Design
    moves: list
    score: float
    parts: dict
    report: dict = field(default_factory=dict)
    chance: float = None


def describe(d, tgt, ph=None, b=0, c0=None, weights=None, build=False):
    """Score parts of one design: aberration cost and per-group values (um), form numbers and cost, construction
    (build: precomputed construction() dict; False = compute it here)."""
    ph = ph or optics([d]); e = ph['e'][b]; ab, per = aberration_cost(e, tgt, weights); fm = form(d, ph, b); c = construction(d) if build is False else build
    return dict(aberr=float(ab[0]), aberr_groups={g: float(per[g][0]) for g in GROUPS}, values=group_values(e), e=e,
                form=fm, form_cost=form_cost(fm, d.S[1]), flags=sound_flags(fm, d.S[1]), build=c,
                build_cost=construction_cost(c, c0 or c) if c is not None else 50.0)


def change_cost(d0, d1):
    """How far a design moved: rms of the relative curvature change and of thickness / space changes (f units, / 0.02),
    plus 1 per element added or removed (rows of different lengths)."""
    a, b = d0.row, d1.row
    if len(a) != len(b): return 1.0 + abs(len(a) - len(b))
    dc = (b[:, [K['c_front'], K['c_back']]] - a[:, [K['c_front'], K['c_back']]]) / 2.0; dt = (b[:, [K['thick'], K['space']]] - a[:, [K['thick'], K['space']]]) / 0.02
    return float(np.sqrt(np.mean(dc ** 2) + np.mean(dt ** 2)))


def total(parts, tau, ch, wf=1.0, wb=0.5):
    """The search's score (lower is better): aberration distance + form + construction + change cost x (1 - tau)."""
    return parts['aberr'] + wf * parts['form_cost'] + wb * parts['build_cost'] + (1.0 - tau) * 2.0 * ch


def explore(start, tau=0.5, targets=None, weights=None, refiller=None, predictor_min=None, beam=4, depth=None, n_moves=40, n_pick=4,
            bar=BAR, seed=0, verbose=False):
    """The search without the ray-traced polish: proposes, refills and scores edits for 1 + round(2 tau) steps and
    returns (picked, start parts, targets): picked = [(score, Design, [Move], parts, chance)], the n_pick best distinct
    move sequences (at tau >= 0.5 the best sequence holding each kind of structure move comes first). Cheap: no MTF."""
    rng = np.random.default_rng(seed); tau = float(np.clip(tau, 0, 1)); refiller = refiller or PhysicsRefiller()
    depth = depth or 1 + int(round(2 * tau)); ph0 = optics([start]); e0 = ph0['e'][0]; tgt = targets_for(e0, targets)
    c0 = construction(start); p0 = describe(start, tgt, ph0, 0, c0, weights); s0 = total(p0, tau, 0.0)
    beam_set = [(s0, start, [], p0, None)]; seen = set(); pool = []
    log = print if verbose else (lambda *a, **k: None)
    log(f'start: score {s0:.3f} (aberr {p0["aberr"]:.3f}, form {p0["form_cost"]:.3f}, build {p0["build_cost"]:.3f}) flags {p0["flags"]}')
    for level in range(depth):
        cands = []
        for (sc, d, mv, pp, ch_) in beam_set:
            ph = optics([d]); moves = propose(d, ph, 0, tau, rng, n_moves, weights)
            for m in moves:
                m = copy.copy(m); row, m = apply(d, m)
                if row is None or not (models.N_MIN <= len(elements(row)) <= models.N_MAX): continue
                try: TK.structure(row)
                except ValueError: continue
                for r2, chance in refiller.refill(d, row, m.refill, tgt, seed=int(rng.integers(1 << 30)), weights=weights):
                    nd = normalize(r2)
                    if nd is None: continue
                    d2 = d.copy(nd); key = (len(nd), tuple(np.round(nd[:, [K['c_front'], K['c_back'], K['thick'], K['space'], K['glass']]].ravel(), 4)))
                    if key in seen: continue
                    seen.add(key); cands.append((d2, mv + [m], chance))
        if not cands: break
        phs = optics([c[0] for c in cands]); scored = []; builds = construction_many([c[0] for c in cands], bar)
        for b, (d2, mv, chance) in enumerate(cands):
            pp = describe(d2, tgt, phs, b, c0, weights, builds[b]); ch = change_cost(start, d2); s = total(pp, tau, ch)
            if np.isfinite(s): scored.append((s, d2, mv, pp, chance))
        scored.sort(key=lambda z: z[0]); pool += scored
        log(f'step {level + 1}: {len(cands)} candidates; best {scored[0][0]:.3f} ({scored[0][2][-1].text()})' if scored else f'step {level + 1}: none')
        if tau <= 0.05 or len(scored) <= beam: beam_set = scored[:beam]
        else:                                                         # sample the beam at temperature tau among the best 4 x beam
            top = scored[:4 * beam]; s = np.array([z[0] for z in top]); p = np.exp(-(s - s.min()) / max(0.25 * tau, 1e-3)); p /= p.sum()
            idx = rng.choice(len(top), beam, replace=False, p=p) if (p > 0).sum() >= beam else np.argsort(s)[:beam]
            beam_set = sorted([top[i] for i in idx], key=lambda z: z[0])
    pool.sort(key=lambda z: z[0]); picked = []; keys = set()
    ok = lambda z: predictor_min is None or z[4] is None or z[4] >= predictor_min
    def take(z):
        k = tuple(m.text() for m in z[2])
        if k in keys or not ok(z): return False
        keys.add(k); picked.append(z); return True
    if tau >= TAU_LEVEL[2]:                                           # structure options are always shown at tau >= 0.5: the best
        for kind in ('split', 'merge', 'remove', 'add'):              # sequence containing each kind of structure move (half the picks)
            if len(picked) >= max(n_pick // 2, 1): break
            for z in pool:
                if any(m.kind == kind for m in z[2]) and take(z): break
    n_best = n_pick - len(picked)
    for z in pool:                                                    # then the best overall
        if n_best <= 0: break
        if take(z): n_best -= 1
    return picked, (s0, p0, c0), tgt


def search(start, tau=0.5, targets=None, weights=None, refiller=None, predictor_min=None, beam=4, depth=None, n_moves=40, polish_top=4,
           polish='sound', push_mtf=1.8, form_w=4.0, polish_iters=80, bar=BAR, seed=0, verbose=False, field=True, form_hold='auto', polish_hold=True):
    """Edit search from `start` (Design). tau in [0, 1] is the freedom knob:
        tau 0      nudges and bending only, one step, greedy
        tau 0.25+  glass swaps, stop moves, cementing / uncementing
        tau 0.5+   structure: split, merge, remove, add elements; the refill reaches the neighbours; two steps
        tau 1      three steps, larger bends, sampling among the good candidates at temperature tau
    targets: per-group aberration targets (see targets_for); weights: per-group weights (default 6:5:4:3:2:1).
    refiller: PhysicsRefiller() (default, CPU) or NetworkRefiller(net.pt). predictor_min: with a refiller that returns a
    polish-head chance, candidates below it are dropped before the polish (learned filter last).
    polish: 'sound' (ray-traced LM with form barriers and the third-order targets held), 'plain' (the jobs' polish) or
    None. push_mtf: the sound polish keeps raising MTF until every figure is push_mtf x its floor (1.8: as high as it
    goes in 30 iterations; the jobs use 1.15).
    Returns [Result], best first. Each report has the bar check, image quality (mtf_mean and its change against the
    start), form, build and per-group aberration changes. Two rows are references: the start as given (last,
    report['is_start']) and the start polished the same way with no edit (report['is_reference']): an edit is only
    worth it if it beats the reference.
    form_hold: 'auto' (default) = safe mode when the start already passes the bar at the look or good level with an
    overall thickness index <= 0.60 (a sound, working lens such as a real design): each element's form is held at the
    start's own value instead of forced under 85% of the real-lens 95th percentile, every MTF figure is held at the
    start's (no trading the corner for the centre), air gaps and back focus are held. Otherwise (bank repair) the
    barriers force the form. True / False force either. On real fast wides at tau 0.1 safe mode turned Konica 35/2
    and Nikkor 28/2 from look into good (bar headroom 1.19 -> 1.71, 0.82 -> 1.37) where bank repair made them worse
    or invalid (Canon 35/2)."""
    if form_hold == 'auto': form_hold = _sound_and_good(start, bar)
    hq = bar_ratios(start, bar) if form_hold else None                # safe mode: no figure below the start's
    if verbose: print('form hold', form_hold)
    picked, (s0, p0, c0), tgt = explore(start, tau, targets, weights, refiller, predictor_min, beam, depth, n_moves, polish_top, bar, seed, verbose)
    tau = float(np.clip(tau, 0, 1))
    designs = [start] + [z[1] for z in picked]                       # the start is polished the same way: the reference
    if polish == 'sound': pol = [start] + sound_polish(designs, iters=polish_iters, bar=bar, targets=[tgt] * len(designs), weights=weights, push_mtf=push_mtf, form_w=form_w, form_hold=bool(form_hold), hold_q=hq, hold=polish_hold)
    elif polish == 'plain': pol = [start] + plain_polish(designs, iters=polish_iters, bar=bar)
    else: pol = [start] + designs
    picked = [(s0, start, [], p0, None)] + picked
    results = []
    for j, d in enumerate(pol):
        mv = [] if j <= 1 else picked[j - 1][2]; ph = optics([d]); pp = describe(d, tgt, ph, 0, c0, weights); ch = change_cost(start, d)
        chk = check(d, bar=bar); mq = float(np.mean([c['value'] for c in chk['checks'][:6]]))
        if j == 0: mq0 = mq
        rep = dict(level=chk['level'], headroom=chk['mtf_headroom'], mtf_mean=mq, mtf_mean_change=mq / max(mq0, 1e-9) - 1, failed=[f['rule'] for f in chk['failed_rules']],
                                         moves=[m.text() for m in mv], values=pp['values'], delta={g: pp['values'][g] - p0['values'][g] for g in GROUPS},
                                         form={k: pp['form'][k] for k in ('td', 'bend', 'phisum', 'rim', 'edge_short_mm')}, flags=pp['flags'],
                                         build={k: pp['build'][k] for k in ('mass_g', 'mass_resid', 'cost', 'length_mm', 'edge_short_mm', 'diam_mm')} if pp['build'] else None,
                                         N=d.N, layout=d.layout(), pre_polish_score=None if j == 0 else picked[j - 1][0])
        rq = bar_ratios(d, bar) if chk['level'] != 'invalid' else None
        rep['bar_headroom'] = None if rq is None else float(rq.min())     # under the bar's own (eased) floors, 0.9 field incl.
        if rq is not None and hq is not None: rep['worst_figure_change'] = float((rq / np.maximum(hq, 1e-9)).min() - 1)
        dq = mq / max(mq0, 1e-9) - 1; rep['score'] = total(pp, tau, ch) + 10.0 * max(-dq, 0.0) - 3.0 * max(dq, 0.0)   # image quality kept or gained
        if rep.get('worst_figure_change') is not None: rep['score'] += 10.0 * max(-rep['worst_figure_change'] - 0.02, 0.0)   # safe mode: no figure traded away
        if pp['build'] and c0: rep['score'] += 3.0 * max(math.log(max(pp['build']['mass_g'], 1e-6) / max(c0['mass_g'], 1e-6)), 0.0)   # glass added (wides grew 2x)
        if field:
            hh, MM = field_mtf(d, bar=bar); rep['field_mtf'] = [hh.tolist(), MM.tolist()]
            rep['min20'] = float(MM[:, :, 1].min())                 # lowest 20 lp/mm contrast anywhere in the field (t or s)
            if j == 0: m20 = rep['min20']
            rep['score'] += 10.0 * max(min(m20, 0.15) - rep['min20'], 0.0)   # no new hidden dips between the bar's fields
        results.append(Result(d, mv, rep['score'], pp, rep, None if j == 0 else picked[j - 1][4]))
    rank = {'good': 3, 'look': 2, 'valid': 1, 'invalid': 0}
    start_res = results[0]; start_res.report['is_start'] = True
    if polish: results[1].report['is_reference'] = True; results[1].report['moves'] = [f'no edit, {polish} polish only (reference)']
    rest = sorted(results[1:], key=lambda r: (-rank[r.report['level']], len(r.report['flags']), r.score))
    return rest + [start_res]


def propose_prescriptions(prescription, tau, n=4, seed=0, refiller=None, fast=True, **kw):
    """For the lens design GUI (gui/model_plugin.propose): [(label, prescription dict)] of the n best edits of a
    prescription at freedom tau, refilled and scored but not polished (the GUI polishes and ranks them itself).
    fast: beam 2, 24 moves per step, 4 refill iterations (about 3-4x quicker than the defaults)."""
    d = Design.from_prescription(prescription)
    if fast:
        kw = dict(dict(beam=2, n_moves=24), **kw); refiller = refiller or PhysicsRefiller(iters=4)
    picked, _, _ = explore(d, tau=tau, n_pick=n, seed=seed, refiller=refiller, **kw)
    out = []
    for sc, d2, mv, pp, ch in picked:
        p = d2.prescription(); p['name'] = ' -> '.join(m.text() for m in mv); out.append((p['name'] + (f' (score {sc:.2f})'), p))
    return out
