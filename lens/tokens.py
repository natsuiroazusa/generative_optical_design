"""Lenses as token sequences: the representation for a generator that is not tied to one element count.

A lens is read front to back as a row of tokens, one per element plus one for the aperture stop. Every token has the
same fields (TOKEN_FIELDS); for the stop the glass and curvature fields are zero:

  kind        1 = glass element, 2 = stop (0 = padding, used only when rows of different length are batched)
  c_front     front curvature (model units, ~ 1/f)        c_back   back curvature
  thick       centre thickness                            space    distance to the next token (air gap, or 0 when
                                                                   cemented to it, or 0 after the last token: the back
                                                                   focus is solved, not chosen)
  cem         1 if cemented to the next element           nd, vd   glass index and Abbe number
  glass       catalogue index of the glass (exact; nd, vd, dpgf are what a generator sees)
  dpgf        the glass's partial-dispersion departure dPgF (lookjob11: tells anomalous glasses from normal ones)

to_tokens(X, G, T, N) converts designs of the free N-element model (lens.models.get(N)) to an array (B, N + 1, F);
from_tokens(tok) converts back, grouping by element count, and returns {N: (X, G, T, index)}. The round trip is exact
after the model's canon() (tests/test_tokens.py). split(tok, e) is the first structure move: element e becomes two
thinner elements of the same glass and half the power each, with a small air gap between them."""
import numpy as np
from lens import glass as TG, models

TOKEN_FIELDS = ('kind', 'c_front', 'c_back', 'thick', 'space', 'cem', 'nd', 'vd', 'glass', 'dpgf')
# Round B: four more fields for even aspheres, A4 and A6 of the front and of the back surface, in the same units as the
# curvatures (X units; 0 = spherical). A cemented joint's asphere is on the back of the element in front (a4b, a6b);
# the next element's a4f / a6f are 0. Rows without them (10 fields) are spherical; widen() pads them.
ASPH_FIELDS = ('a4f', 'a6f', 'a4b', 'a6b')
TOKEN_FIELDS14 = TOKEN_FIELDS + ASPH_FIELDS
K = {f: i for i, f in enumerate(TOKEN_FIELDS14)}; NF = len(TOKEN_FIELDS); NF14 = len(TOKEN_FIELDS14)
PAD, ELEM, STOP = 0, 1, 2


def widen(tok):
    """Token rows with the four asphere fields (zeros appended to 10-field rows)."""
    tok = np.asarray(tok)
    if tok.shape[-1] >= NF14: return tok
    return np.concatenate([tok, np.zeros(tok.shape[:-1] + (NF14 - tok.shape[-1],), tok.dtype)], -1)


def to_tokens(X, G, T, N, A=None):
    """(B, N + 1, NF) token rows for designs of the free N-element model; with A (B, 2N, 2) aspheres (model.layout_asph's
    layout), (B, N + 1, NF14) rows that carry them."""
    M = models.get(N); X = M.canon(np.asarray(X, float), np.asarray(T)); G = np.asarray(G, int); T = np.asarray(T, int)
    B = len(T); out = np.zeros((B, N + 1, NF if A is None else NF14))
    if A is not None: A = np.asarray(A, float)
    for t in np.unique(T):
        i = np.flatnonzero(T == t); cem, p = M.TOPOS[t]; r = 0; x = X[i]
        if p == 0:
            out[i, r, K['kind']] = STOP; out[i, r, K['space']] = x[:, M.SB]; r += 1
        for e in range(N):
            o = out[i, r]; o[:, K['kind']] = ELEM
            o[:, K['c_front']], o[:, K['c_back']], o[:, K['thick']] = x[:, 2 * e], x[:, 2 * e + 1], x[:, M.TH0 + e]
            o[:, K['nd']], o[:, K['vd']], o[:, K['glass']] = TG.NDVD[G[i, e], 0], TG.NDVD[G[i, e], 1], G[i, e]; o[:, K['dpgf']] = TG.DPGF[G[i, e]]
            if A is not None:
                o[:, K['a4f']], o[:, K['a6f']] = A[i, 2 * e, 0], A[i, 2 * e, 1]; o[:, K['a4b']], o[:, K['a6b']] = A[i, 2 * e + 1, 0], A[i, 2 * e + 1, 1]
                if e > 0 and cem[e - 1]: o[:, K['a4f']] = o[:, K['a6f']] = 0.0          # a cemented joint lives on the back of the element in front
            if e < N - 1:
                if cem[e]: o[:, K['cem']] = 1
                elif p == e + 1: o[:, K['space']] = x[:, M.SA]
                else: o[:, K['space']] = x[:, M.GAP0 + e]
            elif p == N: o[:, K['space']] = x[:, M.SA]
            out[i, r] = o; r += 1
            if e < N - 1 and not cem[e] and p == e + 1:
                out[i, r, K['kind']] = STOP; out[i, r, K['space']] = x[:, M.SB]; r += 1
        if p == N:
            out[i, r, K['kind']] = STOP; r += 1
        assert r == N + 1
    return out


def structure(tok):
    """(N, cem tuple, stop position p) of one token row (padding ignored)."""
    kinds = tok[:, K['kind']].astype(int); kinds = kinds[kinds != PAD]
    el = np.flatnonzero(kinds == ELEM); st = np.flatnonzero(kinds == STOP)
    if len(st) != 1: raise ValueError(f'a lens needs exactly one stop token, found {len(st)}')
    N = len(el); p = int((el < st[0]).sum())
    cem = tuple(int(tok[el[e], K['cem']] > 0.5) for e in range(N - 1))
    if 1 <= p <= N - 1 and cem[p - 1]: raise ValueError('stop between cemented elements')
    return N, cem, p


def from_tokens(tok, asph=False):
    """{N: (X, G, T, index into tok)} for a batch of token rows (B, L, NF), rows of any element count. asph=True:
    {N: (X, G, T, index, A)} with A (B, 2N, 2) from the asphere fields (zeros for 10-field rows)."""
    tok = np.asarray(tok, float); groups = {}; has_a = tok.shape[-1] >= NF14
    for b in range(len(tok)):
        N, cem, p = structure(tok[b]); groups.setdefault(N, []).append((b, cem, p))
    out = {}
    for N, rows in groups.items():
        M = models.get(N); B = len(rows); X = np.zeros((B, M.NV)); G = np.zeros((B, N), int); T = np.zeros(B, int); A = np.zeros((B, 2 * N, 2))
        for j, (b, cem, p) in enumerate(rows):
            r = tok[b][tok[b][:, K['kind']] != PAD]; el = r[r[:, K['kind']] == ELEM]; st = r[r[:, K['kind']] == STOP][0]
            T[j] = M.TOPO_ID[(cem, p)]
            for e in range(N):
                X[j, 2 * e], X[j, 2 * e + 1], X[j, M.TH0 + e] = el[e, K['c_front']], el[e, K['c_back']], el[e, K['thick']]
                G[j, e] = int(round(el[e, K['glass']])) if el[e, K['glass']] >= 0 else -1
                if e < N - 1 and not cem[e] and p != e + 1: X[j, M.GAP0 + e] = el[e, K['space']]
                if has_a:
                    A[j, 2 * e] = el[e, [K['a4f'], K['a6f']]] if (e == 0 or not cem[e - 1]) else 0.0
                    A[j, 2 * e + 1] = el[e, [K['a4b'], K['a6b']]]
            if 1 <= p <= N: X[j, M.SA] = el[p - 1, K['space']]
            if p <= N - 1: X[j, M.SB] = st[K['space']]
        bad = G < 0
        if bad.any():                                                   # generated rows: glass from (nd, vd, dpgf)
            v = np.stack([tok[b][tok[b][:, K['kind']] == ELEM][:, [K['nd'], K['vd'], K['dpgf']]] for b, _, _ in rows])
            G[bad] = TG.snap_glass3(v[bad])
        out[N] = (M.canon(X, T), G, T, np.array([b for b, _, _ in rows])) + ((A,) if asph else ())
    return out


def pad(rows, L=None):
    """Stack token rows of different lengths into (B, L, NF) with PAD rows at the end, and the (B, L) mask of real tokens."""
    L = L or max(len(r) for r in rows); out = np.zeros((len(rows), L, max(np.shape(r)[-1] for r in rows)))
    for b, r in enumerate(rows): out[b, :len(r)] = r
    return out, out[..., K['kind']] != PAD


def split(tok, e, gap=0.003, thick_frac=0.6):
    """Element e (0-based among the elements) of one token row -> two elements of the same glass. The outer curvatures
    stay; the new inner surfaces share the mean curvature (c1 + c2) / 2, so each half has half the thin-lens power. Each
    half gets thick_frac of the thickness; they are separated by `gap` of air. The second half keeps the original's
    spacing and cement flag to whatever follows. Returns a row one token longer."""
    r = np.asarray(tok, float); r = r[r[:, K['kind']] != PAD]; el = np.flatnonzero(r[:, K['kind']] == ELEM); i = el[e]
    a, b = r[i].copy(), r[i].copy(); cm = 0.5 * (r[i, K['c_front']] + r[i, K['c_back']])
    a[K['c_back']] = cm; a[K['thick']] = r[i, K['thick']] * thick_frac; a[K['space']] = gap; a[K['cem']] = 0
    b[K['c_front']] = cm; b[K['thick']] = r[i, K['thick']] * thick_frac
    if r.shape[1] >= NF14: a[[K['a4b'], K['a6b']]] = 0.0; b[[K['a4f'], K['a6f']]] = 0.0   # the new inner surfaces are spherical
    return np.concatenate([r[:i], a[None], b[None], r[i + 1:]], 0)


def _row(tok):
    r = np.asarray(tok, float); return r[r[:, K['kind']] != PAD].copy()


def _elements(r): return np.flatnonzero(r[:, K['kind']] == ELEM)


def remove(tok, e):
    """Drop element e. The space it took (its thickness and the space after it) is added to the space before it; if it was
    cemented to a neighbour, that joint opens. Returns a row one token shorter (None if fewer than 3 elements would remain)."""
    r = _row(tok); el = _elements(r)
    if len(el) <= 3: return None
    i = el[e]; gone = r[i, K['thick']] + r[i, K['space']]
    if i > 0:
        r[i - 1, K['space']] = (r[i - 1, K['space']] if r[i - 1, K['cem']] < 0.5 else 0.0) + gone; r[i - 1, K['cem']] = 0
    return np.delete(r, i, 0)


def add(tok, pos, glass, power=0.2, thick=0.03, gap=0.003):
    """Insert a weak biconvex (power > 0) or biconcave (power < 0) element of catalogue glass `glass` as token number
    pos (0 = in front). It takes `gap` of air before the next token from the space it is put in."""
    r = _row(tok); nd, vd = TG.NDVD[glass]; c = power / (2 * (nd - 1))
    new = np.zeros(r.shape[1]); new[K['kind']] = ELEM; new[K['c_front']], new[K['c_back']], new[K['thick']] = c, -c, thick
    new[K['nd']], new[K['vd']], new[K['glass']] = nd, vd, glass; new[K['dpgf']] = TG.DPGF[glass]; new[K['space']] = gap
    if pos > 0:
        if r[pos - 1, K['cem']] > 0.5: return None                     # no room inside a cemented joint
        new[K['space']] = max(r[pos - 1, K['space']] - thick - gap, gap); r[pos - 1, K['space']] = gap
    return np.concatenate([r[:pos], new[None], r[pos:]], 0)


def cement(tok, e):
    """Cement element e to element e + 1 (both glass, nothing between them): the joint takes the mean of the two facing
    curvatures. None if they are already cemented or the stop sits between them."""
    r = _row(tok); el = _elements(r)
    if e + 1 >= len(el) or el[e + 1] != el[e] + 1 or r[el[e], K['cem']] > 0.5: return None
    i, j = el[e], el[e + 1]; cm = 0.5 * (r[i, K['c_back']] + r[j, K['c_front']])
    r[i, K['c_back']] = r[j, K['c_front']] = cm; r[i, K['cem']] = 1; r[i, K['space']] = 0
    if r.shape[1] >= NF14:                                                # one asphere on the joint (the mean), on the back of i
        for a, b in (('a4b', 'a4f'), ('a6b', 'a6f')): r[i, K[a]] = 0.5 * (r[i, K[a]] + r[j, K[b]]); r[j, K[b]] = 0.0
    return r


def uncement(tok, e, gap=0.003):
    """Open the cemented joint after element e with a small air gap (both surfaces keep the joint's curvature)."""
    r = _row(tok); el = _elements(r); i = el[e]
    if r[i, K['cem']] < 0.5: return None
    r[i, K['cem']] = 0; r[i, K['space']] = gap
    if r.shape[1] >= NF14: r[el[e + 1], K['a4f']], r[el[e + 1], K['a6f']] = r[i, K['a4b']], r[i, K['a6b']]
    return r
