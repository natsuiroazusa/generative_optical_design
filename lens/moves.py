"""lookjob10 explicit starts, built on the CPU by the loop controller from designs already confirmed good:
  migrate      lookjob9's confirmed designs, cut glasses replaced by the nearest allowed glass (round 0)
  cont_*       continuation: the same design asked for a harder neighbouring spec (one f-number faster, one focal length
               wider, one back-focus group longer); hard target cells are favoured
  stop         the aperture stop moved to every other air gap (same elements and glasses)
  glass        one element's glass replaced by a cheaper allowed neighbour in (nd, vd)
Each returns dict(X0, G, T, S, src, pair, ref) rows; the workers polish and confirm them like any other start. `ref` is the
parent's MTF headroom. Source codes: SRC."""
import numpy as np
from lens import glass as TG, model as F, specs as PL, generator as G9
SRC = {0: 'raw', 1: 'ranked', 3: 'migrated', 4: 'faster', 5: 'wider', 6: 'longer-bf', 7: 'stop', 8: 'glass'}
PR = TG.PRICE.cpu().numpy(); _ND = (TG.NDVD - [1.65, 45.0]) / [0.05, 8.0]
def _nearest_allowed():
    out = np.arange(TG.NG)
    for g in np.flatnonzero(TG.CUT):
        d = ((_ND - _ND[g]) ** 2).sum(1); d[TG.CUT] = np.inf; out[g] = int(np.argmin(d))
    return out
NEAR = _nearest_allowed()
def _cheaper(k=3):
    out = []
    for g in range(TG.NG):
        ch = np.flatnonzero((PR < PR[g] - 1e-9) & ~TG.CUT); d = ((_ND[ch] - _ND[g]) ** 2).sum(1); out.append(ch[np.argsort(d)[:k]])
    return out
CHEAPER = _cheaper()
def grid_spec(S):
    """Spec rows snapped to the plan's grid (exact f-numbers and back-focus bounds) and their cell index (-1 = off the grid, row kept as is)."""
    S = np.asarray(S, float).copy(); c = G9.cell_id(S); ok = c >= 0
    if ok.any():
        cells = np.array(PL.CELLS, float)[c[ok]]; S[ok] = PL.spec5(cells[:, 0], cells[:, 1], cells[:, 2].astype(int))
    return S, c
def _rows(X, G, T, S, src, ref):
    S, c = grid_spec(S); T = np.asarray(T).astype(int)
    return dict(X0=np.asarray(X, float), G=np.asarray(G).astype(int), T=T, S=S, src=np.full(len(T), src) if np.isscalar(src) else np.asarray(src),
                pair=np.where(c >= 0, c * F.NT + T, -1), ref=np.asarray(ref, float))
def cat(parts):
    parts = [p for p in parts if p is not None and len(p['T'])]
    if not parts: return dict(X0=np.zeros((0, F.NV)), G=np.zeros((0, F.N), int), T=np.zeros(0, int), S=np.zeros((0, 5)), src=np.zeros(0, int), pair=np.zeros(0, int), ref=np.zeros(0))
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
def migrate(X, G, T, S, headroom):
    return _rows(X, NEAR[np.asarray(G).astype(int)], T, S, 3, headroom)
def cont(X, G, T, S, headroom, mult, n, rng):
    """Up to n children at neighbouring harder cells, drawn with probability proportional to (target cell multiplier)^2."""
    S, c = grid_spec(S); ok = c >= 0; nF, nN = len(PL.FMM), len(PL.FNO)
    fi = c // (nN * PL.NGRP); ni = (c // PL.NGRP) % nN; gi = c % PL.NGRP; cand = []
    for src, m, f2, n2, g2 in ((4, ok & (ni > 0), fi, ni - 1, gi), (5, ok & (fi > 0), fi - 1, ni, gi), (6, ok & (gi < PL.NGRP - 1), fi, ni, gi + 1)):
        j = np.flatnonzero(m); cand.append((np.full(len(j), src), j, ((f2 * nN + n2) * PL.NGRP + g2)[j]))
    src = np.concatenate([x[0] for x in cand]); j = np.concatenate([x[1] for x in cand]); tc = np.concatenate([x[2] for x in cand])
    if not len(j): return None
    p = np.asarray(mult, float)[tc] ** 2; k = rng.choice(len(j), min(n, len(j)), replace=False, p=p / p.sum()); src, j, tc = src[k], j[k], tc[k]
    cells = np.array(PL.CELLS, float)[tc]; S2 = PL.spec5(cells[:, 0], cells[:, 1], cells[:, 2].astype(int))
    return _rows(np.asarray(X, float)[j], np.asarray(G)[j], np.asarray(T)[j], S2, src, np.asarray(headroom, float)[j])
def stop(X, G, T, S, headroom, small=0.01):
    """Every other legal stop position of each design (the old stop gap is closed, the new one split in half)."""
    X = np.asarray(X, float); G = np.asarray(G); T = np.asarray(T).astype(int); S = np.asarray(S, float); hr = np.asarray(headroom, float); out = []
    for t in np.unique(T):
        m = np.flatnonzero(T == t); cem, p = F.TOPOS[t]
        for q in range(F.N + 1):
            if q == p or (1 <= q <= F.N - 1 and cem[q - 1]): continue
            t2 = F.TOPO_ID[(cem, q)]; Xc = X[m].copy(); gap = Xc[:, F.SA] + Xc[:, F.SB]
            if 1 <= p <= F.N - 1: Xc[:, F.GAP0 + p - 1] = gap
            Xc[:, F.SA] = 0.0; Xc[:, F.SB] = 0.0
            if q == 0: Xc[:, F.SB] = small
            elif q == F.N: Xc[:, F.SA] = small
            else:
                g = np.maximum(Xc[:, F.GAP0 + q - 1], 2 * small); Xc[:, F.SA] = g / 2; Xc[:, F.SB] = g / 2; Xc[:, F.GAP0 + q - 1] = 0.0
            out.append(_rows(F.canon(Xc, np.full(len(m), t2)), G[m], np.full(len(m), t2), S[m], 7, hr[m]))
    return cat(out) if out else None
def glass(X, G, T, S, headroom, rng):
    """One child per element that has a cheaper allowed neighbour: that element's glass replaced by one of its 3 nearest cheaper ones."""
    X = np.asarray(X, float); G = np.asarray(G).astype(int); n = len(G); out = []
    for e in range(F.N):
        g2 = np.array([rng.choice(CHEAPER[g]) if len(CHEAPER[g]) else -1 for g in G[:, e]]) if n else np.zeros(0, int); m = np.flatnonzero(g2 >= 0)
        if not len(m): continue
        Gc = G[m].copy(); Gc[:, e] = g2[m]; out.append(_rows(X[m], Gc, np.asarray(T)[m], np.asarray(S, float)[m], 8, np.asarray(headroom, float)[m]))
    return cat(out) if out else None
