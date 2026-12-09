"""Refine single designs under the lookjob10 bar (calibrated criteria + element rules + cut glass catalogue):
  swap_cut     replace cut-category glasses by the nearest allowed glass in (nd, vd)
  move_stop    put the aperture stop into another air gap (same elements; the gap is split around the stop)
  escalate     polish with rising targets (MTF floors x1.15 -> x2.0, colour and distortion limits x0.85 -> x0.45), keeping the
               best design that still passes the real criteria with 1024 rays at each step
  glass_search per element, try the k nearest allowed glasses (any price), polish, keep the best passing variant
Quality = MTF headroom (worst weighted-MTF point over its floor); colour and distortion are reported alongside.
Usage: import refine10 as RF (after setting TESSAR_DEVICE)."""
import numpy as np, torch
from lens import glass as TG, model as F, criteria as C
F.set_bar('lj10')
NDV = (TG.NDVD - [1.65, 45.0]) / [0.15, 20.0]
LEVELS = [(1.15, 0.85), (1.3, 0.75), (1.45, 0.65), (1.6, 0.55), (1.8, 0.5), (2.0, 0.45)]

def nearest_allowed(g, k=1, exclude_self=True):
    d = ((NDV - NDV[g]) ** 2).sum(1); d[TG.CUT] = np.inf
    if exclude_self: d[g] = np.inf
    return np.argsort(d)[:k]

def swap_cut(G):
    G = np.array(G, int).copy()
    for e, g in enumerate(G):
        if TG.CUT[g]: G[e] = nearest_allowed(g, 1)[0]
    return G

def move_stop(X, t_from, t_to, split=0.5, small=0.01):
    """Same elements and glasses, stop moved from layout t_from to t_to (cemented joints must match)."""
    cf, pf = F.TOPOS[t_from]; ct, pt = F.TOPOS[t_to]; assert cf == ct, 'only the stop may move'
    X = np.array(X, float).copy(); sa, sb = X[F.SA], X[F.SB]
    if 1 <= pf <= F.N - 1: X[F.GAP0 + pf - 1] = sa + sb                       # close the old stop gap
    X[F.SA] = X[F.SB] = 0.0
    if pt == 0: X[F.SB] = small
    elif pt == F.N: X[F.SA] = small
    else:
        g = max(X[F.GAP0 + pt - 1], 2 * small); X[F.SA], X[F.SB] = split * g, (1 - split) * g; X[F.GAP0 + pt - 1] = 0.0
    return F.canon(X[None], np.array([t_to]))[0]

def measure(X, G, T, S):
    """1024-ray check under the current bar: (passes, headroom, lateral colour max um, |distortion| %, mean glass price)."""
    X, G, T, S = np.atleast_2d(X), np.atleast_2d(G), np.atleast_1d(T), np.atleast_2d(S)
    o = F.evaluate(X, G, T, S, nray=1024); _, acc = C._parts(o, C.FLOOR_STRICT, None, None, None)
    hr = (F.mtf_score(o) / C.FLOOR_STRICT).min(1).values.numpy()
    return dict(ok=acc.numpy(), headroom=hr, lat=o['lat_colour_um'].max(1).values.numpy(), dist=100 * np.abs(o['desc'][:, 5].numpy()),
                price=TG.PRICE.numpy()[np.asarray(G, int)].mean(1), valid=o['valid'].numpy())

def _polish(X, G, T, S, level, iters, chunk=None):
    m, c = level; return C.polish(X, G, T, S, iters, C.FLOOR_STRICT, chunk=chunk, push=dict(mtf=m, col=c, dist=c))[0]

def escalate(X, G, T, S, iters=60, levels=LEVELS, log=print):
    """One design at a time; returns (best X, its measure, the level reached)."""
    X = np.array(X, float); best, bm, bl = None, None, None; cur = X[None]
    G1, T1, S1 = np.atleast_2d(G), np.atleast_1d(T), np.atleast_2d(S)
    for lv in levels:
        cur = _polish(cur, G1, T1, S1, lv, iters); m = measure(cur, G1, T1, S1)
        log(f'    level MTF x{lv[0]:.2f} colour/dist x{lv[1]:.2f}: passes {bool(m["ok"][0])}, headroom {m["headroom"][0]:.3f}, lateral {m["lat"][0]:.1f} um, distortion {m["dist"][0]:.2f}%')
        if m['ok'][0] and (bm is None or m['headroom'][0] > bm['headroom'][0]): best, bm, bl = cur[0].copy(), m, lv
    return best, bm, bl

def glass_search(X, G, T, S, level, k=5, iters=40, rounds=2, log=print):
    """Coordinate search over glasses (allowed ones, any price) at a fixed target level; keeps the best passing variant."""
    X, G = np.array(X, float), np.array(G, int); cur = measure(X, G, T, S)
    for r in range(rounds):
        cand = [(e, g) for e in range(F.N) for g in nearest_allowed(G[e], k)]
        Gv = np.repeat(G[None], len(cand), 0)
        for i, (e, g) in enumerate(cand): Gv[i, e] = g
        Xv = _polish(np.repeat(X[None], len(cand), 0), Gv, np.full(len(cand), T), np.repeat(np.atleast_2d(S), len(cand), 0), level, iters)
        m = measure(Xv, Gv, np.full(len(cand), T), np.repeat(np.atleast_2d(S), len(cand), 0))
        score = np.where(m['ok'], m['headroom'], -1); j = int(np.argmax(score))
        if score[j] <= cur['headroom'][0] + 1e-3: log(f'    glass round {r}: no better glass ({len(cand)} tried)'); break
        e, g = cand[j]; log(f'    glass round {r}: element {e + 1} {TG.CAT[G[e]]["name"]} -> {TG.CAT[g]["name"]}, headroom {cur["headroom"][0]:.3f} -> {score[j]:.3f}')
        X, G = Xv[j], Gv[j]; cur = {k_: v[j:j + 1] for k_, v in m.items()}
    return X, G, cur

# The author's verdicts on lookjob9 lenses (results/lookjob9_representative.npz 'rep-*', lookjob9_f18.npz 'f18-*'): a test set for
# every change of the criteria. True = sound. The lj10 element rules reproduce all 18.
VERDICTS = {'rep-a': False, 'rep-b': True, 'rep-c': False, 'rep-d': True, 'rep-e': True, 'rep-f': False, 'rep-g': False, 'rep-h': True, 'rep-i': True,
            'f18-a': True, 'f18-b': False, 'f18-c': False, 'f18-d': False, 'f18-e': False, 'f18-f': False, 'f18-g': True, 'f18-h': True, 'f18-i': False}
