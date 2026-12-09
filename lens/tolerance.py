"""Tolerance sensitivity by Monte Carlo, for designs of the free model of any element count.

Each trial perturbs every used surface curvature (relative error uniform in +-rel_curv, i.e. the radius tolerance),
every centre thickness and every air space (uniform +-thick_mm / +-air_mm, in millimetres at the design's focal
length), then re-checks the design with the same 1,024-ray criteria as everywhere else. The back focus is re-solved and
the MTF is taken at best focus, so focus is the one compensator (as when a lens is shimmed in assembly); the small
focal-length change is absorbed by scaling. Defaults are ordinary shop tolerances.

Not covered yet: tilts and decentring (they break rotational symmetry, so they need a general 3D tracer), glass index
and dispersion errors (they need a per-design glass hook in the model), and surface irregularity.

trials(N, X, G, T, S, k) -> dict per design: as_built_yield (share of trials still good), headroom of the nominal design
and the median and 10th percentile over the trials."""
import numpy as np, torch
from lens import glass as TG, models, generator as G9

DEFAULT = dict(rel_curv=0.002, thick_mm=0.03, air_mm=0.03)


def headroom(N, X, G, T, S):
    """Good (lj10 bar as set) and MTF headroom (min over the six MTF figures of figure / strict floor), 1,024 rays."""
    M, C = models.get(N), models.criteria(N); g, _ = C.verify(X, G, T, S)
    o = M.evaluate(X, G, T, S, nray=1024); h = (G9._np(M.mtf_score(o)) / G9._np(C.FLOOR_STRICT)[None]).min(1)
    return np.asarray(g, bool), np.where(G9._np(o['rays_ok']).astype(bool), h, 0.0)


def perturb(N, X, G, T, S, rng, tol=DEFAULT):
    """One random perturbation of each design (numpy in, numpy out)."""
    M = models.get(N); X = np.asarray(X, float).copy(); T = np.asarray(T); S = np.asarray(S, float)
    f0 = np.zeros(len(T))
    for t in np.unique(T):
        i = np.flatnonzero(T == t); f0[i] = G9._np(M.build(TG.T(X[i], torch.float64), TG.T(np.asarray(G)[i], torch.long), int(t))[4])
    mm = (f0 / S[:, 0])[:, None]                                         # model units per millimetre
    used = M.USED[T]; cv = np.arange(M.NV) < M.CV; th = (np.arange(M.NV) >= M.TH0) & (np.arange(M.NV) < M.GAP0)
    air = np.arange(M.NV) >= M.GAP0
    X = np.where(used & cv, X * (1 + rng.uniform(-tol['rel_curv'], tol['rel_curv'], X.shape)), X)
    X = np.where(used & th, X + rng.uniform(-tol['thick_mm'], tol['thick_mm'], X.shape) * mm, X)
    X = np.where(used & air, X + rng.uniform(-tol['air_mm'], tol['air_mm'], X.shape) * mm, X)   # no clamp: some stop distances are legitimately negative
    return M.canon(X, T)


def trials(N, X, G, T, S, k=20, tol=DEFAULT, seed=0):
    X, G, T, S = np.asarray(X, float), np.asarray(G, int), np.asarray(T, int), np.asarray(S, float)
    rng = np.random.default_rng(seed); B = len(T)
    g0, h0 = headroom(N, X, G, T, S)
    Xs = np.concatenate([perturb(N, X, G, T, S, rng, tol) for _ in range(k)])
    g, h = headroom(N, Xs, np.tile(G, (k, 1)), np.tile(T, k), np.tile(S, (k, 1)))
    g, h = g.reshape(k, B), h.reshape(k, B)
    return dict(nominal_good=g0, nominal_headroom=h0, as_built_yield=g.mean(0),
                headroom_median=np.median(h, 0), headroom_p10=np.percentile(h, 10, 0))
