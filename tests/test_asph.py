"""Round B even aspheres: the tracer against an independent root finder, spherical lenses unchanged, the asphere token
fields, the asphere rules and the polish with asphere variables."""
import numpy as np, torch, pytest
from lens import rt, tokens as TK, models, glass as TG, DATA
import os


def _lens():
    c = np.array([0.6, 0.1, -0.5, 0.3, -0.2, -0.4]); d = np.array([0.08, 0.05, 0.03, 0.1, 0.06, 0.7])
    n = np.array([[1.7, 1.71, 1.69], [1, 1, 1], [1.6, 1.61, 1.59], [1, 1, 1], [1.8, 1.82, 1.79], [1, 1, 1]])
    A = np.zeros((6, 2)); A[1] = (0.3, -0.5); A[4] = (-0.8, 1.2)
    return c, d, n, A


def _ref_trace(c, d, n, A, P, D):
    """Independent reference: intersection by bisection on the sag equation, normal from a numerical derivative."""
    z = 0.0; nb = 1.0
    for s in range(len(c)):
        sag = lambda r: c[s] * r * r / (1 + np.sqrt(1 - c[s] ** 2 * r * r)) + A[s, 0] * r ** 4 + A[s, 1] * r ** 6
        F = lambda t: (P[2] + t * D[2]) - z - sag(np.hypot(P[0] + t * D[0], P[1] + t * D[1]))
        t0 = (z - P[2]) / D[2]; lo, hi = t0 - 0.5, t0 + 0.5
        for _ in range(200):
            m = 0.5 * (lo + hi)
            if F(lo) * F(m) <= 0: hi = m
            else: lo = m
        P = P + 0.5 * (lo + hi) * D; r = np.hypot(P[0], P[1]); e = 1e-7
        dz = (sag(r + e) - sag(r - e)) / (2 * e); Nr = np.array([-dz * P[0] / max(r, 1e-15), -dz * P[1] / max(r, 1e-15), 1.0]); Nr /= np.linalg.norm(Nr)
        ci = Nr @ D; mu = nb / n[s, 0]; k = 1 - mu * mu * (1 - ci * ci); D = mu * D + (np.sqrt(k) - mu * ci) * Nr; nb = n[s, 0]
        z += d[s]
    return P + (z - P[2]) / D[2] * D


def test_trace_matches_root_finder_and_spheres_unchanged():
    c, d, n, A = _lens(); rng = np.random.default_rng(1); R = 20
    P = np.stack([rng.uniform(-0.15, 0.15, R), rng.uniform(-0.15, 0.15, R), -np.ones(R)], 1)
    D = np.tile([0.0, np.sin(0.2), np.cos(0.2)], (R, 1))
    T = lambda a: torch.tensor(a)[None]
    Pt = rt.trace(T(c), T(d), T(n), T(P), T(D), 0, asph=T(A))[0][0].numpy()
    ref = np.stack([_ref_trace(c, d, n, A, P[i], D[i]) for i in range(R)])
    assert np.abs(Pt - ref).max() < 1e-7
    P0 = rt.trace(T(c), T(d), T(n), T(P), T(D), 0)[0]; P1 = rt.trace(T(c), T(d), T(n), T(P), T(D), 0, asph=torch.zeros(1, 6, 2))[0]
    assert torch.equal(P0, P1) and (torch.tensor(Pt) - P0[0]).abs().max() > 1e-3


def _designs(N=5, n=6, seed=3):
    M = models.get(N); rng = np.random.default_rng(seed); T = rng.integers(0, M.NT, n); X, G, T = M.random_designs(rng, n, T)
    S = np.tile([50.0, 2.8, 22.0, 20.0, 60.0], (n, 1)); return M, X, G, T, S


def test_evaluate_zero_aspheres_identical():
    M, X, G, T, S = _designs(); M.set_bar('lj17fadi')
    o0 = M.evaluate(X, G, T, S); o1 = M.evaluate(X, G, T, S, A=np.zeros((len(T), 2 * M.N, 2)))
    for k in o0: assert torch.equal(torch.nan_to_num(o0[k].double(), nan=-9.0), torch.nan_to_num(o1[k].double(), nan=-9.0)), k
    assert o1['n_asph'].sum() == 0


def test_tokens_carry_aspheres():
    N = 6; M = models.get(N); rng = np.random.default_rng(5); T = np.repeat(np.arange(M.NT), 2); X, G, T = M.random_designs(rng, len(T), T)
    from lens import criteria
    A = criteria.canon_asph(rng.normal(size=(len(T), 2 * N, 2)), T)
    tok = TK.to_tokens(X, G, T, N, A=A); assert tok.shape[-1] == TK.NF14
    (X2, G2, T2, idx, A2), = TK.from_tokens(tok, asph=True).values()
    assert np.array_equal(X2, M.canon(X, T)) and np.array_equal(A2, A)
    (_, _, _, _, A0), = TK.from_tokens(TK.to_tokens(X, G, T, N), asph=True).values(); assert not A0.any()
    assert np.array_equal(TK.widen(TK.to_tokens(X, G, T, N))[..., :TK.NF], TK.to_tokens(X, G, T, N))


def test_split_keeps_outer_aspheres_only():
    N = 5; M = models.get(N); rng = np.random.default_rng(2); X, G, T = M.random_designs(rng, 1, [0])
    A = np.zeros((1, 2 * N, 2)); A[0, 2] = (0.1, 0.2); A[0, 3] = (0.3, 0.4)    # element 1, both surfaces
    r = TK.split(TK.to_tokens(X, G, T, N, A=A)[0], 1); el = np.flatnonzero(r[:, TK.K['kind']] == TK.ELEM)
    a, b = r[el[1]], r[el[2]]
    assert (a[TK.K['a4f']], a[TK.K['a4b']], b[TK.K['a4f']], b[TK.K['a4b']]) == (0.1, 0.0, 0.0, 0.3)


def test_asphere_rules():
    V = np.load(os.path.join(DATA, 'verdicts18.npz')); M = models.get(6); M.set_bar('lj17fadi')
    X, G, T, S = V['X'][:4], V['G'][:4], V['T'][:4], V['S'][:4]
    h = M.evaluate(X, G, T, S, mtf=False)['el_h2'][2, -1].item()             # rear clear semi-aperture of the last element (f units)
    f = M.build(torch.tensor(X[2:3]), torch.tensor(G[2:3]), int(T[2]))[4].item()   # A is in X units: A4 (f units) = A4 x f^3
    A = np.zeros((4, 12, 2)); A[1, 11, 0] = 1e-4; A[2, 11, 0] = 0.05 / h ** 4 / f ** 3; A[3, 0, 0] = A[3, 3, 0] = A[3, 5, 0] = 1e-4
    o = M.evaluate(X, G, T, S, A=A, mtf=False)
    assert o['n_asph'].tolist() == [0, 1, 1, 3]
    assert o['asph_dep_mm'][2] > 0.5 > o['asph_dep_mm'][1]
    assert o['margins'][3].min() < 0                                         # three aspheres on a 6-element lens: over the limit
    sl = o['asph_slope_deg'].numpy(); assert sl[0] == 0 and 0 < sl[1] < 90 and 0 < sl[2] < 90   # steepest aspheric slope (owner 2026-12-22: <= 40 deg)


def test_polish_empty_slots_is_plain_polish():
    M, X, G, T, S = _designs(n=2); M.set_bar('lj17fadi'); C = models.criteria(M.N)
    X1, a1 = C.polish(X, G, T, S, 2, C.FLOOR_STRICT)
    X2, a2, A2 = C.polish(X, G, T, S, 2, C.FLOOR_STRICT, slot=np.full((2, 2), -1))
    assert np.array_equal(X1, X2) and np.array_equal(a1, a2) and not A2.any()
