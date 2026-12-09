"""lens.seidel: third-order theory agrees with real rays where it should (small aperture), for several element counts."""
import numpy as np, pytest
from lens import models, seidel as SD, generator as G9, specs as PL


@pytest.mark.parametrize('N', [4, 6, 7])
def test_spherical_matches_real_rays_at_small_aperture(N):
    M = models.get(N); M.set_bar('lj10'); rng = np.random.default_rng(20 + N); n = 6000
    X, G, T = M.random_designs(rng, n, rng.integers(0, M.NT, n)); S = PL.spec5(np.full(n, 50.0), 16.0, rng.integers(0, 3, n))
    ok = M.prescreen(X, G, T, S); i = np.flatnonzero(ok)[:300]; X, G, T, S = X[i], G[i], T[i], S[i]
    o = M.evaluate(X, G, T, S, mtf=False); v = G9._np(o['rays_ok']).astype(bool)
    real = G9._np(o['desc'])[v, 0]; pred = G9._np(SD.predicted(SD.seidel(N, X, G, T, S), S))[v, 0]
    rel = np.abs(real - pred) / np.abs(real)                       # random designs: a few have large higher orders
    assert v.sum() > 30 and np.median(rel) < 0.05 and np.mean(rel < 0.2) > 0.8


def test_per_element_adds_up():
    M = models.get(6); rng = np.random.default_rng(2); X, G, T = M.random_designs(rng, 200, rng.integers(0, M.NT, 200))
    S = PL.spec5(np.full(200, 50.0), 4.0, rng.integers(0, 3, 200)); sd = SD.seidel(6, X, G, T, S)
    pe = SD.per_element(6, sd, T); assert np.allclose(G9._np(pe.sum(1)), G9._np(sd['sums']))
