"""lens.models: the free model for any element count."""
import numpy as np, pytest
from lens import models, model5 as F5, criteria5 as C5, generator as G9, specs as PL


def test_n6_is_the_original():
    from lens import model, criteria
    assert models.get(6) is model and models.criteria(6) is criteria


def test_n5_matches_model5():
    """get(5) is built the same way as lens.model5 (lookjob8-10): identical numbers."""
    M = models.get(5); C = models.criteria(5); rng = np.random.default_rng(1)
    for mod in (M, F5): mod.set_bar('lj10')
    X, G, T = F5.random_designs(rng, 300, rng.integers(0, F5.NT, 300)); S = PL.spec5(np.full(300, 50.0), 4.0, rng.integers(0, 3, 300))
    a, b = M.evaluate(X, G, T, S, nray=64), F5.evaluate(X, G, T, S, nray=64)
    for k in ('desc', 'margins', 'mtf', 'valid'):
        assert np.array_equal(G9._np(a[k]), G9._np(b[k]), equal_nan=True), k
    ra, _ = C.resid(X, G, T, S, C.FLOOR_STRICT); rb, _ = C5.resid(X, G, T, S, C5.FLOOR_STRICT)
    assert np.array_equal(G9._np(ra), G9._np(rb), equal_nan=True)


@pytest.mark.parametrize('N', [3, 4, 7, 8])
def test_other_counts_evaluate(N):
    """Every layout of N elements traces, with a fixed margin width 2N + 10, and the criteria polish runs."""
    M = models.get(N); C = models.criteria(N); M.set_bar('lj10'); rng = np.random.default_rng(N)
    assert M.N == N and M.NT == sum(1 for t in M.TOPOS) and C.F is M
    n = 2 * M.NT; T = np.repeat(np.arange(M.NT), 2); X, G, T = M.random_designs(rng, n, T)
    S = PL.spec5(np.full(n, 50.0), 5.6, rng.integers(0, 3, n))
    o = M.evaluate(X, G, T, S, nray=32)
    assert G9._np(o['margins']).shape == (n, 2 * N + 10)
    ok = M.prescreen(X, G, T, S)
    if ok.any():
        i = np.flatnonzero(ok)[:4]; Xp, _ = C.polish(X[i], G[i], T[i], S[i], 2, C.FLOOR_LOOK)
        assert np.isfinite(Xp).all()


def test_layout_counts():
    """Layouts: 2^(N-1) cement patterns x stop positions in air spaces (front, rear, or between uncemented elements)."""
    for N in range(3, 9):
        M = models.get(N); expect = sum(2 + (N - 1 - sum(c)) for c in __import__('itertools').product((0, 1), repeat=N - 1))
        assert M.NT == expect, (N, M.NT, expect)
