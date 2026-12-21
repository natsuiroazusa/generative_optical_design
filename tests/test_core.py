"""Fast CPU checks of the shared core (a few seconds to a minute). The full small end-to-end run of a job is separate:
see the job's README (it takes ~25 min on CPU)."""
import os, numpy as np, pytest
from lens import DATA, glass as TG, model as F, criteria as C, generator as G9, moves as MV, model5 as F5, criteria5 as C5

HERE = os.path.dirname(os.path.abspath(__file__))


@pytest.fixture(scope='module')
def verdicts():
    F.set_bar('lj10'); return np.load(os.path.join(DATA, 'verdicts18.npz'))


def test_glass_cut():
    cut = {'lj10': 34, 'lj11': 24}[TG.GLASS_POLICY]          # lens.api picks lj11 when it is imported first
    assert len(TG.CAT) == 112 and int(TG.CUT.sum()) == cut and len(TG.ALLOWED) == 112 - cut
    assert not TG.CUT[TG.ALLOWED].any()


def test_five_element_model_is_separate():
    assert F.N == 6 and F5.N == 5 and F.NT == 144 and C5.F is F5 and C.F is F


def test_author_verdicts_reproduced(verdicts):
    """The lj10 rules must agree with all 18 of the author's verdicts (sound / not sound)."""
    V = verdicts; o = F.evaluate(V['X'], V['G'], V['T'], V['S'], nray=1024)
    acc = G9._np(G9.accept_out(o, C.FLOOR_STRICT)).astype(bool)
    assert np.array_equal(acc, V['sound'].astype(bool)), list(zip(V['names'], acc, V['sound']))


def test_optics_match_reference(verdicts):
    """Ray-traced numbers on the 18 judged lenses match the stored reference (tests/make_reference.py)."""
    V = verdicts; R = np.load(os.path.join(HERE, 'data', 'reference.npz'))
    o = F.evaluate(V['X'], V['G'], V['T'], V['S'], nray=1024)
    for k in ('desc', 'mtf', 'margins', 'cost'):
        np.testing.assert_allclose(G9._np(o[k]), R[k], rtol=1e-6, atol=1e-9, equal_nan=True, err_msg=k)
    assert np.array_equal(G9._np(o['valid']), R['valid'])


def test_polish_does_not_get_worse(verdicts):
    V = verdicts; rng = np.random.default_rng(0)
    X = V['X'].astype(float) * (1 + 0.01 * rng.standard_normal(V['X'].shape))
    G, T, S = V['G'].astype(int), V['T'].astype(int), V['S'].astype(float)
    r0, _ = C.resid(X, G, T, S, C.FLOOR_LOOK); Xp, _ = C.polish(X, G, T, S, 5, C.FLOOR_LOOK)
    r1, _ = C.resid(Xp, G, T, S, C.FLOOR_LOOK)
    n0, n1 = (G9._np(r0) ** 2).sum(1), (G9._np(r1) ** 2).sum(1)
    assert np.all(n1 <= n0 * (1 + 1e-9) + 1e-12)


def test_stop_moves(verdicts):
    V = verdicts; S, _ = MV.grid_spec(V['S'].astype(float))
    rows = MV.stop(V['X'].astype(float), V['G'].astype(int), V['T'].astype(int), S, np.ones(len(S)))
    assert len(rows['T']) > 0 and np.all((rows['T'] >= 0) & (rows['T'] < F.NT))


def test_lj15_build_floors():
    """lj15 = lj14 with build floors: same margin columns, never looser, and the stop-space floor bites where the iris has no room."""
    import glob, numpy as np
    from lens import api, models
    for path in sorted(glob.glob(os.path.join(os.path.dirname(__file__), '..', 'examples', '*.json'))):
        L = api.load(path); F = models.get(L.N); a = (L.X[None], L.G[None], np.array([L.T]), np.asarray(L.S, float)[None])
        F.set_bar('lj14'); m14 = F.evaluate(*a, mtf=False)['margins'][0].numpy(); F.set_bar('lj15'); m15 = F.evaluate(*a, mtf=False)['margins'][0].numpy(); F.set_bar('lj14r')
        assert m14.shape == m15.shape and (m15 <= m14 + 1e-9).all()
        names = api.rule_names(F, L.T, L.S); stop = [j for j, n in enumerate(names) if n.startswith('air space at the stop')]
        assert stop and all(m15[j] <= m14[j] for j in stop)
    assert models.get(6).BARS['lj15']['stop_space'] == 5.8 and models.get(6).BARS['lj15r']['ri'] == models.get(6).BARS['lj14r']['ri']


def test_lj16_iris_room():
    """lj16 = lj15 with the iris room scaled by focal length (min(5.8 mm, 0.106 f)) and air gaps allowed to touch: never
    tighter than lj15, unchanged at long focal lengths except for the air floor, and the same in the model and preopt."""
    import glob, numpy as np, torch
    from lens import api, models
    F6 = models.get(6); s = F6.stop_space(F6.BARS['lj16'], torch.tensor([24.0, 50.0, 100.0], dtype=torch.float64))
    assert np.allclose(s.cpu().numpy(), [2.544, 5.3, 5.8]) and F6.stop_space(F6.BARS['lj15'], torch.tensor([24.0])) == 5.8
    assert F6.BARS['lj16']['lim']['air'] == 0.0 and F6.BARS['lj16r']['ri'] == F6.BARS['lj15r']['ri'] and models.get(9).BARS['lj16']['stop_space']['per_f'] == 0.106
    for path in sorted(glob.glob(os.path.join(os.path.dirname(__file__), '..', 'examples', '*.json'))):
        L = api.load(path); F = models.get(L.N); a = (L.X[None], L.G[None], np.array([L.T]), np.asarray(L.S, float)[None])
        F.set_bar('lj15'); m15 = F.evaluate(*a, mtf=False)['margins'][0].numpy(); F.set_bar('lj16'); m16 = F.evaluate(*a, mtf=False)['margins'][0].numpy(); F.set_bar('lj14r')
        assert m15.shape == m16.shape and (m16 >= m15 - 1e-9).all()
