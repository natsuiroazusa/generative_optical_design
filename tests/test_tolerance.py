"""lens.tolerance: zero tolerances reproduce the nominal check; perturbations stay inside the stated limits."""
import os, numpy as np
from lens import tolerance as TL, models, DATA


def test_zero_tolerance_is_nominal():
    models.get(6).set_bar('lj10'); V = np.load(os.path.join(DATA, 'verdicts18.npz')); i = np.arange(6)
    r = TL.trials(6, V['X'][i], V['G'][i], V['T'][i], V['S'][i], k=2, tol=dict(rel_curv=0.0, thick_mm=0.0, air_mm=0.0))
    assert np.array_equal(r['as_built_yield'], r['nominal_good'].astype(float))
    assert np.allclose(r['headroom_median'], r['nominal_headroom'])


def test_perturbation_size():
    M = models.get(6); V = np.load(os.path.join(DATA, 'verdicts18.npz')); rng = np.random.default_rng(0)
    X = M.canon(V['X'], V['T']); Xp = TL.perturb(6, X, V['G'], V['T'], V['S'], rng)
    rel = np.abs(Xp[:, :M.CV] - X[:, :M.CV]) / np.maximum(np.abs(X[:, :M.CV]), 1e-12)
    assert rel.max() <= 0.002 + 1e-12 and np.abs(Xp - X)[:, M.CV:].max() > 0
