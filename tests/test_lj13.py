"""lj13: relative-illumination floor and per-lens vignetting (author, Dec 2026)."""
import numpy as np, torch
from lens import model as M, glass as TG


def test_floor_values():
    ri = M.BARS['lj13']['ri']; fno = torch.tensor([1.2, 1.4, 2.0, 2.8, 4.0]); hf = torch.full_like(fno, ri['theta_ref_deg'])
    ev = M.ri_floor_ev(fno, hf, ri).numpy()
    assert np.allclose(ev, [-2.737, -2.515, -2.0, -1.514, -1.0], atol=2e-3)
    assert np.isclose(M.ri_floor_ev(torch.tensor([8.0]), torch.tensor([ri["theta_ref_deg"]]), ri).item(), -1.0)   # no tightening past f/4
    # wider than the reference loosens the floor, narrower never tightens it
    wide = M.ri_floor_ev(torch.tensor([2.0]), torch.tensor([42.0]), ri).item(); tele = M.ri_floor_ev(torch.tensor([2.0]), torch.tensor([6.0]), ri).item()
    assert wide < -3.1 and tele == -2.0


def test_vignetting_family():
    m = torch.tensor([0.45, 0.6, 0.75, 0.9, 1.0]); F, s = M.vig_family(m)
    assert np.allclose(s[[0, 2, 4]].numpy(), [0.8, 1.0, 1.0]) and np.allclose(F[0].item(), 0.36)
    assert np.allclose(M.vig_m_of_frac(F).numpy(), m.numpy())                          # inverse


def _lenses(n=200, seed=5):
    rng = np.random.default_rng(seed); T = rng.integers(0, M.NT, n); X, G, T = M.random_designs(rng, n, T)
    S = np.column_stack([rng.uniform(35, 120, n), rng.uniform(1.4, 4, n), rng.uniform(10, 25, n), np.full(n, 15.0), np.full(n, 1e9)])
    return X, G, T, S


def test_lj13_pupils_between_caps_and_floor_met():
    M.set_bar('lj13'); X, G, T, S = _lenses()
    try: o = M.evaluate(X, G, T, S, nray=64)
    finally: M.set_bar('lj11')
    pu = o['pupils'].numpy(); ok = o['rays_ok'].numpy() & np.isfinite(o['ri_nat_ev'].numpy()).all(1)
    assert ok.sum() > 20
    assert (pu[ok, 0] >= 0.75 - 1e-9).all() and (pu[ok, 2] >= 0.45 - 1e-9).all() and (pu[ok] <= 1 + 1e-9).all()   # never more vignetting than 'cal'
    meets = ok & (o['margins'][:, -1].numpy() >= 0)
    got, flo = o['ri_ev'].numpy(), o['ri_floor_ev'].numpy()
    assert (got[meets] >= flo[meets] - 0.02).all()                                    # vignetted only down to the floor
    assert (o['margins'][:, -1].numpy()[ok & ~meets] < 0).all()


def test_lj11_has_fixed_pupils():
    M.set_bar('lj11'); X, G, T, S = _lenses(40)
    o = M.evaluate(X, G, T, S, nray=16)
    assert np.allclose(o['pupils'].numpy(), [0.75, 1.0, 0.45, 0.8]) and 'ri_ev' not in o
