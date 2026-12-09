"""lj14: element rules recalibrated on real lenses (author, Dec 2026)."""
import numpy as np, torch
from lens import model as M


def _lenses(n=200, seed=11):
    rng = np.random.default_rng(seed); T = rng.integers(0, M.NT, n); X, G, T = M.random_designs(rng, n, T)
    S = np.column_stack([rng.uniform(35, 120, n), rng.uniform(1.4, 4, n), rng.uniform(10, 25, n), np.full(n, 15.0), np.full(n, 1e9)])
    return X, G, T, S


def _eval(bar, *a, **kw):
    M.set_bar(bar)
    try: return M.evaluate(*a, **kw)
    finally: M.set_bar('lj11')


def test_definitions():
    b = M.BARS['lj14']; m = b['manuf']
    assert m['steep'] == 0.85 and m['steep_own'] and m['land'] == 0.0 and m['edge'] == 0.3 and m['dt'] == 35.0 and m['dt_centre'] and m['front_free']
    assert b['lim'] == dict(glass_centre=0.6, glass_edge=0.3, air=0.0) and b['flats']
    assert M.BARS['lj14r']['ri'] == M.BARS['lj13']['ri'] and M.BARS['lj14r']['manuf'] == m
    for old in ('lj11', 'lj13'):                                                          # the older bars keep their rules
        assert M.BARS[old]['manuf'] == dict(steep=0.72, edge=0.5, dt=40.0, land=1.0, front_free=True) and not M.BARS[old].get('flats')


def test_steepness_is_per_surface_on_own_aperture():
    X, G, T, S = _lenses(); o = _eval('lj14', X, G, T, S, nray=32)
    c1, c2, h1, h2 = (o[k].numpy() for k in ('el_c1', 'el_c2', 'el_h1', 'el_h2'))
    want = np.maximum(np.abs(c1) * h1, np.abs(c2) * h2); got = o['steep_el'].numpy()
    ok = o['rays_ok'].numpy()
    # steep_el is in element order of the layout's surfaces, the diagnostics in element-index order: compare sorted rows
    assert np.allclose(np.sort(got[ok], 1), np.sort(want[ok], 1), atol=1e-9)
    o11 = _eval('lj11', X, G, T, S, nray=32)
    hc = np.maximum(h1, h2); old = np.maximum(np.abs(c1), np.abs(c2)) * hc            # the lj11 definition, same apertures
    assert np.allclose(np.sort(o11['steep_el'].numpy()[ok], 1), np.sort(old[ok], 1), atol=1e-9)
    assert (np.sort(got[ok], 1) <= np.sort(old[ok], 1) + 1e-12).all()                  # never steeper than the old reading


def test_lj14_admits_more_random_designs():
    X, G, T, S = _lenses(400, seed=3)
    v11 = _eval('lj11', X, G, T, S, nray=16)['valid'].numpy(); v14 = _eval('lj14', X, G, T, S, nray=16)['valid'].numpy()
    assert v14.sum() >= v11.sum()
