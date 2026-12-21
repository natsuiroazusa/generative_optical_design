"""lj17: fast wide cells, size-scaled glass floors, the 0.9 field, sound form (2026-12-17; docs/BAR_LJ17.md)."""
import os, numpy as np, torch, pytest
from lens import model as M, models, tokens as TK

REAL = os.path.join(os.path.dirname(__file__), '..', 'jobs', 'lookjob13', 'data', 'real13.npz')
# the real-lens rebuilds are not distributed with the package: tests on them run only where the file exists
needs_real = pytest.mark.skipif(not os.path.exists(REAL), reason='real-lens rebuilds not available (not distributed)')


def _spec(f, fno):
    f = np.atleast_1d(np.asarray(f, float)); fno = np.broadcast_to(np.asarray(fno, float), f.shape)
    return torch.as_tensor(fno), torch.as_tensor(np.degrees(np.arctan(21.63 / f)))


def _real(titles):
    Z = np.load(REAL, allow_pickle=True); idx = [int(np.flatnonzero(np.char.find(Z['title'].astype(str), t) >= 0)[0]) for t in titles]
    S = np.stack([Z['f'], Z['fno'], Z['hf'], np.full(len(Z['f']), 15.0), np.full(len(Z['f']), 1e9)], 1)[idx]
    return Z['tokens'][idx], S


def _judge(bar, tok, S, nray=1024):
    """good, valid and the evaluate output per element-count group, in input order."""
    good = np.zeros(len(tok), bool); valid = np.zeros(len(tok), bool); outs = {}
    for N, (X, G, T, ix) in TK.from_tokens(tok).items():
        F = models.get(N); C = models.criteria(N); old = F.BAR_NAME; F.set_bar(bar)
        try:
            o = F.evaluate(X, G, T, S[ix], nray=nray); ok = C._parts(o, C.FLOOR_STRICT, None, None, None)[1].numpy()
        finally: F.set_bar(old)
        good[ix] = ok & o['valid'].numpy(); valid[ix] = o['valid'].numpy(); outs[N] = (o, ix, X, G, T)
    return good, valid, outs


def test_definitions():
    b = M.BARS['lj17']; r = M.BARS['lj17r']
    for k in ('field9', 'cells', 'edge_k', 'centre_k', 'form', 'mtf20'): assert b[k] == r[k]
    assert b['field9'] == 0.9 and b['cells']['mtf'][:5] == (1.0,) * 5 and abs(b['cells']['mtf'][5] * 0.15 - 0.08) < 1e-12
    assert r['ri'] == M.BARS['lj16r']['ri'] and b['stop_space'] == M.BARS['lj16']['stop_space'] and b['lim'] == M.BARS['lj16']['lim']
    for old in ('lj14', 'lj15', 'lj16', 'lj16r'):                                         # the older bars keep their rules
        assert not any(M.BARS[old].get(k) for k in ('field9', 'cells', 'edge_k', 'centre_k', 'form'))


def test_cell_weights():
    B = M.BARS['lj17']; fno, hf = _spec([24, 28, 35, 45, 50, 24, 24, 35], [2.0, 2.8, 2.0, 1.4, 1.4, 8.0, 3.5, 3.5])
    w = M.cell_w(B, fno, hf).numpy()
    assert np.allclose(w[:3, :2], 1.0) and np.allclose(w[3:5, :2], 0.0)                    # 24-35 mm fast: full; 45 / 50 mm: none
    assert w[5, 0] == 1.0 and w[5, 1] == 0.0 and abs(w[6, 1] - 0.5 / 1.2) < 1e-9          # f/8: wide but not fast; f/3.5: part
    assert abs(w[0, 2] - 1.0) < 1e-9 and 0.3 < w[2, 2] < 0.4 and w[3, 2] == 0.0           # colour weight: 24 mm full, 35 mm ~1/3


def test_floors_and_colour_limits():
    M.set_bar('lj17')
    try:
        fno, hf = _spec([28, 50, 24, 135], [2.0, 1.4, 8.0, 2.0]); o = dict(mtf=torch.zeros(4, 6, 4), cell_w=M.cell_w(M.BAR, fno, hf), valid=torch.ones(4, dtype=torch.bool))
        fl = M.mtf_floors(o, torch.tensor([0.5, 0.5, 0.3, 0.3, 0.15, 0.15])).numpy()
        assert np.allclose(fl[0], [0.5, 0.5, 0.3, 0.3, 0.15, 0.08]) and np.allclose(fl[1:], [0.5, 0.5, 0.3, 0.3, 0.15, 0.15])
        f9 = M.mtf9_floors(o, torch.tensor([0.5, 0.5, 0.3, 0.3, 0.15, 0.15])).numpy()
        assert np.allclose(f9[1], [0.2, 0.2]) and np.allclose(f9[0], [0.2, 0.3 - 0.22 * 2 / 3])
        ls, ds = M.colour_dist_scale(o)
        assert abs(float(ls[2]) * 10 - 35.0) < 0.05 and abs(float(ds[2]) * 1.5 - 3.0) < 0.01 and float(ls[1]) == 1.0 and float(ls[3]) == 1.0
    finally: M.set_bar('lj11')


def test_glass_floors_scale_with_diameter():
    B = M.BARS['lj17']; fmm = torch.tensor([50.0, 50.0, 50.0]); h = torch.tensor([10.0, 20.0, 96.0]) / 2 / 50.0   # diameters 10, 20, 96 mm
    assert np.allclose(M.el_edge_floor(B, h, fmm).numpy(), [0.8, 0.8, 2.4])
    assert np.allclose(M.el_centre_floor(B, h, fmm).numpy(), [0.8, 1.0, 1.2])


def test_field9_pupil_matches_neighbours():
    """With the 0.9 field moved onto 0.7 or 1.0, its MTF equals that field's MTF exactly (same pupil, same rays)."""
    rng = np.random.default_rng(5); n = 64; T = rng.integers(0, M.NT, n); X, G, T = M.random_designs(rng, n, T)
    S = np.column_stack([rng.uniform(35, 120, n), rng.uniform(2, 5.6, n), rng.uniform(10, 25, n), np.full(n, 15.0), np.full(n, 1e9)])
    for frac, cols in ((1.0, slice(4, 6)), (0.7, slice(2, 4))):
        M.BARS['_t17'] = dict(M.BARS['lj17'], field9=frac); M.set_bar('_t17')
        try: o = M.evaluate(X, G, T, S, nray=32)
        finally: M.set_bar('lj11'); del M.BARS['_t17']
        ok = o['rays_ok'].numpy(); a = o['mtf9'].numpy()[ok]; b = o['mtf'][:, cols].numpy()[ok]
        assert np.allclose(np.nan_to_num(a), np.nan_to_num(b), atol=1e-12)
        if frac == 1.0:                                                                    # 20 lp/mm alone: 0.9 field (= corner here) and corner
            M.set_bar('lj17')
            try: v = M.mtf20_values(o).numpy()[ok]
            finally: M.set_bar('lj11')
            assert np.allclose(np.nan_to_num(v[:, :2]), np.nan_to_num(v[:, 2:]), atol=1e-12) and np.allclose(np.nan_to_num(v[:, 2:]), np.nan_to_num(b[:, :, 1]))


def test_form_numbers_from_diagnostics():
    rng = np.random.default_rng(7); n = 64; T = rng.integers(0, M.NT, n); X, G, T = M.random_designs(rng, n, T)
    S = np.column_stack([rng.uniform(35, 120, n), rng.uniform(1.4, 8, n), rng.uniform(10, 25, n), np.full(n, 15.0), np.full(n, 1e9)])
    M.set_bar('lj17')
    try: o = M.evaluate(X, G, T, S, nray=16)
    finally: M.set_bar('lj11')
    t, h1, h2, c1, c2 = (o[k].numpy() for k in ('el_t', 'el_h1', 'el_h2', 'el_c1', 'el_c2')); D = 2 * np.maximum(h1, h2)
    assert np.allclose(o['form_depth'].numpy(), t.sum(1) / D.max(1), rtol=1e-9)
    q = np.where(np.abs(c1 - c2) > 1e-9, np.abs((c1 + c2) / np.where(np.abs(c1 - c2) > 1e-9, c1 - c2, 1)), 50.0).clip(max=50)
    assert np.allclose(o['form_bend'].numpy(), q.max(1), rtol=1e-9)


@needs_real
def test_lj17x_measures_without_new_rules():
    """lj17x reports every lj17 number but keeps lj16's verdicts on geometry and the 6 MTF figures."""
    Z = np.load(REAL, allow_pickle=True); sel = np.arange(0, 238, 3)
    S = np.stack([Z['f'], Z['fno'], Z['hf'], np.full(238, 15.0), np.full(238, 1e9)], 1)[sel]
    _, v16, o16 = _judge('lj16', Z['tokens'][sel], S, 128); _, v17, o17 = _judge('lj17x', Z['tokens'][sel], S, 128)
    assert (v16 == v17).all()
    for N in o16: assert torch.allclose(torch.nan_to_num(o16[N][0]['mtf']), torch.nan_to_num(o17[N][0]['mtf']))


@needs_real
@pytest.mark.parametrize('bar', ['lj17', 'lj17r'])
def test_real_fast_wides(bar):
    """Credible real fast wides that lj16 failed pass lj17; a faulty rebuild still fails."""
    passing = ['US 3,862,794 Example 2', 'JP 1981-012612 Example 1', 'US 4,158,482 Example 1']
    tok, S = _real(passing + ['US 4,018,512 Example 1'])                                  # last: Fujinon 35/1.9 rebuild (axis MTF 0.05)
    g16, _, _ = _judge('lj16', tok, S); g17, _, _ = _judge('lj17', tok, S)
    assert not g16.any() and g17[:3].all() and not g17[3]


def test_polish_runs_under_lj17():
    """Residual width is fixed per layout and the LM polish takes steps under lj17 (per-lens floors broadcast)."""
    from lens import criteria as C
    rng = np.random.default_rng(3); n = 12; T = np.full(n, 40); X, G, T = M.random_designs(rng, n, T)
    S = np.column_stack([np.full(n, 28.0), np.full(n, 2.0), np.full(n, 37.7), np.full(n, 15.0), np.full(n, 1e9)])
    M.set_bar('lj17')
    try:
        o = M.evaluate(X, G, T, S, nray=16); r, acc = C._parts(o, C.FLOOR_STRICT, C.PUSH, None, None)
        assert r.shape[0] == n and r.ndim == 2 and torch.isfinite(r).all()
        X2, _ = C.polish(X, G, T, S, 2, C.FLOOR_STRICT, push=C.PUSH); assert np.isfinite(X2).all()
    finally: M.set_bar('lj11')
