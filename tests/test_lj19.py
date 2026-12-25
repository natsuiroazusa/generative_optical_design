"""lj19 bars: per-element thickness limit, length limit by focal length, higher 40 lp/mm floor for long lenses."""
import os, sys, numpy as np, torch, pytest
from lens import models, model as M, glass as TG, manuf as MF

T = lambda a: TG.T(a, TG.DT); ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')


def test_cap_table():
    BR = M.BARS['lj19bfadi']
    for d, k in ((10, .42), (20, .42), (26, .38), (50, .30), (75, .21), (97.5, .20), (120, .19), (200, .19)):
        assert float(M.cap_ratio(BR, T([k * d]), T([float(d)]))[0]) == pytest.approx(1.0, abs=1e-9)


def test_len_table():
    BR = M.BARS['lj19bfadi']; f = T([24., 45., 50., 74., 75., 85., 134., 135., 400.])
    assert M.len_ratio(BR, torch.ones(9, dtype=TG.DT), f).tolist() == pytest.approx([0, 0, 1 / 1.4, 1 / 1.4, 1 / 1.2, 1 / 1.2, 1 / 1.2, 1, 1])


def test_older_bars_have_no_new_rules():
    for k, b in M.BARS.items():
        assert ('el_cap' in b) == k.startswith('lj19'), k


def test_margins_and_floor():
    """On random lenses, a lens is valid under lj19 exactly when it is valid under lj18b and both ratios are at most 1; the fine floor only moves
    from 150 mm up."""
    N, B = 6, 300; F = models.get(N); old = F.BAR_NAME; X, G, tt = F.random_designs(np.random.default_rng(0), B, np.random.default_rng(1).choice(np.flatnonzero(MF.allowed(N)), B))
    S = np.tile([[90., 5.6, 13.5, 25., 1000.]], (B, 1))          # 90 mm: the beams are those of lj18b
    try:
        F.set_bar('lj18bfadi'); a = F.evaluate(X, G, tt, S, nray=64); F.set_bar('lj19bfadi'); b = F.evaluate(X, G, tt, S, nray=64)
    finally: F.set_bar(old)
    want = a['valid'] & (b['cap_q'].max(1).values <= 1) & (b['len_q'] <= 1); assert torch.equal(b['valid'], want); assert (b['cap_q'].max(1).values > 1).any() and (b['cap_q'].max(1).values <= 1).any(); assert torch.allclose(torch.nan_to_num(a['mtf']), torch.nan_to_num(b['mtf']))


def test_fine_floor_from_150mm():
    F = models.get(5); old = F.BAR_NAME; fl = T(np.full((2, 6), .5)); o = dict(mtf=torch.full((2, 6, 4), .2, dtype=TG.DT), fmm=T([135., 200.])); ok = torch.ones(2, dtype=torch.bool)
    try: F.set_bar('lj19bfadi'); o['mtf'][..., TG.REL_FREQS.index(1.5)] = .9; assert F.fine_parts(o, '', fl, None, None, ok)[1].tolist() == [True, False]
    finally: F.set_bar(old)


def test_corner_beams_of_long_lenses():
    f = T([50., 100., 200., 400., 300., 400.]); n = T([2., 2., 2.8, 4., 2.8, 8.]); m = M.pupils_of(M.BARS['lj19bfadi'], f, n); area = (m[2] * m[3]).tolist()
    assert area == pytest.approx([.36, .36, .6045, .7505, .6045, .7505]); assert all(float(v[0]) == w for v, w in zip(M.pupils_of(M.BARS['lj18bfadi'], f, n), (.75, 1., .45, .8)))


def test_first_optimisation_stage_uses_the_lens_own_beams():
    """preopt with its real rays (the harvest's setting) runs under lj19 and equals lj18b where the beams are the same (up to 100 mm)."""
    from lens import preopt as PO
    F = models.get(6); old = F.BAR_NAME; T_ = np.full(4, 6); X, G, _ = F.random_designs(np.random.default_rng(0), 4, T_); S = np.tile([[90., 2.8, 13.5, 25., 1000.]], (4, 1)); out = {}
    try:
        for b in ('lj18befadi', 'lj19befadi'):
            F.set_bar(b); out[b] = PO._resid_topo(F, T(X), torch.as_tensor(G), 6, T(S), dict(PO.CFG, rays=True))[0]; out[b + '300'] = PO._resid_topo(F, T(X), torch.as_tensor(G), 6, T(S * np.array([300 / 90, 1, .3, 1, 1])), dict(PO.CFG, rays=True))[0]
    finally: F.set_bar(old)
    def split(a, b): i = int((a != b[:, :a.shape[1]]).any(0).nonzero()[0]) if (a != b[:, :a.shape[1]]).any() else a.shape[1]; return torch.cat([b[:, :i], b[:, i + 7:]], 1), b[:, i:i + 7]
    rest, form = split(out['lj18befadi'], out['lj19befadi']); assert torch.equal(out['lj18befadi'], rest) and float(form.min()) >= 0 and float(form.max()) > 0      # + thickness of 6 elements and the length
    assert not torch.equal(out['lj18befadi300'], split(out['lj18befadi300'], out['lj19befadi300'])[0])


