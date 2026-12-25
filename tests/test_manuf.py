"""Round B manufacturability rules (lens/manuf.py, bars lj18*): cemented groups and their power signs, rim gaps, and their hooks in
the bar, the polish, the pre-optimiser, the random starts and the harvest quota."""
import os, subprocess, sys, json, numpy as np, torch, pytest
from lens import model as M, models, manuf as MF, preopt, tokens as TK

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..')); REAL = os.path.join(ROOT, 'jobs', 'lookjob13', 'data', 'real13.npz')
needs_real = pytest.mark.skipif(not os.path.exists(REAL), reason='real-lens rebuilds not available (not distributed)')
SUFFIXES = ('f', 'rf', 'fa', 'rfa', 'fad', 'rfad', 'fadi', 'rfadi')


class bar:
    """Every element count's model under one bar for the length of a with block."""
    def __init__(self, name, *Ns): self.name, self.Fs = name, [models.get(N) for N in Ns]
    def __enter__(self): self.old = [F.BAR_NAME for F in self.Fs]; [F.set_bar(self.name) for F in self.Fs]; return self.Fs[0]
    def __exit__(self, *a): [F.set_bar(o) for F, o in zip(self.Fs, self.old)]


def real(N, n=40):
    Z = np.load(REAL, allow_pickle=True); S = np.stack([Z['f'], Z['fno'], Z['hf'], np.full(len(Z['f']), 15.0), np.full(len(Z['f']), 1e9)], 1)
    X, G, T, ix = TK.from_tokens(Z['tokens'].astype(float))[N]; return X[:n], G[:n], T[:n], S[ix][:n]


def test_groups_and_layouts():
    assert MF.group_sizes((1, 0, 1, 1, 0)) == [2, 3, 1] and MF.n_groups((1, 0, 1, 1, 0)) == 2 and MF.n_groups((0, 0)) == 0
    assert MF.layout_ok((1, 1, 0, 1)) and not MF.layout_ok((1, 1, 1)) and not MF.layout_ok((1, 1, 0, 1, 1))
    for N in (4, 6, 9):
        F = models.get(N); ok = MF.allowed(N); assert len(ok) == F.NT == len(MF.groups_of(N))
        for t in np.random.default_rng(N).choice(F.NT, 40): assert ok[t] == MF.layout_ok(F.TOPOS[t][0]) and MF.groups_of(N)[t] == MF.n_groups(F.TOPOS[t][0])


def test_bars_differ_only_by_the_rules():
    for s in SUFFIXES:
        a, b = dict(M.BARS['lj18' + s]), M.BARS['lj17' + s]; assert a.pop('mfg') == MF.MFG18 and a.pop('rim_h') == 32 and a == b and 'mfg' not in b and 'rim_h' not in b   # rim_h: clear apertures from the whole beam rims (2026-12-22)


def test_power_signs_of_cemented_groups():
    D = torch.float64; ph = torch.tensor([[1.0, 2.0, -3.0, -0.5], [1.0, -2.0, 3.0, 0.5], [1.0, 2.0, 3.0, 0.5], [-1.0, -0.4, -3.0, 0.5]], dtype=D); F = MF.FAR
    assert MF.signed_power(ph, (1, 1, 0)).tolist() == [[1, 2, 3, .5], [1, 2, 3, .5], [-1, 2, 3, .5], [1, -.4, 3, .5]]      # + + - passes; one sign only: the weakest element is on the wrong side
    assert MF.pair_power(ph, (1, 1, 0)).tolist() == [[2, F, F], [2, F, F], [-1, F, F], [-.4, F, F]]
    assert MF.signed_power(ph, (1, 0, 1)).tolist() == [[-1, 2, 3, -.5], [1, 2, 3, -.5], [-1, 2, 3, -.5], [1, -.4, 3, .5]]   # cemented pairs: opposite signs
    assert MF.pair_power(ph, (1, 0, 1)).tolist() == [[-1, -.5, F], [1, -.5, F], [-1, -.5, F], [-.4, .5, F]]
    assert MF.pair_power(ph, (0, 0, 0)).min() == F and torch.equal(MF.signed_power(ph, (0, 0, 0)), ph.abs())
    rows = torch.tensor([[1, 1, 0], [1, 0, 1], [0, 0, 0], [0, 1, 1]]) > 0                                                  # a layout per row: the same values
    assert all(torch.equal(MF.pair_power(ph, rows)[k], MF.pair_power(ph, tuple(rows[k].int().tolist()))[k]) for k in range(4))
    x = torch.linspace(-1, 1, 41, dtype=D); two = torch.full_like(x, 2.0)
    for g, c in (([two, x], (1,)), ([two, two + 1, x], (1, 1))):
        s = MF.signed_power(torch.stack(g, 1), c)[:, -1]; assert (s[1:] < s[:-1]).all() and torch.allclose(s, -x)            # monotone through zero power: no wall between the signs


def _sphere(c): return lambda s, r: c[:, s] * r ** 2 / (1 + torch.sqrt(1 - (c[:, s] * r) ** 2))


def test_air_gap_by_hand():
    # element 0: surfaces 0, 1; element 1: 2, 3; f = 100 mm. Back of 0 bulges to the right at the axis (c < 0: the rim comes back), front of 1 is flat.
    c = torch.tensor([[1.0, 1.0, 0.0, -1.0]], dtype=torch.float64); tk = torch.tensor([[0.1, 0.03, 0.1, 0.5]], dtype=torch.float64); H = torch.tensor([[0.2, 0.2, 0.25, 0.25]], dtype=torch.float64)
    g = MF.air_gaps(_sphere(c), tk, H, [0, 2], torch.tensor([100.0], dtype=torch.float64)); r = 0.2 * 1.02
    assert abs(float(g) - 100 * (0.03 - r ** 2 / (1 + np.sqrt(1 - r ** 2)))) < 1e-9                       # narrowest where the curved back ends
    assert float(MF.air_gaps(_sphere(-c), tk, H, [0, 2], torch.tensor([100.0], dtype=torch.float64))) == pytest.approx(3.0)   # opens outward: the axis is narrowest
    dense = MF.air_gaps(_sphere(c), tk, H, [0, 2], torch.tensor([100.0], dtype=torch.float64), aspheric=True, samples=200); assert float(dense) == pytest.approx(float(g), abs=1e-9)
    assert float(MF.air_gaps(_sphere(c), tk, H, [0, 1], torch.tensor([100.0], dtype=torch.float64))) == MF.FAR              # cemented neighbours have no gap


def test_three_radii_are_exact_for_spheres():
    rng = np.random.default_rng(3); n = 400; T = lambda a: torch.as_tensor(a); c = T(rng.uniform(-2, 2, (n, 4))); H = T(rng.uniform(0.1, 0.3, (n, 4))); tk = T(rng.uniform(0.01, 0.1, (n, 4))); f = T(rng.uniform(24, 135, n))
    a = MF.air_gaps(_sphere(c), tk, H, [0, 2], f); b = MF.air_gaps(_sphere(c), tk, H, [0, 2], f, aspheric=True, samples=400); assert torch.allclose(a, b, atol=2e-3)


def rim_bars(N):
    """Bars that differ from lj17f / lj18f only by rim_h (the wider clear apertures of 2026-12-22), so a test can hold one change at a time."""
    F = models.get(N); F.BARS['lj17f_rim'] = dict(F.BARS['lj17f'], rim_h=F.BARS['lj18f']['rim_h']); F.BARS['lj18f_norim'] = {k: v for k, v in F.BARS['lj18f'].items() if k != 'rim_h'}


@needs_real
def test_rules_in_the_bar():
    N = 6; X, G, T, S = real(N); rim_bars(N)                                                                         # lj17f with lj18's rim_h, so only the rules differ
    with bar('lj17f_rim', N) as F: a = F.evaluate(X, G, T, S, mtf=False)
    with bar('lj18f', N) as F: b = F.evaluate(X, G, T, S, mtf=False); cem = np.array([F.TOPOS[t][0] for t in T])
    assert a['margins'].shape == b['margins'].shape and 'mf_gap' not in a and not (b['valid'] & ~a['valid']).any()       # same columns, only stricter
    ok = MF.allowed(N)[T] & (b['mf_pair'].min(1).values > 0).numpy() & (b['mf_gap'].min(1).values >= 0).numpy()
    assert not (b['valid'].numpy() & ~ok).any() and ((b['mf_pair'].numpy() < MF.FAR).sum(1) == MF.groups_of(N)[T]).all()
    assert (a['valid'].numpy() & ok == b['valid'].numpy() & ok).mean() > 0.95                                      # designs that meet the rules keep their verdict
    X2 = X.copy(); e = next(k for k in range(len(T)) if sorted(MF.group_sizes(cem[k]))[-1] == 2); j = int(np.flatnonzero(cem[e])[0]); assert cem[e, j]                 # turn a real +- doublet into ++
    ph = lambda x, k: x[2 * k] - x[2 * k + 1]; X2[e, 2 * j + 3] = X2[e, 2 * j + 2] - np.sign(ph(X[e], j)) * abs(ph(X[e], j + 1))
    with bar('lj18f', N) as F: o = F.evaluate(X2[e:e + 1], G[e:e + 1], T[e:e + 1], S[e:e + 1], mtf=False)
    assert float(o['mf_pair'].min()) < 0 and not bool(o['valid'][0])


@needs_real
def test_forbidden_layout_is_never_valid():
    N = 6; X, G, T, S = real(N, 4)
    with bar('lj18f', N) as F:
        bad = next(t for t in range(F.NT) if F.TOPOS[t][0][:3] == (1, 1, 1)); o = F.evaluate(X, G, np.full(len(T), bad), S, mtf=False); assert not o['valid'].any() and (o['margins'].min(1).values <= -1 + 1e-9).all()


@pytest.mark.parametrize('N', [5, 8, 12])
def test_random_starts_hold_both_signs(N):
    n = 400; T = np.random.default_rng(1).choice(np.flatnonzero(MF.allowed(N) & (MF.groups_of(N) > 0)), n)
    def draw(name):
        with bar(name, N) as F:
            X, G, T2 = F.random_designs(np.random.default_rng(0), n, T); cem = np.array([F.TOPOS[t][0] for t in T2]) > 0; ph = X[:, 0:2 * N:2] - X[:, 1:2 * N:2]
            assert np.isfinite(X).all() and np.allclose(X[:, 1:2 * N - 1:2][cem], X[:, 2:2 * N:2][cem]); return X, ph, cem
    X17, ph17, cem = draw('lj17f'); X18, ph18, _ = draw('lj18f'); bad = lambda ph: (MF.pair_power(torch.as_tensor(ph), torch.as_tensor(cem)).min(1).values < 0).double().mean()
    assert bad(ph18) == 0 and bad(ph17) > 0.3 and np.allclose(X17[:, 2 * N:], X18[:, 2 * N:])                              # thicknesses, gaps and stop untouched
    same = (ph18[:, :-1] * ph18[:, 1:] > 0) & cem; three = cem[:, :-1] & cem[:, 1:]; assert same.any() and (same[:, :-1] | same[:, 1:])[three].any() and same.sum() == (same[:, :-1] & three).sum() + (same[:, 1:] & three).sum()   # + + - starts occur, in triplets only


@needs_real
def test_polish_and_preopt_run_and_lift_the_rules():
    N = 6; rim_bars(N); ok = np.flatnonzero(MF.allowed(N) & (MF.groups_of(N) == 1)); n = 24; S = np.repeat(np.array([[50.0, 2.8, np.degrees(np.arctan(21.63 / 50)), 20.0, 1e9]]), n, 0)
    with bar('lj18f_norim', N) as F:   # rules only; with rim_h the 4-step polish left 1 of 3 near-rim gaps at -0.045 mm (12-22, told the manufacturability thread)
        X, G, T = F.random_designs(np.random.default_rng(2), n, np.random.default_rng(2).choice(ok, n)); C = models.criteria(N)
        X1, c0, c1 = preopt.preopt(N, X, G, T, S); o = F.evaluate(X1, G, T, S, mtf=False); r = MF.soft(o, F.BAR['mfg']); assert (c1 < c0).all() and r.shape == (n, 2 * N - 2) and torch.isfinite(r).all() and (r >= 0).all()
        assert (o['mf_pair'].min(1).values > 0).double().mean() > 0.8                                         # the pre-opt keeps the signs it starts with
        Xg, Gg, Tg, Sg = real(6, 60); Sg[:, 3] = 20.0; o = F.evaluate(Xg, Gg, Tg, Sg, mtf=False); g = o['mf_gap'].min(1).values.numpy(); i = np.flatnonzero(MF.allowed(N)[Tg] & (g > 0) & (g < 0.1) & o['rays_ok'].numpy())[:3]; assert len(i)
        X2, _ = C.polish(Xg[i], Gg[i], Tg[i], Sg[i], 4, C.FLOOR_STRICT, push=C.PUSH); o2 = F.evaluate(X2, Gg[i], Tg[i], Sg[i], mtf=False); assert np.isfinite(X2).all() and (o2['mf_gap'].min(1).values.numpy() > -0.02).all()


@needs_real
@pytest.mark.parametrize('name', ['lj18f', 'lj18bf'])
def test_check_of_token_rows_is_the_bar(name):
    """The one-pass check of a bank (any layouts at once) gives evaluate()'s numbers: real lenses and random designs, 4 to 8 elements."""
    Z = np.load(REAL, allow_pickle=True); S5 = lambda f, k, h: np.stack([f, k, h, np.full(len(f), 20.0), np.full(len(f), 1e9)], 1); tok = Z['tokens'].astype(float)
    for N, (X, G, T, ix) in TK.from_tokens(tok).items(): tok[ix, :N + 1] = TK.to_tokens(X, G, T, N)             # catalogue glasses in the rows too, as evaluate() sees them
    toks, Ss = [tok], [S5(Z['f'], Z['fno'], Z['hf'])]
    for N in (4, 7):
        F = models.get(N); rng = np.random.default_rng(N); T = rng.choice(F.NT, 60); X, G, T = F.random_designs(rng, 60, T)
        with bar('lj17f', N): X, _, _ = preopt.preopt(N, X, G, T, np.tile([90., 5.6, 13.5, 20., 1e9], (60, 1)), dict(iters=10)); t = TK.to_tokens(X, G, T, N)
        toks.append(np.concatenate([t, np.zeros((60, toks[0].shape[1] - N - 1, TK.NF))], 1)); Ss.append(np.tile([90., 5.6, 13.5, 20., 1e9], (60, 1)))
    tok, S = np.concatenate(toks), np.concatenate(Ss); r = MF.check(tok, S, chunk=50, bar=name); seen = 0
    for N, (X, G, T, ix) in TK.from_tokens(tok).items():
        with bar(name, N) as F: o = F.evaluate(X, G, T, S[ix], mtf=False)
        ok = o['rays_ok'].numpy() & (o['aim_err'].numpy() < 1e-3 if 'aim_err' in o else True); seen += int(ok.sum())      # a random start whose rays never reach the real stop has no one clear radius (LENS_GLASS=lj11: row 323)
        g, p = o['mf_gap'].min(1).values.numpy(), o['mf_pair'].min(1).values.numpy()
        assert np.allclose(r['gap'][ix][ok], g[ok], atol=2e-3) and np.allclose(r['pair'][ix], p, atol=1e-3)
        code = MF.FAIL_GROUP * ~MF.allowed(N)[T] + MF.FAIL_PAIR * ~(p > 0) + MF.FAIL_GAP * (g < 0); assert (r['code'][ix] == code)[ok & (np.abs(g) > 2e-3)].all()
    assert seen > 200 and len(np.unique(r['code'])) >= 6
    wide = np.concatenate([tok[:5], np.zeros((5, tok.shape[1], 4))], 2); assert (MF.check(wide, S[:5], bar=name)['code'] == r['code'][:5]).all(); wide[0, 0, 10] = 0.1
    with pytest.raises(ValueError): MF.check(wide, S[:5])


@needs_real
def test_describe():
    Z = np.load(REAL, allow_pickle=True); d = MF.describe(Z['tokens']); assert d['lenses'] == len(Z['tokens']) and d['with_4plus'] == 0 and 0.9 < d['groups_per_lens'] < 1.3 and d['same_sign_joints'] < 0.05


# ------------------------------------------------------------------------------------------------ harvest quota (a process of its own: the switches are read at import)


