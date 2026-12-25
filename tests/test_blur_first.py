"""Real-ray blur stage for wide and fast starts (lens.preopt.blur_first, 2026-12-22)."""
import json, os, numpy as np, torch, pytest
from lens import models, preopt as PO, tokens as TK
from lens import api                      # after models: imported first, api sets LENS_GLASS=lj11 for every test file that follows

RAW = os.path.join(os.path.dirname(__file__), 'data', 'blur_raw.json')     # raw proposals of the lookjob17 net: 28 mm f/2, 9 and 10 elements
REAL = os.path.join(os.path.dirname(__file__), '..', 'jobs', 'lookjob13', 'data', 'real13.npz')
needs_real = pytest.mark.skipif(not os.path.exists(REAL), reason='real-lens rebuilds not available (not distributed)')
SHORT = dict(open_iters=6, iters=12, con=())


def raw(i=0):
    L = api.from_prescription(json.load(open(RAW))[i]); models.get(L.N).set_bar('lj18befa')
    return L.N, np.asarray(L.X)[None], np.asarray(L.G)[None], np.array([L.T]), np.asarray(L.S, float)[None]


def spot(N, X, G, T, S, w=1.0, q=None):
    M = models.get(N); cfg = PO.BLUR; X, G, S = torch.as_tensor(X), torch.as_tensor(G), torch.as_tensor(S); grp = PO._blur_groups(M, S, cfg)
    q = PO._blur_aim(M, X, G, int(T[0]), S, grp, cfg) if q is None else q
    return PO._blur_resid(M, X, G, int(T[0]), S, q, None, w, grp, cfg, keep=True)


@needs_real
def test_spot_matches_a_full_pupil_trace():
    """The half pupil (x >= 0, centroid by symmetry) gives the RMS spot of the whole pupil, on real lenses of the reference set."""
    Z = np.load(REAL, allow_pickle=True); S = np.stack([Z['f'], Z['fno'], Z['hf'], np.full(len(Z['f']), 15.0), np.full(len(Z['f']), 1e9)], 1)
    X, G, T, ix = TK.from_tokens(Z['tokens'].astype(float))[6]; M = models.get(6); M.set_bar('lj18befa'); S = S[ix]
    o = M.evaluate(X, G, T, S, mtf=False); k = np.flatnonzero(o['rays_ok'].cpu().numpy())[:3]; assert len(k)
    for i in k:
        x, g, t, s = X[i:i + 1], G[i:i + 1], T[i:i + 1], S[i:i + 1]; r = spot(6, x, g, t, s)[2]; cfg = PO.BLUR; X_, G_, S_ = torch.as_tensor(x), torch.as_tensor(g), torch.as_tensor(s); grp = PO._blur_groups(M, S_, cfg)
        full = [(f, torch.cat([a, -a], -1), torch.cat([b, b], -1), w) for f, a, b, w in grp]
        r2 = PO._blur_resid(M, X_, G_, int(t[0]), S_, PO._blur_aim(M, X_, G_, int(t[0]), S_, full, cfg), None, 1.0, full, cfg, keep=True)[2]
        assert torch.isfinite(r).all() and (r > 0).all() and torch.allclose(r, r2, rtol=1e-6)


def test_blur_stage_opens_a_raw_fast_wide():
    """A raw 28 mm f/2 proposal whose rays do not all pass: afterwards they do, on a small spot; layout and glasses stay, unused
    variables are canonical, and the start is far better than preopt's."""
    N, X, G, T, S = raw(); M = models.get(N); X1, info = PO.blur_first(N, X, G, T, S, SHORT); r0 = spot(N, X, G, T, S); r1 = spot(N, X1, G, T, S)
    assert X1.shape == X.shape and np.isfinite(X1).all() and np.allclose(X1, M.canon(X1, T)) and info['rms_um'].shape == (1, len(PO.BLUR['fields']))
    assert float((r1[0] ** 2).sum()) < 0.02 * float((r0[0] ** 2).sum()) and np.allclose(info['rms_um'], r1[2].cpu().numpy(), rtol=1e-3) and info['rms_um'].max() < 120
    XP = PO.preopt(N, X, G, T, S)[0]; assert info['rms_um'].mean() < 0.5 * float(spot(N, XP, G, T, S)[2].mean())
    models.get(N).set_bar('old')


def test_designs_of_a_batch_do_not_touch_each_other():
    """The same design beside two different neighbours (the batch size stays, so the rounding stays too)."""
    N, X, G, T, S = raw(); c = dict(open=(0.5,), open_iters=1, iters=1, con=()); r = []
    for k in (1.01, 0.9): r.append(PO.blur_first(N, np.concatenate([X, X * k]), np.repeat(G, 2, 0), np.repeat(T, 2), np.repeat(S, 2, 0), c)[0])
    assert np.allclose(r[0][0], r[1][0], rtol=1e-8, atol=1e-10) and not np.allclose(r[0][1], r[1][1], rtol=1e-3)
    models.get(N).set_bar('old')


def test_last_rounds_work_on_the_bars_own_targets():
    """The rounds with the polish's targets beside the blur: nearer to the bar than the blur alone, the bar in force is put back,
    and designs that are nowhere near do not enter the slow rounds."""
    N, X, G, T, S = raw(); M = models.get(N); C = models.criteria(N); bar = M.BAR; X1, _ = PO.blur_first(N, X, G, T, S, SHORT)
    X2, info = PO.blur_first(N, X, G, T, S, dict(SHORT, con=((4, 0.1, 64),), con_bar='lj18befa')); assert M.BAR is bar
    cost = lambda x: float((C._parts(M.evaluate(x, G, T, S, nray=64), C.FLOOR_STRICT, C.PUSH, None, None)[0] ** 2).sum()); assert cost(X2) < 0.9 * cost(X1)
    t = [torch.as_tensor(v) for v in (X, G, S)]; assert len(PO._blur_near(M, C, t[0], t[1], int(T[0]), t[2], (0.7, -0.3))) == 0       # the raw proposal
    models.get(N).set_bar('old')


def test_weight_limit_is_the_banks_own_number():
    """mass_residual() equals the bank's mass filter (65-point integral, same coefficients), and the soft
    limit adds a residual only above its start."""
    N, X, G, T, S = raw(); M = models.get(N); X1 = PO.blur_first(N, X, G, T, S, SHORT)[0]; o = M.evaluate(X1, G, T, S, nray=64, mtf=False); g = lambda k: o[k].cpu().numpy().astype(float)[0]; f = S[0, 0]
    from lens import glass as TG
    rho = json.load(open(os.path.join(os.path.dirname(TG.__file__), 'data', 'glass_density.json'))); sag = lambda c, r: c * r * r / (1 + np.sqrt(1 - np.clip((c * r) ** 2, 0, 1))); m = 0.0
    for e in range(N):
        c1, c2, t, h1, h2 = g('el_c1')[e] / f, g('el_c2')[e] / f, g('el_t')[e] * f, g('el_h1')[e] * f, g('el_h2')[e] * f; r = np.linspace(0, max(h1, h2), 65)
        m += rho[TG.CAT[int(G[0, e])]['name']] * np.trapezoid(2 * np.pi * r * np.clip(t - sag(c1, np.minimum(r, h1)) + sag(c2, np.minimum(r, h2)), 0, None), r) / 1000
    want = np.log(m) - (-4.624 + 0.782 * np.log(f) + 1.369 * np.log(f / S[0, 1]) + 0.610 * np.log(np.tan(np.deg2rad(S[0, 2]))) + 0.242 * N)
    got = float(PO.mass_residual(M._eval_topo(torch.as_tensor(X1), torch.as_tensor(G), int(T[0]), torch.as_tensor(S), mtf=False), torch.as_tensor(G), torch.as_tensor(S), N)[0]); assert abs(got - want) < 5e-3
    x, s = torch.as_tensor(X1), torch.as_tensor(S); grp = PO._blur_groups(M, s, PO.BLUR); q = PO._blur_aim(M, x, torch.as_tensor(G), int(T[0]), s, grp, PO.BLUR)
    cost = lambda start: float((PO._blur_resid(M, x, torch.as_tensor(G), int(T[0]), s, q, None, 1.0, grp, dict(PO.BLUR, heavy=(start, 3.0))) ** 2).sum())
    assert np.isclose(cost(got - 0.5) - cost(got + 0.1), (0.5 * 3.0) ** 2, rtol=1e-6)
    models.get(N).set_bar('old')


def test_batch_with_different_corner_beams():
    """lj19: long lenses get a larger corner beam; a batch of 90, 300 and 400 mm lenses gives each design the step it gets alone
    (one step: rounding grows over several, under every bar)."""
    N, X, G, T, _ = raw(); F = models.get(N); old = F.BAR_NAME; X, G, T = X.repeat(3, 0), G.repeat(3, 0), T.repeat(3, 0)
    S = np.array([[90., 5.6, 13.5, 25., 1000.], [300., 5.6, 4.12, 25., 1000.], [400., 4., 3.1, 25., 1000.]]); cfg = dict(open_iters=0, iters=1, con=())
    try:
        F.set_bar('lj19befadi'); a = PO.blur_first(N, X, G, T, S, cfg)[0]; b = np.concatenate([PO.blur_first(N, X[i:i + 1], G[i:i + 1], T[i:i + 1], S[i:i + 1], cfg)[0] for i in range(3)])
    finally: F.set_bar(old)
    assert np.allclose(a, b, rtol=1e-9, atol=1e-9)
