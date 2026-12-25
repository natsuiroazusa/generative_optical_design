"""Round B bar lj18b (owner 2026-12-22): beams and chief rays aimed at the real stop, the real light as a fail, eased floors on wides."""
import os, numpy as np, torch, pytest
from lens import model as M, models, tokens as TK, criteria

REAL = os.path.join(os.path.dirname(__file__), '..', 'jobs', 'lookjob13', 'data', 'real13.npz')
needs_real = pytest.mark.skipif(not os.path.exists(REAL), reason='real-lens rebuilds not available (not distributed)')


def real(N, n=8, front=None):
    Z = np.load(REAL, allow_pickle=True); S = np.stack([Z['f'], Z['fno'], Z['hf'], np.full(len(Z['f']), 15.0), np.full(len(Z['f']), 1e9)], 1)
    X, G, T, ix = TK.from_tokens(Z['tokens'].astype(float))[N]; F = models.get(N)
    if front is not None: k = np.array([(F.TOPOS[t][1] == 0) == front for t in T]); X, G, T, ix = X[k], G[k], T[k], ix[k]
    return F, X[:n], G[:n], T[:n], S[ix][:n]


def test_bars():
    for s in ('f', 'rf', 'fa', 'rfa', 'fad', 'rfad', 'fadi', 'rfadi'):
        a = dict(M.BARS['lj18b' + s]); assert a.pop('aim') == dict(iters=4) and a.pop('real_light') is True and a.pop('wide_ease') == M.WIDE_EASE and a.pop('fine') == M.FINE and a == M.BARS['lj18' + s]
        assert not any(k in M.BARS['lj18' + s] or k in M.BARS['lj17' + s] for k in ('aim', 'real_light', 'wide_ease', 'fine'))


@needs_real
def test_aimed_rays_meet_the_stop_and_front_stop_is_unchanged():
    F, X, G, T, S = real(6, 8, front=False); F.set_bar('lj18bfadi'); o = F.evaluate(X, G, T, S, nray=64)
    assert float(o['aim_err'].max()) < 1e-8 and torch.isfinite(o['mtf_rl']).all() and (o['rl_light'][:, 0] - 1).abs().max() < 1e-12
    assert ((o['rl_light'] > 0) & (o['rl_light'] < 1.3)).all()
    F = models.get(5); ts = [t for t in range(F.NT) if F.TOPOS[t][1] == 0][:3]; T = np.repeat(ts, 4)   # stop in front: real stop = paraxial entrance pupil
    X, G, T = F.random_designs(np.random.default_rng(3), len(T), T); S = np.tile([90.0, 5.6, 13.5, 15.0, 1e9], (len(T), 1))
    F.set_bar('lj18fadi'); a = F.evaluate(X, G, T, S, nray=64); F.set_bar('lj18bfadi'); b = F.evaluate(X, G, T, S, nray=64); k = a['rays_ok'] & b['rays_ok']
    assert k.sum() >= 4 and torch.allclose(a['mtf'][k], b['mtf'][k], atol=1e-7) and torch.allclose(a['desc'][k, 5], b['desc'][k, 5], atol=1e-9)
    F.set_bar('old')


@needs_real
def test_eased_floors_and_real_light_in_the_verdict():
    F, X, G, T, S = real(6, 8, front=False); C = models.criteria(6); F.set_bar('lj18bfadi')
    o = F.evaluate(X, G, T, S, nray=64); fl = F.mtf_floors(o, C.FLOOR_STRICT); w = o['ease'] > 0
    base = F.mtf_floors({k: v for k, v in o.items() if k != 'ease'}, C.FLOOR_STRICT)
    assert torch.allclose(fl[:, 4:6], base[:, 4:6] * torch.where(w, 0.9, 1.0)[:, None]) and torch.allclose(fl[:, :2], base[:, :2])
    assert torch.allclose(F.mtf9_floors(o, C.FLOOR_STRICT), F.mtf9_floors({k: v for k, v in o.items() if k != 'ease'}, C.FLOOR_STRICT) * torch.where(w, float(np.interp(0.9, M.WIDE_EASE['x'], M.WIDE_EASE['k'])), 1.0)[:, None])
    _, acc = C._parts(o, C.FLOOR_LOOK, None, None, None); o2 = dict(o, mtf_rl=torch.zeros_like(o['mtf_rl'])); _, acc2 = C._parts(o2, C.FLOOR_LOOK, None, None, None)
    assert not acc2.any() and (acc2 <= acc).all()                                            # no light through: nothing passes
    i = 2; o3 = dict(o); o3['mtf'] = o['mtf'].clone(); o3['mtf'][:, 4, i] = 0.0; _, acc3 = C._parts(o3, C.FLOOR_LOOK, None, None, None)
    assert not acc3.any()                                                                    # 30 lp/mm alone at the corner fails a lens
    fm = F.mtf_floors(o, C.FLOOR_LOOK); pr, okf = F.fine_parts(o, '', fm, None, None, o['rays_ok']); v = o['mtf'][:, :6, i]
    v40 = o['mtf'][:, :6, 3]; r = o['rays_ok']
    assert torch.equal(okf[r], ((v >= M.FINE[0]['k'] * fm) & (v40 >= M.FINE[1]['k'] * fm)).all(1)[r]) and len(pr) == 2
    o4 = dict(o); o4['mtf'] = o['mtf'].clone(); o4['mtf'][:, 0, 3] = 0.0; _, acc4 = C._parts(o4, C.FLOOR_LOOK, None, None, None)
    assert not acc4.any()                                                                    # 40 lp/mm alone on axis fails a lens
    F.set_bar('old')


# ------------------------------------------------------------------------------------------------ 2026-12-22: all fields and colours traced side by side


def test_loops_without_the_default_device_mode_make_no_tensors_elsewhere():
    """rt.plain_calls switches torch.set_default_device off: a factory call inside would put its tensor on the CPU."""
    from lens import rt
    B, S, R = 3, 5, 7; old = torch.get_default_device(); torch.set_default_device('meta')
    try:
        c, t, n = torch.zeros(B, S), torch.ones(B, S), torch.ones(B, S, 3); q = rt.trace(c, t, n, torch.zeros(B, R, 3), torch.ones(B, R, 3), torch.zeros(R, dtype=torch.long), return_fail=True, clip=torch.ones(B, S), heights='rays')
        assert all(v.device.type == 'meta' for v in (*q, *rt.efl_bfl(c, t, n), rt.bfl_colours(c, t, n)))
    finally: torch.set_default_device(old)


def test_jacobian_from_the_kept_aim():
    """The polish starts the aiming of a Jacobian's variants where the lens's own stood before its last step: the lens itself comes
    out unchanged, and the derivatives are as close to central differences as with aiming from scratch."""
    Z = np.load(os.path.join(os.path.dirname(__file__), 'data', 'polish_starts.npz'))   # network drafts after the pre-opt
    F, C = models.get(6), models.criteria(6); X, G, T, S = Z['X6'], Z['G6'], Z['T6'], Z['S6']; X, G, S, T = torch.tensor(X[:3]), torch.tensor(G[:3]), torch.tensor(S[:3]), T[:3]; B, D = X.shape; F.set_bar('lj18befa'); ab = F.ABERR_ON; F.ABERR_ON = False
    res = lambda x, k, aim: C.resid2(x.reshape(-1, D), G.repeat(k, 1), np.tile(T, k), S.repeat(k, 1), C.FLOOR_STRICT, push=C.PUSH, aim=aim)[0]
    q = []; r = res(X, 1, q); q = q[0]; assert torch.equal(res(X, 1, q), r)
    def jac(rel, aim, central=False):
        h = rel * torch.clamp(X.abs(), min=1e-2); e = torch.eye(D)[:, None, :] * h.T[:, :, None]; a = q.repeat(D, 1, 1) if aim else None; p = res(X[None] + e, D, a).reshape(D, B, -1)
        return (p - res(X[None] - e, D, a).reshape(D, B, -1)) / 2 / h.T[:, :, None] if central else (p - r[None]) / h.T[:, :, None]
    J = jac(1e-6, False, True); s = J.abs().amax(0, keepdim=True).clamp(min=1e-3); cold, warm = (float(((jac(1e-7, a) - J).abs() / s).quantile(0.995)) for a in (False, True))
    F.ABERR_ON = ab; F.set_bar('old'); assert warm < max(2 * cold, 1e-3), (cold, warm)
