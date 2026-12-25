"""lens.tol3d: with zero tolerances the bar's own MTF figures; poses, tilts and aspheres of the 3D tracer against exact cases."""
import os, numpy as np, torch, pytest
from lens import models, tokens as TK, tol3d as T3, glass as TG

REAL = os.path.join(os.path.dirname(__file__), '..', 'jobs', 'lookjob13', 'data', 'real13.npz')
needs_real = pytest.mark.skipif(not os.path.exists(REAL), reason='real-lens rebuilds not available (not distributed)')


def real(N, n):
    Z = np.load(REAL, allow_pickle=True); S = np.stack([Z['f'], Z['fno'], Z['hf'], np.full(len(Z['f']), 15.0), np.full(len(Z['f']), 1e9)], 1)
    X, G, T, ix = TK.from_tokens(Z['tokens'].astype(float))[N]; return X[:n], G[:n], T[:n], S[ix][:n]


@pytest.fixture
def F6():
    F = models.get(6); old = F.BAR_NAME; F.set_bar('lj18fa'); yield F; F.set_bar(old)


def test_parts():
    assert T3.parts_of((1, 0, 0, 1, 1), [False, False, False, False, False, True, False, False, False, False]) == [(0, 2), (3, 4), (6, 9)]
    assert T3.parts_of((0,), [True, False, False, False, False]) == [(1, 2), (3, 4)]


@needs_real
def test_zero_tolerance_is_the_bar(F6):
    X, G, T, S = real(6, 12); o = F6.evaluate(X, G, T, S, nray=96); r = T3.measure(6, X, G, T, S, trials=2, tol=dict.fromkeys(T3.TOL, 0.0), nray=96); ok = o['rays_ok'].numpy(); assert ok.sum() >= 8
    assert np.allclose(r['fig0'][ok], F6.mtf_score(o).numpy()[ok], atol=1e-9) and np.abs(r['drop'][ok]).max() < 1e-9 and np.allclose(r['headroom0'][ok], r['headroom_med'][ok])


@needs_real
def test_errors_cost_contrast_and_rows_keep_their_draws(F6):
    X, G, T, S = real(6, 8); a = T3.measure(6, X, G, T, S, trials=12, nray=48); b = T3.measure(6, X[3:5], G[3:5], T[3:5], S[3:5], trials=12, nray=48, rows=[3, 4]); c = T3.measure(6, X, G, T, S, trials=12, nray=48, tol={k: 3 * v for k, v in T3.TOL.items()})
    assert np.allclose(a['drop'][3:5], b['drop']) and a['drop'].mean() > 0 and c['drop'].mean() > 2 * a['drop'].mean() and (a['headroom_p10'] <= a['headroom_med']).all()


def _rays(Q=40, seed=0):
    g = np.random.default_rng(seed); P = torch.as_tensor(np.concatenate([g.uniform(-.2, .2, (1, 1, Q, 2)), np.full((1, 1, Q, 1), -1.0)], -1)); D = torch.as_tensor(np.concatenate([g.uniform(-.1, .1, (1, 1, Q, 2)), np.ones((1, 1, Q, 1))], -1)); return P, D / D.norm(dim=-1, keepdim=True)


def test_sphere_turned_about_its_centre_is_the_same_sphere():
    c = torch.tensor([[1.25]], dtype=torch.float64); n = torch.full((1, 1, 1, 3), 1.6, dtype=torch.float64); P, D = _rays(); Q = T3.rot(torch.tensor([[0.02]], dtype=torch.float64), torch.tensor([[-0.03]], dtype=torch.float64)); C = torch.tensor([0, 0, 0.8], dtype=torch.float64)
    a = T3.trace(c, torch.zeros(1, 1, 1, 3), torch.eye(3).expand(1, 1, 1, 3, 3), n, P, D, 0); b = T3.trace(c, (C - (Q[0, 0] @ C)).reshape(1, 1, 1, 3), Q[:, :, None], n, P, D, 0)
    assert torch.allclose(a[0], b[0], atol=1e-12) and torch.allclose(a[1], b[1], atol=1e-12)
    assert torch.allclose(Q @ Q.transpose(-1, -2), torch.eye(3), atol=1e-14) and float(torch.linalg.det(Q)) == pytest.approx(1)


@needs_real
def test_rigid_move_of_the_whole_lens(F6):
    X, G, T, S = real(6, 1); curv, thick, n, stop, _ = F6.build(TG.T(X, TG.DT), TG.T(G, torch.long), int(T[0])); Sx = curv.shape[1]; z = torch.cat([torch.zeros(1, 1), torch.cumsum(thick[:, :-1], 1)], 1); pos = torch.stack([0 * z, 0 * z, z], -1)[:, None]; R = torch.eye(3).expand(1, 1, Sx, 3, 3); nn = n[:, None]
    P, D = _rays(); P = P * torch.tensor([.3, .3, 1.0]); a = T3.trace(curv, pos, R, nn, P, D, 0); Q = T3.rot(torch.tensor([[0.01]]), torch.tensor([[0.02]])).to(TG.DT); d = torch.tensor([0.01, -0.02, 0.005], dtype=TG.DT); mv = lambda v: (Q[:, :, None] @ v[..., None])[..., 0]
    b = T3.trace(curv, mv(pos) + d, Q[:, :, None] @ R, nn, mv(P) + d, mv(D), 0); assert a[2].any() and (a[2] == b[2]).all() and torch.allclose(mv(a[0])[a[2]] + d, b[0][a[2]], atol=1e-10) and torch.allclose(mv(a[1])[a[2]], b[1][a[2]], atol=1e-10)


def test_asphere_hits_its_surface_and_refracts():
    c, a4, a6 = 1.1, -0.8, 1.7; P, D = _rays(); n = torch.full((1, 1, 1, 3), 1.7, dtype=torch.float64); H, E, ok = T3.trace(torch.tensor([[c]]).to(TG.DT), torch.zeros(1, 1, 1, 3), torch.eye(3).expand(1, 1, 1, 3, 3), n, P, D, 0, asph=torch.tensor([[[a4, a6]]]).to(TG.DT))
    r2 = H[..., 0] ** 2 + H[..., 1] ** 2; q = torch.sqrt(1 - c * c * r2); assert ok.all() and torch.allclose(H[..., 2], c * r2 / (1 + q) + a4 * r2 ** 2 + a6 * r2 ** 3, atol=1e-12)
    g = c / q + 4 * a4 * r2 + 6 * a6 * r2 ** 2; N = torch.stack([-g * H[..., 0], -g * H[..., 1], torch.ones_like(g)], -1); N = N / N.norm(dim=-1, keepdim=True)
    assert torch.allclose(torch.linalg.cross(D, N), 1.7 * torch.linalg.cross(E, N), atol=1e-12)                 # Snell, as vectors
