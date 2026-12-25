"""The polish loop traces only what it needs (finished designs and unchanged Jacobians are skipped); its steps are those of the plain loop."""
import os, numpy as np, torch, pytest
from lens import glass as TG, models

Z = np.load(os.path.join(os.path.dirname(__file__), 'data', 'polish_starts.npz'))      # network drafts after the pre-opt: some finish early, all have rejected steps
ITERS = 12


def _plain(C, X, G, T, S, iters, floor, look, tol, push=None):
    """The loop as it was up to tune17 de1a7e7: every design is traced in every iteration."""
    B, D = X.shape; lam = torch.full((B,), 1e-2); r, acc, done = C.resid2(X, G, T, S, floor, look, tol, push); cost = (r ** 2).sum(1)
    for _ in range(iters):
        if bool(done.all()): break
        h = 1e-7 * torch.clamp(X.abs(), min=1e-2)
        Xp = X[None] + torch.eye(D)[:, None, :] * h.T[:, :, None]
        rp, _, _ = C.resid2(Xp.reshape(-1, D), G.repeat(D, 1), np.tile(T, D), S.repeat(D, 1), floor, None if look is None else look.repeat(D, 1), tol, push)
        J = ((rp.reshape(D, B, -1) - r[None]) / h.T[:, :, None]).permute(1, 2, 0)
        J = torch.nan_to_num(J, nan=0.0, posinf=0.0, neginf=0.0)
        A = J.transpose(1, 2) @ J; g = J.transpose(1, 2) @ r[..., None]
        dg = torch.clamp(torch.diagonal(A, dim1=1, dim2=2), min=1e-9)
        A = A + lam[:, None, None] * torch.diag_embed(dg) + 1e-12 * torch.eye(D)
        st, info = torch.linalg.solve_ex(A, -g); st = torch.where((info == 0)[:, None], st[..., 0], torch.zeros_like(X))
        lim = 0.2 * torch.clamp(X.abs(), min=0.02); st = torch.clamp(st, -lim, lim); Xn = X + st
        rn, an, dn = C.resid2(Xn, G, T, S, floor, look, tol, push); cn = (rn ** 2).sum(1)
        better = torch.isfinite(cn) & (cn < cost) & ~done & (an | ~acc)
        X = torch.where(better[:, None], Xn, X); r = torch.where(better[:, None], rn, r); acc = torch.where(better, an, acc); done = torch.where(better, dn, done)
        cost = torch.where(better, cn, cost); lam = torch.where(better, lam * 0.3, lam * 10)
    return X, acc


def _run(N, loop, rows):
    """(X, acc, designs traced) of one polish loop over the starts `rows` in one batch."""
    F, C = models.get(N), models.criteria(N); bar, ab, ev = F.BAR_NAME, F.ABERR_ON, C.F.evaluate; n = [0]
    def count(X, *a, **k): n[0] += len(X); return ev(X, *a, **k)
    X, S = (TG.T(Z[f'{k}{N}'][rows], TG.DT) for k in 'XS'); G = TG.T(Z[f'G{N}'][rows], torch.long); T = Z[f'T{N}'][rows]
    F.set_bar('lj17fa'); F.ABERR_ON = False; C.F.evaluate = count
    try: x, a = loop(C)(X.clone(), G, T, S, ITERS, C.FLOOR_STRICT, None, None, C.PUSH)
    finally: C.F.evaluate = ev; F.ABERR_ON = ab; F.set_bar(bar)
    return x.cpu().numpy(), a.cpu().numpy(), n[0]


NEW = lambda C: C._polish_chunk
OLD = lambda C: lambda *a: _plain(C, *a)


@pytest.mark.parametrize('N,i', [(N, i) for N in (5, 6) for i in range(len(Z[f'T{N}']))])
def test_same_steps(N, i):
    """Design by design the result is the same to the last bit, for fewer traced designs."""
    x0, a0, n0 = _run(N, OLD, [i]); x1, a1, n1 = _run(N, NEW, [i])
    assert np.array_equal(x0, x1) and np.array_equal(a0, a1) and n1 <= n0


def test_batch():
    """The same in one batch, where finished designs drop out while others go on: a third of the traced designs. Batched
    linear algebra rounds differently for different batch sizes (the plain loop itself gives a design other last bits in a
    batch than alone), and accepted / rejected steps can carry that on: equal to round-off, not to the last bit."""
    rows = np.arange(len(Z['T6'])); x0, a0, n0 = _run(6, OLD, rows); x1, a1, n1 = _run(6, NEW, rows)
    assert np.allclose(x0, x1, rtol=0, atol=1e-4) and np.array_equal(a0, a1) and n1 < 0.5 * n0
