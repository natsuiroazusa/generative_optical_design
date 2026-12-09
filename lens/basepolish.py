"""v2 shared pieces: residuals and Levenberg-Marquardt polish, all in PyTorch on TESSAR_DEVICE (GPU on the VM).
The finite-difference Jacobian traces all perturbed copies of all designs in one batch. polish_np = the earlier CPU
algorithm (numpy), kept only to check that the torch version agrees."""
import os, numpy as np, torch
from lens import glass as TG
DEV = TG.DEV
NAMES = [g['name'] for g in TG.CAT]
CLASSIC = [NAMES.index(n) for n in ('N-SK16', 'N-F2', 'LLF1', 'N-SK16')]
CROWN = [i for i, g in enumerate(TG.CAT) if g['vd'] > 50]; FLINT = [i for i, g in enumerate(TG.CAT) if g['vd'] < 45]
FLOOR_STRICT = torch.tensor([0.5, 0.5, 0.3, 0.3, 0.15, 0.15]); FLOOR_LOOK = torch.tensor([0.3, 0.3, 0.15, 0.15, 0.05, 0.05])   # MTF axis T,S / 0.7 T,S / corner T,S
# colour criteria per level (full-frame equivalent): lateral colour (um) at 0.7 field and corner; axial colour (x total depth of focus)
COLOUR = {'strict': dict(lat=6.0, ax=1.0), 'look': dict(lat=12.0, ax=2.0)}
def level(floor): return 'strict' if float(floor[0]) >= 0.5 else 'look'
LOOK_IDX = [0, 3, 4]; LOOK_NAMES = ['SA_rim', 'z_tan', 'z_sag']; NL = 3
POOL = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'start_pool.npy'))
def nvar(variant): return TG.VARIANTS[variant]['nvar']
def resid(X, G, S, variant, floor, look=None, tol=None):
    """Residual vector per design. Designs whose rays fail get a well-defined residual: the optical parts are fixed
    constants (as if MTF were 0, look 3 tolerances off) and one extra component measures how far the failed rays were
    from passing, so it is smooth, identical on CPU and GPU, and larger than any valid design's cost."""
    o = TG.evaluate(X, G, S, variant); rays = o['rays_ok']; M = o['margins']; v = o['valid']; cc = COLOUR[level(floor)]
    m = torch.where(rays[:, None], o['mtf'][:, :6, 1], torch.zeros_like(o['mtf'][:, :6, 1]))
    lat = torch.where(rays[:, None], o['lat_colour_um'], torch.full_like(o['lat_colour_um'], 3 * cc['lat']))
    ax = torch.where(rays, o['axial_colour_dof'], torch.full_like(o['axial_colour_dof'], 3 * cc['ax']))
    dist = torch.where(rays, o['desc'][:, 5], torch.zeros_like(o['desc'][:, 5]))
    geo = torch.nan_to_num(torch.clamp(-M, min=0) / 0.1, nan=10.0, posinf=10.0)
    parts = [torch.clamp(floor + 0.02 - m, min=0) / 0.05, torch.clamp(dist.abs() - 0.008, min=0)[:, None] / 0.002, geo,
             torch.where(rays, torch.zeros_like(o['ray_fail']), 30.0 + o['ray_fail'] / 1e-3)[:, None],
             torch.clamp(lat - 0.9 * cc['lat'], min=0) / (0.1 * cc['lat']), torch.clamp(ax - 0.9 * cc['ax'], min=0)[:, None] / (0.1 * cc['ax'])]
    acc = v & (m >= floor).all(1) & (dist.abs() < 0.01) & (lat <= cc['lat']).all(1) & (ax <= cc['ax'])
    if look is not None:
        rl = torch.where(rays[:, None], (o['desc'][:, LOOK_IDX] - look) / tol, torch.full_like(look, 3.0)); parts.append(rl)
        acc = acc & (rl.abs().max(1).values < 1)
    r = torch.cat(parts, 1)
    return r, acc
def _polish_chunk(X, G, S, variant, iters, floor, look, tol):
    B, D = X.shape; lam = torch.full((B,), 1e-2); r, acc = resid(X, G, S, variant, floor, look, tol); cost = (r ** 2).sum(1)
    for _ in range(iters):
        if bool(acc.all()): break
        h = 1e-7 * torch.clamp(X.abs(), min=1e-2)                                         # (B, D)
        Xp = X[None] + torch.eye(D)[:, None, :] * h.T[:, :, None]                       # (D, B, D): copy j perturbs variable j
        rp, _ = resid(Xp.reshape(-1, D), G.repeat(D, 1), S.repeat(D, 1), variant, floor,
                      None if look is None else look.repeat(D, 1), tol)
        J = ((rp.reshape(D, B, -1) - r[None]) / h.T[:, :, None]).permute(1, 2, 0)       # (B, m, D)
        J = torch.nan_to_num(J, nan=0.0, posinf=0.0, neginf=0.0)
        A = J.transpose(1, 2) @ J; g = J.transpose(1, 2) @ r[..., None]
        dg = torch.clamp(torch.diagonal(A, dim1=1, dim2=2), min=1e-9)
        A = A + lam[:, None, None] * torch.diag_embed(dg) + 1e-12 * torch.eye(D)
        st, info = torch.linalg.solve_ex(A, -g); st = torch.where((info == 0)[:, None], st[..., 0], torch.zeros_like(X))
        lim = 0.2 * torch.clamp(X.abs(), min=0.02); st = torch.clamp(st, -lim, lim)
        Xn = X + st
        if D == 15: Xn[:, 14] = torch.clamp(Xn[:, 14], min=0.0)                        # air gap C3-C4 >= 0
        rn, an = resid(Xn, G, S, variant, floor, look, tol); cn = (rn ** 2).sum(1)
        better = torch.isfinite(cn) & (cn < cost) & ~acc
        X = torch.where(better[:, None], Xn, X); r = torch.where(better[:, None], rn, r); acc = torch.where(better, an, acc)
        cost = torch.where(better, cn, cost); lam = torch.where(better, lam * 0.3, lam * 10)
    return X, acc
def polish(X, G, S, variant, iters, floor, look=None, tol=None, chunk=None):
    """Torch LM over many designs, in chunks (default: 2048 on GPU, 128 on CPU). Accepts numpy or tensors; returns numpy."""
    chunk = chunk or (2048 if DEV != 'cpu' else 128)
    X = TG.T(X, TG.DT); G = TG.T(G, torch.long); S = TG.T(S, TG.DT)
    look = None if look is None else TG.T(look, TG.DT); tol = None if tol is None else TG.T(tol, TG.DT)
    Xo, Ao = [], []
    for i in range(0, len(X), chunk):
        sl = slice(i, i + chunk); x, a = _polish_chunk(X[sl].clone(), G[sl], S[sl], variant, iters, floor, None if look is None else look[sl], tol)
        Xo.append(x); Ao.append(a)
    return torch.cat(Xo).cpu().numpy(), torch.cat(Ao).cpu().numpy()
def polish_np(X, G, S, variant, iters, floor):
    """Reference: the earlier numpy algorithm on top of tessar_gen3 (CPU only, for the equivalence check)."""
    D = X.shape[1]; fl = floor.cpu().numpy()
    def res(X):
        r, a = resid(X, G, S, variant, floor); return r.cpu().numpy(), a.cpu().numpy()
    X = np.array(X, float); lam = np.full(len(X), 1e-2); r, acc = res(X); cost = (r ** 2).sum(1)
    for _ in range(iters):
        if acc.all(): break
        h = 1e-7 * np.maximum(np.abs(X), 1e-2); J = np.zeros(r.shape + (D,))
        for j in range(D):
            Xp = X.copy(); Xp[:, j] += h[:, j]; J[:, :, j] = (res(Xp)[0] - r) / h[:, j][:, None]
        J[~np.isfinite(J)] = 0; A = J.transpose(0, 2, 1) @ J; g = J.transpose(0, 2, 1) @ r[..., None]
        A = A + lam[:, None, None] * (np.eye(D) * np.maximum(np.diagonal(A, axis1=1, axis2=2), 1e-9)[:, None, :] + 1e-12 * np.eye(D))
        st = -np.linalg.solve(A, g)[..., 0]; st = np.clip(st, -0.2 * np.maximum(np.abs(X), 0.02), 0.2 * np.maximum(np.abs(X), 0.02))
        Xn = X + st; rn, an = res(Xn); cn = (rn ** 2).sum(1); better = np.isfinite(cn) & (cn < cost) & ~acc
        X[better], r[better], acc[better], cost[better] = Xn[better], rn[better], an[better], cn[better]; lam = np.where(better, lam * 0.3, lam * 10)
    return X, acc
def random_glasses(rng, n):
    G = np.stack([rng.choice(CROWN, n), rng.choice(FLINT, n), rng.choice(FLINT, n), rng.choice(CROWN, n)], 1)
    k = rng.random(n); cl = (k >= 0.5) & (k < 0.75); G[cl] = CLASSIC; sw = np.flatnonzero(cl)
    G[sw, rng.integers(0, 4, len(sw))] = rng.integers(0, TG.NG, len(sw)); anyg = k >= 0.75; G[anyg] = rng.integers(0, TG.NG, (anyg.sum(), 4))
    return G
def random_starts(rng, n, variant):
    X = POOL[rng.choice(len(POOL), n)]
    if variant == 'airspaced':                                                        # half start cemented, half with a gap
        gap = np.where(rng.random(n) < 0.5, 0.0, rng.uniform(0.002, 0.04, n)); X = np.concatenate([X, gap[:, None]], 1)
    return X, random_glasses(rng, n)
