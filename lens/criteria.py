"""Criteria, residuals and the batched Levenberg-Marquardt polish for the free 6-element model (lookjob9; core5 with free6).
Same residual as lookcore3 (v3/v4: MTF floors incl. corner, distortion, lateral and axial colour, buildable, optional
look targets); the colour and distortion limits (and whether axial colour counts) come from the bar set in free6
(F.set_bar: 'old' = lookjob6-8 exactly, 'cal' = calibrated on patent lenses). Layout and glasses stay fixed while polishing."""
import numpy as np, torch
from lens import glass as TG, model as F, basepolish as LC
DEV = TG.DEV; FLOOR_STRICT, FLOOR_LOOK, COLOUR, level = LC.FLOOR_STRICT, LC.FLOOR_LOOK, LC.COLOUR, LC.level
LOOK_IDX, LOOK_NAMES, NL = LC.LOOK_IDX, LC.LOOK_NAMES, LC.NL
PUSH = dict(mtf=1.15, col=0.85, dist=0.85)     # polish-past-passing targets: MTF floors x1.15, colour and distortion limits x0.85
set_bar = F.set_bar
def limits(floor, push=None):
    """(MTF floor, lateral colour um, axial colour DOF or None, |distortion| fraction) of the current bar at this level."""
    B = F.BAR; lv = level(floor); p = push or dict(mtf=1.0, col=1.0, dist=1.0)
    ax = None if B['ax'] is None else B['ax'][lv] * p['col']
    return floor * p['mtf'], B['lat'][lv] * p['col'], ax, B['dist'][lv] * p['dist']
def _parts(o, floor, push, look, tol):
    rays = o['rays_ok']; M = o['margins']; fm, cl, ca, dl = limits(floor, push); cl0 = limits(floor)[1]
    if F.BAR.get('cells'):                                                             # lj17: per-lens limits by spec cell (wide, fast wide)
        fm = F.mtf_floors(o, fm); ls, ds = F.colour_dist_scale(o); cl = cl * ls[:, None]; dl = dl * ds
    ms = F.mtf_score(o); m = torch.where(rays[:, None], ms, torch.zeros_like(ms))
    lat = torch.where(rays[:, None], o['lat_colour_um'], torch.full_like(o['lat_colour_um'], 3 * cl0))
    dist = torch.where(rays, o['desc'][:, 5], torch.zeros_like(o['desc'][:, 5]))
    geo = torch.nan_to_num(torch.clamp(F.BAR['mpush'] - M, min=0) / 0.1, nan=10.0, posinf=10.0)   # old bar: mpush 0, as lookjob8
    if F.BAR.get('ax_um') is not None:                                                 # lookjob11: axial colour blur (um)
        lv = level(floor); p_ = push or dict(col=1.0); cu = F.BAR['ax_um'][lv] * p_.get('col', 1.0); cu0 = F.BAR['ax_um'][lv]
        au = torch.where(rays, o['axial_colour_um'], torch.full_like(o['axial_colour_um'], 3 * cu0))
        rax = torch.clamp(au - 0.9 * cu, min=0)[:, None] / (0.1 * cu); ax_ok = au <= cu
    elif ca is None: rax = torch.zeros_like(dist)[:, None]; ax_ok = torch.ones_like(o['valid'])
    else:
        ca0 = limits(floor)[2]; ax = torch.where(rays, o['axial_colour_dof'], torch.full_like(o['axial_colour_dof'], 3 * ca0))
        rax = torch.clamp(ax - 0.9 * ca, min=0)[:, None] / (0.1 * ca); ax_ok = ax <= ca
    parts = [torch.clamp(fm + 0.02 - m, min=0) / 0.05, (torch.clamp(dist.abs() - 0.8 * dl, min=0) / (0.2 * dl))[:, None], geo,
             torch.where(rays, torch.zeros_like(o['ray_fail']), 30.0 + o['ray_fail'] / 1e-3)[:, None],
             torch.clamp(lat - 0.9 * cl, min=0) / (0.1 * cl), rax]
    if F.BAR.get('track_soft') is not None: parts.append(torch.nan_to_num(o['track_excess'], nan=1.0, posinf=1.0)[:, None] / 0.5 * F.BAR.get('track_w', 1.0))   # lookjob10: soft, never a rule
    if F.BAR.get('steep_soft'):                                                       # lookjob11: slight cost on steep inner elements
        ss = F.BAR['steep_soft']; sv = o['steep_el'] if ss.get('ends') else o['steep_el'][:, 1:-1]
        parts.append(torch.nan_to_num(torch.clamp(sv - ss['start'], min=0) / (F.BAR['manuf']['steep'] - ss['start']), nan=1.0, posinf=1.0) * ss['w'])
    if F.BAR.get('tix_soft'):                                                         # lookjob16: thickness vs diameter, soft (form barrier)
        ts = F.BAR['tix_soft']; parts.append(torch.nan_to_num(torch.clamp(o['tix'] - ts['start'], min=0) / ts['scale'], nan=1.0, posinf=1.0)[:, None] * ts['w'])
        if ts.get('el_start') is not None: parts.append(torch.nan_to_num(torch.clamp(o['tix_el'] - ts['el_start'], min=0) / ts['scale'], nan=1.0, posinf=1.0) * ts['w'])
    if F.BAR.get('thick_soft'): parts.append(torch.clamp(o['thick_el'] - F.BAR['thick_soft'], min=0) / 0.05 * F.BAR['thick_w'])   # lookjob9: soft, never a rule
    if F.BAR.get('field9'):                                                          # lj17: the 0.9 field too (floors between 0.7 and corner)
        f9 = F.mtf9_floors(o, limits(floor, push)[0]); s9 = F.mtf9_score(o); m9 = torch.where(rays[:, None], s9, torch.zeros_like(s9))
        parts.append(torch.clamp(f9 + 0.02 - m9, min=0) / 0.05); ok9 = (m9 >= f9).all(1)
    else: ok9 = torch.ones_like(o['valid'])
    if F.BAR.get('dense'):                                                           # lookjob17 option: dense field points (floors interpolated in field)
        fd = F.dense_floors(o, limits(floor, push)[0]); sd = F.dense_score(o); md = torch.where(rays[:, None, None], torch.nan_to_num(sd, nan=0.0), torch.zeros_like(sd))
        parts.append((torch.clamp(fd + 0.02 - md, min=0) / 0.05).flatten(1)); ok9 = ok9 & (md >= fd).flatten(1).all(1)
    if F.BAR.get('mtf20'):                                                           # lj17: 20 lp/mm alone at 0.9 field and corner (t, s): no hiding in the weighted figure
        f20 = F.BAR['mtf20'][level(floor)] * (push or dict(mtf=1.0))['mtf']; s20 = F.mtf20_values(o); m20 = torch.where(rays[:, None], torch.nan_to_num(s20, nan=0.0), torch.zeros_like(s20))
        parts.append(torch.clamp(f20 + 0.02 - m20, min=0) / 0.05); ok9 = ok9 & (m20 >= f20).all(1)
    acc = o['valid'] & (m >= fm).all(1) & (dist.abs() < dl) & (lat <= cl).all(1) & ax_ok & ok9
    if F.BAR.get('tix_soft') and push is not None:                                    # lookjob16: polishing past passing is not done until the form is in
        ts = F.BAR['tix_soft']; acc = acc & (o['tix'] <= ts['start'])
        if ts.get('el_start') is not None: acc = acc & (o['tix_el'].max(1).values <= ts['el_start'])
    if look is not None:
        rl = torch.where(rays[:, None], (o['desc'][:, LOOK_IDX] - look) / tol, torch.full_like(look, 3.0)); parts.append(rl)
        acc = acc & (rl.abs().max(1).values < 1)
    return torch.nan_to_num(torch.cat(parts, 1), nan=1e3, posinf=1e3, neginf=1e3), acc
def resid2(X, G, T, S, floor, look=None, tol=None, push=None):
    """Residual towards the (pushed) targets, acceptance at the real criteria, acceptance at the pushed targets."""
    o = F.evaluate(X, G, T, S); r, acc = _parts(o, floor, None, look, tol)
    if push is None: return r, acc, acc
    rp, accp = _parts(o, floor, push, look, tol); return rp, acc, accp
def resid(X, G, T, S, floor, look=None, tol=None):
    r, acc, _ = resid2(X, G, T, S, floor, look, tol); return r, acc
def _polish_chunk(X, G, T, S, iters, floor, look, tol, push=None):
    """LM. With push: keeps improving a design after it passes, towards the pushed targets, and never takes a step
    that would make a passing design fail the real criteria. Stops a design when it meets the pushed targets."""
    B, D = X.shape; lam = torch.full((B,), 1e-2); r, acc, done = resid2(X, G, T, S, floor, look, tol, push); cost = (r ** 2).sum(1)
    for _ in range(iters):
        if bool(done.all()): break
        h = 1e-7 * torch.clamp(X.abs(), min=1e-2)
        Xp = X[None] + torch.eye(D)[:, None, :] * h.T[:, :, None]
        rp, _, _ = resid2(Xp.reshape(-1, D), G.repeat(D, 1), np.tile(T, D), S.repeat(D, 1), floor, None if look is None else look.repeat(D, 1), tol, push)
        J = ((rp.reshape(D, B, -1) - r[None]) / h.T[:, :, None]).permute(1, 2, 0)
        J = torch.nan_to_num(J, nan=0.0, posinf=0.0, neginf=0.0)
        A = J.transpose(1, 2) @ J; g = J.transpose(1, 2) @ r[..., None]
        dg = torch.clamp(torch.diagonal(A, dim1=1, dim2=2), min=1e-9)
        A = A + lam[:, None, None] * torch.diag_embed(dg) + 1e-12 * torch.eye(D)
        st, info = torch.linalg.solve_ex(A, -g); st = torch.where((info == 0)[:, None], st[..., 0], torch.zeros_like(X))
        lim = 0.2 * torch.clamp(X.abs(), min=0.02); st = torch.clamp(st, -lim, lim); Xn = X + st
        rn, an, dn = resid2(Xn, G, T, S, floor, look, tol, push); cn = (rn ** 2).sum(1)
        better = torch.isfinite(cn) & (cn < cost) & ~done & (an | ~acc)
        X = torch.where(better[:, None], Xn, X); r = torch.where(better[:, None], rn, r); acc = torch.where(better, an, acc); done = torch.where(better, dn, done)
        cost = torch.where(better, cn, cost); lam = torch.where(better, lam * 0.3, lam * 10)
    return X, acc
def polish(X, G, T, S, iters, floor, look=None, tol=None, chunk=None, push=None):
    """LM over many designs. Sorted by layout first so a chunk holds few layouts; results returned in input order.
    Unused variables of a layout have zero gradient and never move; canon() is applied at the end."""
    chunk = chunk or (2048 if DEV != 'cpu' else 128); T = np.asarray(T); order = np.argsort(T, kind='stable'); inv = np.argsort(order)
    X = TG.T(np.asarray(X)[order], TG.DT); G = TG.T(np.asarray(G)[order], torch.long); S = TG.T(np.asarray(S)[order], TG.DT); To = T[order]
    look = None if look is None else TG.T(np.asarray(look)[order], TG.DT); tol = None if tol is None else TG.T(tol, TG.DT)
    Xo, Ao = [], []; ab = F.ABERR_ON; F.ABERR_ON = False    # the aberration profile is a label only: skip it while polishing
    try:
        for i in range(0, len(X), chunk):
            sl = slice(i, i + chunk); x, a = _polish_chunk(X[sl].clone(), G[sl], To[sl], S[sl], iters, floor, None if look is None else look[sl], tol, push)
            Xo.append(x); Ao.append(a)
    finally: F.ABERR_ON = ab
    Xr = torch.cat(Xo).cpu().numpy()[inv]; return F.canon(Xr, T), torch.cat(Ao).cpu().numpy()[inv]
def verify(X, G, T, S, nray=1024, chunk=2048):
    """Re-check designs with the MTF from `nray` pupil rays per wavelength (lookjob9: every pass is confirmed this way).
    Returns (meets the good criteria, meets the look-level criteria or better), numpy bool arrays in input order."""
    X, G, S, T = np.asarray(X, float), np.asarray(G), np.asarray(S, float), np.asarray(T); n = len(T); g = np.zeros(n, bool); l = np.zeros(n, bool)
    order = np.argsort(T, kind='stable')
    for i in range(0, n, chunk):
        ix = order[i:i + chunk]; o = F.evaluate(X[ix], G[ix], T[ix], S[ix], nray=nray)
        _, a_s = _parts(o, FLOOR_STRICT, None, None, None); _, a_l = _parts(o, FLOOR_LOOK, None, None, None)
        g[ix] = a_s.cpu().numpy(); l[ix] = (a_l | a_s).cpu().numpy()
    return g, l
