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
    if 'track_excess' in o: parts.append(torch.nan_to_num(o['track_excess'], nan=1.0, posinf=1.0)[:, None] / 0.5 * F.BAR.get('track_w', 1.0))   # lookjob10: soft, never a rule
    if F.BAR.get('steep_soft'):                                                       # lookjob11: slight cost on steep inner elements
        ss = F.BAR['steep_soft']; sv = o['steep_el'] if ss.get('ends') else o['steep_el'][:, 1:-1]
        parts.append(torch.nan_to_num(torch.clamp(sv - ss['start'], min=0) / (F.BAR['manuf']['steep'] - ss['start']), nan=1.0, posinf=1.0) * ss['w'])
    if F.BAR.get('tix_soft'):                                                         # lookjob16: thickness vs diameter, soft (form barrier)
        ts = F.BAR['tix_soft']; parts.append(torch.nan_to_num(torch.clamp(o['tix'] - ts['start'], min=0) / ts['scale'], nan=1.0, posinf=1.0)[:, None] * ts['w'])
        if ts.get('el_start') is not None: parts.append(torch.nan_to_num(torch.clamp(o['tix_el'] - ts['el_start'], min=0) / ts['scale'], nan=1.0, posinf=1.0) * ts['w'])
    if F.BAR.get('mfg'): parts.append(F._MF.soft(o, F.BAR['mfg']))                    # manuf: near-touching gaps, cemented groups close to one sign only
    if F.BAR.get('el_cap'): parts.append(F.form_parts(o, F.BAR))                      # lj19: every element's thickness and the length, before they reach the limit (the margins are the rule)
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
    if F.BAR.get('fine') and 'mtf' in o:                                               # lj18b (owner 2026-12-22): fine detail alone, judged beams and real light
        fb_ = limits(floor, push)[0]; fm_ = fm; f9_ = F.mtf9_floors(o, fb_) if F.BAR.get('field9') else None; fd_ = F.dense_floors(o, fb_) if F.BAR.get('dense') else None
        for sfx in ('', '_rl') if (F.BAR.get('real_light') and 'mtf_rl' in o) else ('',):
            pr, okf = F.fine_parts(o, sfx, fm_, f9_, fd_, rays); parts += pr; ok9 = ok9 & okf
    if F.BAR.get('real_light') and 'mtf_rl' in o:                                     # lj18b: the light that really gets through meets the same floors
        orl = dict(o, mtf=o['mtf_rl']); orl.update({k: o[k + '_rl'] for k in ('mtf9', 'mtfd') if k + '_rl' in o}); fb = limits(floor, push)[0]
        nz = lambda v, r: torch.where(r, torch.nan_to_num(v, nan=0.0), torch.zeros_like(v))
        mr = nz(F.mtf_score(orl), rays[:, None]); parts.append(torch.clamp(fm + 0.02 - mr, min=0) / 0.05); ok9 = ok9 & (mr >= fm).all(1)
        if F.BAR.get('field9'):
            f9 = F.mtf9_floors(o, fb); m9 = nz(F.mtf9_score(orl), rays[:, None]); parts.append(torch.clamp(f9 + 0.02 - m9, min=0) / 0.05); ok9 = ok9 & (m9 >= f9).all(1)
        if F.BAR.get('dense'):
            fd = F.dense_floors(o, fb); md = nz(F.dense_score(orl), rays[:, None, None]); parts.append((torch.clamp(fd + 0.02 - md, min=0) / 0.05).flatten(1)); ok9 = ok9 & (md >= fd).flatten(1).all(1)
        if F.BAR.get('mtf20'):
            f20 = F.BAR['mtf20'][level(floor)] * (push or dict(mtf=1.0))['mtf']; m20 = nz(F.mtf20_values(orl), rays[:, None])
            parts.append(torch.clamp(f20 + 0.02 - m20, min=0) / 0.05); ok9 = ok9 & (m20 >= f20).all(1)
    acc = o['valid'] & (m >= fm).all(1) & (dist.abs() < dl) & (lat <= cl).all(1) & ax_ok & ok9
    if F.BAR.get('tix_soft') and push is not None:                                    # lookjob16: polishing past passing is not done until the form is in
        ts = F.BAR['tix_soft']; acc = acc & (o['tix'] <= ts['start'])
        if ts.get('el_start') is not None: acc = acc & (o['tix_el'].max(1).values <= ts['el_start'])
    if look is not None:
        rl = torch.where(rays[:, None], (o['desc'][:, LOOK_IDX] - look) / tol, torch.full_like(look, 3.0)); parts.append(rl)
        acc = acc & (rl.abs().max(1).values < 1)
    return torch.nan_to_num(torch.cat(parts, 1), nan=1e3, posinf=1e3, neginf=1e3), acc
def resid2(X, G, T, S, floor, look=None, tol=None, push=None, A=None, aim=None):
    """Residual towards the (pushed) targets, acceptance at the real criteria, acceptance at the pushed targets.
    A: round B aspheres (model.evaluate), or None. aim: None, or the ray aiming at the real stop: a tensor (B, 2, R) to start it
    from, or an empty list that receives such a tensor for these designs."""
    kw = {} if A is None else dict(A=A)
    if isinstance(aim, list): kw['keep_aim'] = True
    elif aim is not None: kw['aim0'] = aim
    o = F.evaluate(X, G, T, S, **kw); r, acc = _parts(o, floor, None, look, tol)
    if isinstance(aim, list): aim.append(o['aim_q'])
    if push is None: return r, acc, acc
    rp, accp = _parts(o, floor, push, look, tol)
    if S.shape[1] >= 6 and 'track_excess' in o: accp = accp & (torch.nan_to_num(o['track_excess'], nan=1.0) <= 1e-4)   # tune17: not done until the length target is met
    return rp, acc, accp
def resid(X, G, T, S, floor, look=None, tol=None):
    r, acc, _ = resid2(X, G, T, S, floor, look, tol); return r, acc
class _AsphVars:
    """Round B: the polish moves the aspheres of chosen surfaces too. Each design has K slots (surface columns of
    model.layout_asph's A, -1 = empty); a slot's two variables are the A4 and A6 departures at that surface's clear
    semi-aperture h (A4 h^4, A6 h^6, f units), so their steps are on the scale of the other lengths."""
    def __init__(self, A, slot, h):
        self.slot = slot.clone(); self.K = slot.shape[1]; self.A0 = A.clone(); self.NS = A.shape[1]
        hs = torch.gather(torch.cat([h, torch.ones(h.shape[0], 1)], 1), 1, torch.where(slot < 0, h.shape[1], slot))
        self.s4, self.s6 = torch.clamp(hs, min=1e-3) ** 4, torch.clamp(hs, min=1e-3) ** 6
    def pack(self, A):
        ix = torch.where(self.slot < 0, 0, self.slot); a = torch.gather(A, 1, ix[..., None].expand(-1, -1, 2))
        u = torch.stack([a[..., 0] * self.s4, a[..., 1] * self.s6], 2) * (self.slot >= 0)[..., None]; return u.reshape(len(A), -1)
    def unpack(self, U, i, rep=1):
        """A (len(i) x rep, NS, 2) for variables U of designs i, repeated variant by variant."""
        u = U.reshape(U.shape[0], self.K, 2); sl = self.slot[i].repeat(rep, 1); s4, s6 = self.s4[i].repeat(rep, 1), self.s6[i].repeat(rep, 1)
        A = torch.cat([self.A0[i].repeat(rep, 1, 1), torch.zeros(U.shape[0], 1, 2)], 1)
        ix = torch.where(sl < 0, self.NS, sl); val = torch.stack([u[..., 0] / s4, u[..., 1] / s6], 2)
        A = A.scatter(1, ix[..., None].expand(-1, -1, 2), val); return A[:, :self.NS]
AIM_WARM = True      # False: every variant of a Jacobian aims from scratch (tests)
def _polish_chunk(X, G, T, S, iters, floor, look, tol, push=None, av=None):
    """LM. With push: keeps improving a design after it passes, towards the pushed targets, and never takes a step
    that would make a passing design fail the real criteria. Stops a design when it meets the pushed targets.
    Only traces what it needs: finished designs are left out, and a design whose last step was rejected keeps its
    Jacobian (it has not moved). The steps are those of the plain loop (tests/test_polish_skip.py).
    Under a bar that aims at the real stop, the variants of a Jacobian start their aiming where the design's own aiming stood
    before its last step: the variants are 1e-7 away, so one step does what takes `iters` from scratch, and it was two thirds
    of all the tracing. The last step is the design's own, so a ray whose aiming does not settle gives no jump either.
    av (_AsphVars) or None: the asphere departures of its slots are polished with the design variables."""
    NX = X.shape[1]
    if av is not None: X = torch.cat([X, av.pack(av.A0)], 1)
    B, D = X.shape; T = np.asarray(T); every = torch.arange(B)
    WARM = bool(F.BAR.get('aim')) and AIM_WARM
    def res(x, i, k=1, aim=None):                                                                                # k variants of each design i, variant by variant
        Gr, Tr, Sr = G[i].repeat(k, 1), np.tile(T[i.cpu().numpy()], k), S[i].repeat(k, 1); lk = None if look is None else look[i].repeat(k, 1)
        if av is None: return resid2(x, Gr, Tr, Sr, floor, lk, tol, push, aim=aim)
        return resid2(x[:, :NX], Gr, Tr, Sr, floor, lk, tol, push, A=av.unpack(x[:, NX:], i, k), aim=aim)
    q = [] if WARM else None; lam = torch.full((B,), 1e-2); r, acc, done = res(X, every, aim=q); cost = (r ** 2).sum(1); AQ = q[0] if WARM else None      # AQ: aiming state of the current X
    J = torch.zeros(D, B, r.shape[1]); have = torch.zeros(B, dtype=torch.bool)                                   # have: J[:, i] belongs to the current X[i]
    for _ in range(iters):
        a = torch.nonzero(~done)[:, 0]
        if not len(a): break
        m = a[~have[a]]
        if len(m):
            h = 1e-7 * torch.clamp(X[m].abs(), min=1e-2)
            Xp = X[m][None] + torch.eye(D)[:, None, :] * h.T[:, :, None]
            rp, _, _ = res(Xp.reshape(-1, D), m, D, aim=AQ[m].repeat(D, 1, 1) if WARM else None)
            J[:, m] = torch.nan_to_num((rp.reshape(D, len(m), -1) - r[m][None]) / h.T[:, :, None], nan=0.0, posinf=0.0, neginf=0.0); have[m] = True
        Ja, Xa = J[:, a].permute(1, 2, 0), X[a]; A = Ja.transpose(1, 2) @ Ja; g = Ja.transpose(1, 2) @ r[a][..., None]
        dg = torch.clamp(torch.diagonal(A, dim1=1, dim2=2), min=1e-9)
        A = A + lam[a][:, None, None] * torch.diag_embed(dg) + 1e-12 * torch.eye(D)
        st, info = torch.linalg.solve_ex(A, -g); st = torch.where((info == 0)[:, None], st[..., 0], torch.zeros_like(Xa))
        lim = 0.2 * torch.clamp(Xa.abs(), min=0.02); st = torch.clamp(st, -lim, lim); Xn = Xa + st
        q = [] if WARM else None; rn, an, dn = res(Xn, a, aim=q); cn = (rn ** 2).sum(1)
        better = torch.isfinite(cn) & (cn < cost[a]) & (an | ~acc[a]); k = a[better]
        X[k], r[k], acc[k], done[k], cost[k] = Xn[better], rn[better], an[better], dn[better], cn[better]; have[k] = False
        if WARM: AQ[k] = q[0][better]
        lam[a] = torch.where(better, lam[a] * 0.3, lam[a] * 10)
    if av is not None: return X[:, :NX], acc, av.unpack(X[:, NX:], every)
    return X, acc
def lenses_per_chunk():
    """Lenses polished together: 2,048 on a GPU (128 on the CPU) at lj9's 128 rays and four fields, fewer in proportion under bars
    with more rays or fields, so the memory stays the same (about 31 GB with 14 elements and lj18b's two sets of beams)."""
    b = F.BAR; rays = b.get('nray', 64) * (3 + bool(b.get('field9')) + len(b.get('dense', ()))); return max(8, int((2048 if DEV != 'cpu' else 128) * min(1.0, 512 / rays)))
def polish(X, G, T, S, iters, floor, look=None, tol=None, chunk=None, push=None, A=None, slot=None):
    """LM over many designs. Sorted by layout first so a chunk holds few layouts; results returned in input order.
    Unused variables of a layout have zero gradient and never move; canon() is applied at the end.
    Round B: A (B, 2N, 2) aspheres held during the polish; with slot (B, K) surface columns (-1 = none) those surfaces'
    A4 / A6 are polished too, and the result is (X, acc, A)."""
    if A is not None or slot is not None: return _polish_asph(X, G, T, S, iters, floor, look, tol, chunk, push, A, slot)
    chunk = chunk or lenses_per_chunk(); T = np.asarray(T); order = np.argsort(T, kind='stable'); inv = np.argsort(order)
    X = TG.T(np.asarray(X)[order], TG.DT); G = TG.T(np.asarray(G)[order], torch.long); S = TG.T(np.asarray(S)[order], TG.DT); To = T[order]
    look = None if look is None else TG.T(np.asarray(look)[order], TG.DT); tol = None if tol is None else TG.T(tol, TG.DT)
    Xo, Ao = [], []; ab = F.ABERR_ON; F.ABERR_ON = False    # the aberration profile is a label only: skip it while polishing
    try:
        for i in range(0, len(X), chunk):
            sl = slice(i, i + chunk); x, a = _polish_chunk(X[sl].clone(), G[sl], To[sl], S[sl], iters, floor, None if look is None else look[sl], tol, push)
            Xo.append(x); Ao.append(a)
    finally: F.ABERR_ON = ab
    Xr = torch.cat(Xo).cpu().numpy()[inv]; return F.canon(Xr, T), torch.cat(Ao).cpu().numpy()[inv]
def _polish_asph(X, G, T, S, iters, floor, look, tol, chunk, push, A, slot):
    chunk = chunk or lenses_per_chunk(); T = np.asarray(T); B = len(T); order = np.argsort(T, kind='stable'); inv = np.argsort(order)
    A = np.zeros((B, 2 * F.N, 2)) if A is None else np.asarray(A, float)
    slot = np.full((B, 1), -1) if slot is None else np.asarray(slot, int)
    X = TG.T(np.asarray(X)[order], TG.DT); G = TG.T(np.asarray(G)[order], torch.long); S = TG.T(np.asarray(S)[order], TG.DT); To = T[order]
    At = TG.T(A[order], TG.DT); Sl = TG.T(slot[order], torch.long)
    look = None if look is None else TG.T(np.asarray(look)[order], TG.DT); tol = None if tol is None else TG.T(tol, TG.DT)
    Xo, Ao, Aso = [], [], []; ab = F.ABERR_ON; F.ABERR_ON = False
    try:
        for i in range(0, len(X), chunk):
            sl = slice(i, i + chunk); o = F.evaluate(X[sl], G[sl], To[sl], S[sl], A=At[sl], mtf=False)
            h = torch.stack([o['el_h1'], o['el_h2']], 2).reshape(len(To[sl]), -1)          # clear semi-aperture per surface column (f units)
            av = _AsphVars(At[sl], Sl[sl], h)
            x, a, an = _polish_chunk(X[sl].clone(), G[sl], To[sl], S[sl], iters, floor, None if look is None else look[sl], tol, push, av)
            Xo.append(x); Ao.append(a); Aso.append(an)
    finally: F.ABERR_ON = ab
    Xr = torch.cat(Xo).cpu().numpy()[inv]; Ar = torch.cat(Aso).cpu().numpy()[inv]
    return F.canon(Xr, T), torch.cat(Ao).cpu().numpy()[inv], canon_asph(Ar, T)
def canon_asph(A, T):
    """Aspheres on a cemented joint live on the back of the element in front (front of the next = 0)."""
    A = np.array(A, float); T = np.asarray(T)
    for t in np.unique(T):
        cem, _ = F.TOPOS[t]; i = T == t
        for e in range(F.N - 1):
            if cem[e]: A[i, F.C_(e + 1, 0)] = 0.0
    return A
def verify(X, G, T, S, nray=1024, chunk=2048, A=None):
    """Re-check designs with the MTF from `nray` pupil rays per wavelength (lookjob9: every pass is confirmed this way).
    Returns (meets the good criteria, meets the look-level criteria or better), numpy bool arrays in input order."""
    X, G, S, T = np.asarray(X, float), np.asarray(G), np.asarray(S, float), np.asarray(T); n = len(T); g = np.zeros(n, bool); l = np.zeros(n, bool)
    order = np.argsort(T, kind='stable')
    for i in range(0, n, chunk):
        ix = order[i:i + chunk]; o = F.evaluate(X[ix], G[ix], T[ix], S[ix], nray=nray) if A is None else F.evaluate(X[ix], G[ix], T[ix], S[ix], nray=nray, A=np.asarray(A)[ix])
        _, a_s = _parts(o, FLOOR_STRICT, None, None, None); _, a_l = _parts(o, FLOOR_LOOK, None, None, None)
        g[ix] = a_s.cpu().numpy(); l[ix] = (a_l | a_s).cpu().numpy()
    return g, l
