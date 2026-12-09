"""Lens sections with real meridional rays, prescriptions and MTF-vs-frequency curves for the free N-element models
(free5c / free6). Uses the models' own builder and the same ray equations as rt.trace, recording every intercept."""
import numpy as np, torch
from lens import glass as TG
FIELD_COLOURS = {0.0: '#08306b', 0.7: '#4a7fb5', 1.0: '#9ecae1'}     # on axis, 0.7 field, corner (ordinal blue ramp)

def built(F, X, G, t, S):
    """curv (1/mm), thick (mm, last = back focus), n (S,3: d, F, C), stop index, zep (mm), for one design."""
    Xt = TG.T(np.asarray(X, float)[None], torch.float64); Gt = TG.T(np.asarray(G)[None], torch.long)
    curv, thick, n, stop, f0 = F.build(Xt, Gt, int(t)); zep = F.entrance_pupil(curv, thick, n, stop)
    fmm = float(S[0]); return curv[0].numpy() / fmm, thick[0].numpy() * fmm, n[0].numpy(), stop, float(zep[0]) * fmm

def trace_paths(curv, thick, n, zep, fno, half_field_deg, frac, py, f_mm, z0, w=0):
    """Meridional real rays (y-z plane, mm) from z0 (mm, before surface 1) to the image plane, launched as in
    tessar_gen3.launch: through the entrance pupil (radius f/2N at zep) at frac x the half field.
    Returns a list of (k, 2) arrays of (y, z) points (None for a ray that fails) and the max |y| per surface."""
    paths = []; S = len(curv); Hs = np.zeros(S); epr = f_mm / (2 * fno)
    th = np.deg2rad(half_field_deg * frac); D0 = np.array([np.sin(th), np.cos(th)])
    for p in py:
        P = np.array([p * epr + np.tan(th) * (z0 - zep), z0]); D = D0.copy(); z = 0.0; nb = 1.0; pts = [P.copy()]; ok = True
        for s in range(S):
            c = curv[s]; na = n[s, w]; Pz = P[1] - z
            b_ = D[1] - c * (P[0] * D[0] + Pz * D[1]); cc = c * (P[0] ** 2 + Pz ** 2) - 2 * Pz; disc = b_ * b_ - c * cc
            if disc < 0: ok = False; break
            tt = cc / (b_ + np.sqrt(disc)); P = P + tt * D; pts.append(P.copy()); Hs[s] = max(Hs[s], abs(P[0]))
            N_ = np.array([-c * P[0], 1 - c * (P[1] - z)]); N_ /= np.linalg.norm(N_)
            ci = N_ @ D; mu = nb / na; k = 1 - mu * mu * (1 - ci * ci)
            if k < 0: ok = False; break
            D = mu * D + (np.sqrt(k) - mu * ci) * N_; nb = na; z += thick[s]
        if ok: tt = (z - P[1]) / D[1]; pts.append(P + tt * D); paths.append(np.array(pts))
        else: paths.append(None)
    return paths, Hs

def sag(c, y): return c * y * y / (1 + np.sqrt(np.clip(1 - (c * y) ** 2, 1e-12, None)))

def draw_section(ax, F, X, G, t, S, pupils, title=None, lw=0.6, ray_lw=0.45):
    """Glass outlines (to 1.05 x the largest drawn ray height per element), stop, image plane and rays at three fields.
    pupils: {frac: list of py}. Lengths in mm."""
    curv, thick, n, stop, zep = built(F, X, G, t, S); hf = float(S[2]); fno = float(S[1])
    zs = np.concatenate([[0.0], np.cumsum(thick)])            # vertex z of each surface; zs[-1] = image plane
    Hs = np.zeros(len(curv)); allp = {}
    for frac, py in pupils.items():
        paths, H = trace_paths(curv, thick, n, zep, fno, hf, frac, py, float(S[0]), -0.1 * thick.sum()); allp[frac] = paths; Hs = np.maximum(Hs, H)
    L = F.LAYOUTS[int(t)][0]; glass = [s for s, (_, _, m) in enumerate(L) if m >= 0]
    for s in glass:                                           # element (or cemented member) between surfaces s and s+1
        h = 1.05 * max(Hs[s], Hs[s + 1]); y = np.linspace(-h, h, 80)
        zf = zs[s] + sag(curv[s], y); zb = zs[s + 1] + sag(curv[s + 1], y)
        ax.fill_betweenx(y, zf, zb, color='#dfe9f3', lw=0, zorder=1)
        ax.plot(zf, y, color='0.25', lw=lw, zorder=2); ax.plot(zb, y, color='0.25', lw=lw, zorder=2)
        ax.plot([zf[0], zb[0]], [y[0], y[0]], color='0.25', lw=lw, zorder=2); ax.plot([zf[-1], zb[-1]], [y[-1], y[-1]], color='0.25', lw=lw, zorder=2)
    hs = Hs[stop]; Hmax = max(Hs.max(), float(S[0]) * np.tan(np.deg2rad(hf))) * 1.05   # room for the image height too
    ax.plot([zs[stop]] * 2, [hs, Hmax * 1.1], color='k', lw=1.0, zorder=3); ax.plot([zs[stop]] * 2, [-Hmax * 1.1, -hs], color='k', lw=1.0, zorder=3)
    for frac, paths in allp.items():
        for p in paths:
            if p is not None: ax.plot(p[:, 1], p[:, 0], color=FIELD_COLOURS[frac], lw=ray_lw, zorder=4)
    ax.axvline(zs[-1], color='0.5', lw=0.6, ls=(0, (3, 2)), zorder=0)
    ax.set_aspect('equal'); ax.set_xlim(-0.08 * zs[-1], zs[-1] * 1.03); ax.set_ylim(-Hmax * 1.2, Hmax * 1.2)
    ax.set_yticks([]); [ax.spines[k].set_visible(False) for k in ('left', 'top', 'right')]
    if title: ax.set_title(title, loc='left')
    return dict(zs=zs, H=Hs, stop=stop)

def prescription(F, X, G, t, S):
    """Rows: surface no., radius mm ('flat' / 'stop'), distance to the next surface mm (last = back focus), medium after."""
    curv, thick, n, stop, zep = built(F, X, G, t, S); L = F.LAYOUTS[int(t)][0]; rows = []
    for s, (cv, th, m) in enumerate(L):
        if cv is None: R = 'stop'
        else: R = 'flat' if abs(curv[s]) < 1e-12 else f'{1.0 / curv[s]:.2f}'
        if m >= 0: g = TG.CAT[int(G[m])]; med = f"{g['name']} (nd {g['nd']:.4f}, vd {g['vd']:.1f})"
        else: med = 'air'
        rows.append((s + 1, R, f'{thick[s]:.2f}', med))
    return rows

def mtf_curves(F, X, G, T, S, f_lpmm, nray=64):
    """MTF (modulus, geometric x diffraction, as in the criteria) at the given full-frame-equivalent frequencies,
    with the current bar's pupils: array (B, 6, len(f_lpmm)) for axis t/s, 0.7 t/s, corner t/s."""
    old = TG.REL_FREQS
    try:
        TG.REL_FREQS = list(np.asarray(f_lpmm, float) / 20.0); o = F.evaluate(np.asarray(X, float), np.asarray(G), np.asarray(T), np.asarray(S, float), nray=nray)
        return o['mtf'][:, :6, :].numpy()
    finally: TG.REL_FREQS = old
