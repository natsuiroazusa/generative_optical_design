"""Diffraction MTF from the wavefront, for designs of the free model of any element count.

The pass criteria use a geometric MTF (where rays land, times the diffraction limit of a perfect lens). This module
computes the MTF the physical way, as the autocorrelation of the pupil function:

1. Real rays are traced with their optical path length (OPL), from a plane wavefront of the source at infinity to the
   image plane (moved to the same best focus the geometric MTF uses).
2. The wavefront error W of each ray is its OPL up to the reference sphere (centre: the d-line chief ray's image point;
   radius: from the paraxial exit pupil to that point), minus the chief ray's.
3. The optical transfer function at frequency nu (cycles/mm) along a direction is the mean over pupil points p of
   exp(i 2 pi / lambda [W(p + d/2) - W(p - d/2)]), with the pupil shift d = 2 lambda nu N in units of the pupil radius
   (N = f-number), over pairs where both rays pass, divided by the number of passing pupil points. Each pair is traced
   exactly, so there is no interpolation of W. Polychromatic: the mean of the d, F and C transfer functions (equal
   weights, as the geometric MTF) taken as complex numbers, so lateral colour lowers it; its modulus is the MTF.

Fields, pupil shapes (vignetting) and frequencies are the same as model.evaluate's: axis, 0.7 and full field, tangential
and sagittal, at o['freqs']. wave_mtf() returns an array shaped like o['mtf'] (B, 6, 4), so mtf_score and the floors
apply unchanged. Pupil coordinates are those of the entrance pupil (pupil aberrations neglected), which is standard.
Checked in tests/test_wave.py against the diffraction-limited MTF of a perfect lens."""
import numpy as np, torch
from lens import glass as TG, models
from lens.rt import WL

LAM_MM = tuple(w * 1e-3 for w in WL)                                     # d, F, C in mm


def trace_opl(curv, thick, n, P, D, w):
    """rt.trace with the optical path length: P, D (B, R, 3) start points and unit directions. The OPL starts at the
    plane through the origin perpendicular to D (a plane wavefront from infinity). Returns position and direction at the
    image plane, ok mask, OPL (f units)."""
    B, S = curv.shape; nb = torch.ones(B, 1); z = torch.zeros(B, 1); ok = torch.ones(P.shape[:2], dtype=torch.bool)
    L = (P * D).sum(-1)
    for s in range(S):
        c = curv[:, s:s + 1]; na = n[:, s:s + 1, w]
        Pz = P[..., 2] - z; a_ = c * (D * D).sum(-1); b_ = D[..., 2] - c * (P[..., 0] * D[..., 0] + P[..., 1] * D[..., 1] + Pz * D[..., 2])
        cc = c * (P[..., 0] ** 2 + P[..., 1] ** 2 + Pz ** 2) - 2 * Pz
        disc = b_ * b_ - a_ * cc; ok = ok & (disc >= 0)
        t = cc / (b_ + torch.sqrt(torch.clamp(disc, min=0))); P = P + t[..., None] * D; L = L + nb * t
        Nrm = torch.stack([-c * P[..., 0], -c * P[..., 1], 1 - c * (P[..., 2] - z)], -1); Nrm = Nrm / Nrm.norm(dim=-1, keepdim=True)
        ci = (Nrm * D).sum(-1); mu = nb / na; k = 1 - mu * mu * (1 - ci * ci); ok = ok & (k >= 0)
        D = mu[..., None] * D + (torch.sqrt(torch.clamp(k, min=0)) - mu * ci)[..., None] * Nrm
        nb = na; z = z + thick[:, s:s + 1]
    t = (z - P[..., 2]) / D[..., 2]; P = P + t[..., None] * D; L = L + nb * t
    return P, D, ok, L, nb


def exit_pupil(curv, thick, n, stop):
    """Paraxial exit pupil position, as a distance in front of the image plane (f units, > 0 normally)."""
    B, S = curv.shape; y = torch.zeros(B); u = torch.ones(B); nb = torch.ones(B)
    if stop == S - 1: return thick[:, S - 1]                            # rear stop: the stop is the exit pupil
    for s in range(stop, S):
        na = n[:, s, 0]; u = (nb * u - y * curv[:, s] * (na - nb)) / na; nb = na
        if s < S - 1: y = y + thick[:, s] * u
    return thick[:, S - 1] + y / u                                      # the ray seems to come from y = 0 at this distance before the image


def _grid(k):
    g = (np.arange(k) + 0.5) / k * 2 - 1; X, Y = np.meshgrid(g, g); return X.ravel(), Y.ravel()


def wave_mtf(N, X, G, T, S, grid=32, wavelengths=(0, 1, 2), focus=None, fields=None, freqs=None):
    """(B, 2 x fields, K) diffraction MTF: for each field, tangential then sagittal. Defaults follow model.evaluate:
    fields axis / 0.7 / full with the bar's pupil shapes, frequencies o['freqs'] (so the result is shaped like o['mtf']).
    fields: list of (field fraction, meridional pupil scale, sagittal pupil scale); freqs: (K,) cycles/mm for every design.
    focus: per-design image-plane shift (f units); default = the geometric best focus of model.evaluate."""
    M = models.get(N); X = TG.T(X, torch.float64); G = TG.T(G, torch.long); Sp = TG.T(S, torch.float64); T = np.asarray(T); B = len(T)
    o = M.evaluate(X, G, T, Sp, nray=128); FR = o['freqs']; dz_all = o['focus_shift'] if focus is None else TG.T(focus, torch.float64)
    BR = M.BAR
    if fields is None: fields = ((0.0, 1.0, 1.0), (0.7,) + tuple(BR['pupil7']), (1.0,) + tuple(BR['corner']))
    if freqs is not None: FR = torch.as_tensor(np.asarray(freqs, float))[None].repeat(B, 1)
    gx, gy = _grid(grid); out = torch.zeros(B, 2 * len(fields), FR.shape[1])
    for t in np.unique(T):
        i = np.flatnonzero(T == t); it = torch.as_tensor(i); b = len(i)
        curv, thick, n, stop, _ = M.build(X[it], G[it], int(t)); zep = M.entrance_pupil(curv, thick, n, stop)
        fno, hf, fmm = Sp[it, 1], Sp[it, 2], Sp[it, 0]; dz = dz_all[it]; zxp = exit_pupil(curv, thick, n, stop)
        def rays(frac, px, py, w):
            P0, D0 = TG.launch(zep, fno, hf * frac, px, py); P, D, ok, L, nimg = trace_opl(curv, thick, n, P0, D0, w)
            P = P + (dz[:, None] / D[..., 2])[..., None] * D; L = L + nimg * dz[:, None] / D[..., 2]
            return P, D, ok, L, nimg
        for fi, (frac, sy, sx) in enumerate(fields):
            Pc, _, _, Lc, nimg = rays(frac, torch.zeros(1), torch.zeros(1), 0); E = Pc[:, 0]        # reference point
            R = torch.sqrt(E[:, 0] ** 2 + E[:, 1] ** 2 + (zxp + dz) ** 2)
            def W(P, D, L):
                q = P - E[:, None]; bq = (D * q).sum(-1); s = bq + torch.sqrt(torch.clamp(bq * bq - (q * q).sum(-1) + R[:, None] ** 2, min=0))
                return (L - nimg * s) - (Lc[:, 0] - nimg[:, 0] * R)[:, None]
            inside0 = (gx / sx) ** 2 + (gy / sy) ** 2 <= 1
            _, _, oku, _, _ = rays(frac, torch.as_tensor(gx[inside0]), torch.as_tensor(gy[inside0]), 0); npup = oku.sum(1).double()
            for az, (ax_x, ax_y) in enumerate(((0.0, 1.0), (1.0, 0.0))):                         # tangential (y), sagittal (x)
                for k in range(FR.shape[1]):
                    otf = torch.zeros(b, dtype=torch.complex128)
                    for w in wavelengths:
                        lam = LAM_MM[w]; d = (2 * lam * FR[it, k] * fno)                         # (b,) pupil shift, radius units
                        xp = torch.as_tensor(gx)[None] + 0.5 * d[:, None] * ax_x; yp = torch.as_tensor(gy)[None] + 0.5 * d[:, None] * ax_y
                        xm = torch.as_tensor(gx)[None] - 0.5 * d[:, None] * ax_x; ym = torch.as_tensor(gy)[None] - 0.5 * d[:, None] * ax_y
                        inp = ((xp / sx) ** 2 + (yp / sy) ** 2 <= 1) & ((xm / sx) ** 2 + (ym / sy) ** 2 <= 1)
                        Pp, Dp, okp, Lp, _ = rays(frac, xp, yp, w); Pm, Dm, okm, Lm, _ = rays(frac, xm, ym, w)
                        ph = 2 * np.pi / (lam / fmm[:, None]) * (W(Pp, Dp, Lp) - W(Pm, Dm, Lm))      # lam in f units
                        m = inp & okp & okm & torch.isfinite(ph)
                        acc = torch.where(m, torch.exp(1j * torch.where(m, ph, torch.zeros_like(ph))), torch.zeros_like(ph, dtype=torch.complex128)).sum(1)
                        otf = otf + acc / torch.clamp(npup, min=1)
                    out[it, 2 * fi + az, k] = (otf / len(wavelengths)).abs()
    return out
