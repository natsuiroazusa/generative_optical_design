"""Signed aberration profile of a lens (lookjob16): 16 numbers the network learns to predict and can be asked for.

Owner's priority order (2026-12-16): spherical, axial colour, coma, astigmatism, lateral colour, distortion. Every number is
signed (balances stay visible: an under-corrected zone against an over-corrected rim, designed spherochromatism) and made
scale-free by the f-number, then asinh-compressed, so a value near +-1 is "about the size that starts to matter":
  sa50..sa100   longitudinal focus of the axial 0.50 / 0.71 / 0.87 / 1.0 pupil zones, d line, from the paraxial focus,
                in depths of focus 2 lambda N^2 (negative = under-corrected)
  ax_col        d focus minus the F/C mean focus (paraxial), depths of focus (secondary spectrum)
  spherochrom   (F - C focus at the rim) - (F - C focus on axis), depths of focus
  coma70/100    tangential coma: mean of the +-0.5 pupil rays minus the chief ray, at 0.7 field / corner, in lambda N
  ztan/zsag     tangential / sagittal focus at 0.7 field / corner from the image plane, depths of focus
  lat70/100     F - C chief ray height, lambda N
  dist70/100    distortion in units of 0.5 %
The image plane is the paraxial d focus (model.build). Rays use the full aperture (no vignetting): the profile describes
the design, not the bar. Rows whose rays fail give NaN (left out of training, as a quality number not given).
Prototyped on 238 real, 1,500 bank and 1,000 network lenses."""
import torch
from lens import glass as TG
from lens.rt import trace

NAMES = ('sa50', 'sa71', 'sa87', 'sa100', 'ax_col', 'spherochrom', 'coma70', 'coma100', 'ztan70', 'zsag70', 'ztan100', 'zsag100',
         'lat70', 'lat100', 'dist70', 'dist100')
NA = len(NAMES)


def _side_by_side(curv, thick, n, zep, fno, hf, asph, groups):
    """Ray groups (field fraction, x list, y list, colour) traced in one pass: (P, D, ok) of each."""
    R = [len(x) for _, x, _, _ in groups]; rays = lambda v: torch.tensor([float(a) for g, r in zip(v, R) for a in (g if isinstance(g, (list, tuple)) else [g] * r)], dtype=TG.DT)
    O, D = TG.launch(zep, fno, hf[:, None] * rays([g[0] for g in groups]), rays([g[1] for g in groups]), rays([g[2] for g in groups]))
    P, Dd, ok, _ = trace(curv, thick, n, O, D, torch.tensor([g[3] for g, r in zip(groups, R) for _ in range(r)]), asph=asph, heights=None); return list(zip(*(v.split(R, 1) for v in (P, Dd, ok))))


def profile(curv, thick, n, zep, fmm, fno, hf, asph=None):
    """(B, NA) profile from a built lens (model.build: units of f, image plane at the paraxial focus)."""
    lam = TG.LAM_D_MM; B = curv.shape[0]; nan = float('nan')
    dof = 2 * lam * fno ** 2 / fmm; blur = lam * fno / fmm
    d, p = 0.01, 0.5; axis = lambda w, rho: (0.0, [0.0] * len(rho), rho, w)
    Q = _side_by_side(curv, thick, n, zep, fno, hf, asph, [axis(0, [0.02]), axis(0, [0.5, 0.70710678, 0.8660254, 1.0]), axis(1, [0.02, 1.0]), axis(2, [0.02, 1.0]),
                                                           *(g for f in (0.7, 1.0) for g in ((f, [0, 0, 0, 0, 0, d, -d], [0, p, -p, d, -d, 0, 0], 0), (f, [0], [0], 1), (f, [0], [0], 2)))])
    def focus(q):
        P, Dd, ok = q; z = -P[..., 1] / (Dd[..., 1] / Dd[..., 2]); return torch.where(ok, z, torch.full_like(z, nan))
    a0 = focus(Q[0])[:, 0]; sa = focus(Q[1]) - a0[:, None]; Fz, Cz = focus(Q[2]), focus(Q[3])
    cols = [sa / dof[:, None], (((Fz[:, 0] + Cz[:, 0]) / 2 - a0) / dof)[:, None], (((Fz[:, 1] - Cz[:, 1]) - (Fz[:, 0] - Cz[:, 0])) / dof)[:, None]]
    com, foc, lat, dis = [], [], [], []
    for frac, (P, Dd, ok), (PF, _, okF), (PC, _, okC) in ((0.7, *Q[4:7]), (1.0, *Q[7:10])):
        y, x = P[..., 1], P[..., 0]; my, mx = Dd[..., 1] / Dd[..., 2], Dd[..., 0] / Dd[..., 2]; good = ok.all(1)
        nanv = torch.full((B,), nan)
        com.append(torch.where(good, ((y[:, 1] + y[:, 2]) / 2 - y[:, 0]) / blur, nanv))
        foc += [torch.where(good, -(y[:, 3] - y[:, 4]) / (my[:, 3] - my[:, 4]) / dof, nanv), torch.where(good, -(x[:, 5] - x[:, 6]) / (mx[:, 5] - mx[:, 6]) / dof, nanv)]
        th = torch.tan(torch.deg2rad(hf * frac)); dis.append(torch.where(good, (y[:, 0] - th) / th / 0.005, nanv))
        lat.append(torch.where(okF[:, 0] & okC[:, 0], (PF[:, 0, 1] - PC[:, 0, 1]) / blur, nanv))
    cols += [torch.stack(com, 1), torch.stack(foc, 1), torch.stack(lat, 1), torch.stack(dis, 1)]
    return torch.asinh(torch.cat(cols, 1))


FC_FRACS = (0.0, 0.15, 0.3, 0.45, 0.6, 0.8, 0.9)     # lookjob17 (owner 2026-12-20): with ztan/zsag at 0.7 and 1.0, the full 9-height field curves
FC_NAMES = tuple(f'{s}{int(round(f * 100)):02d}' for f in FC_FRACS for s in ('ztan', 'zsag'))
NFC = len(FC_NAMES)


def field_curves(curv, thick, n, zep, fmm, fno, hf, fracs=FC_FRACS, asph=None):
    """(B, 2 x len(fracs)) tangential and sagittal focus (asinh of depths of focus from the image plane, as ztan / zsag of
    profile) at the field fractions `fracs`, from small differential ray pairs about the chief ray."""
    lam = TG.LAM_D_MM; B = curv.shape[0]; nan = float('nan'); dof = 2 * lam * fno ** 2 / fmm; out = []
    d = 0.01
    for P, Dd, ok in _side_by_side(curv, thick, n, zep, fno, hf, asph, [(f, [0, d, -d, 0, 0], [0, 0, 0, d, -d], 0) for f in fracs]):
        y, x = P[..., 1], P[..., 0]; my, mx = Dd[..., 1] / Dd[..., 2], Dd[..., 0] / Dd[..., 2]; good = ok.all(1); nanv = torch.full((B,), nan)
        out += [torch.where(good, -(y[:, 3] - y[:, 4]) / (my[:, 3] - my[:, 4]) / dof, nanv), torch.where(good, -(x[:, 1] - x[:, 2]) / (mx[:, 1] - mx[:, 2]) / dof, nanv)]   # tangential: pupil y pair (3, 4); sagittal: x pair (1, 2)
    return torch.asinh(torch.stack(out, 1))
