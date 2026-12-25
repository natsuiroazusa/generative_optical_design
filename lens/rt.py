"""Batched sequential real-ray tracer for spherical thick lenses (PyTorch, float64, differentiable).
Lens = arrays over a batch B of designs with S surfaces:
  curv (B,S), thick (B,S) distance to next surface (last = image distance), n (B,S,W) index AFTER each surface for
  wavelengths W = (d, F, C); stop = index of the aperture-stop surface (a flat air surface). Object at infinity.
Conventions follow Optiland: rays start at the paraxial entrance pupil (no real-ray aiming), EPD = f / F#."""
import torch
import os
import contextlib
torch.set_default_dtype(torch.float32 if os.environ.get('LENS_DTYPE') == 'float32' else torch.float64)   # see lens.glass.DT
WL = (0.5875618, 0.4861327, 0.6562725)

def plain_calls():
    """torch.set_default_device routes every torch call through a Python function, which is over half of a small call's CPU
    time. Inside this context it is off: for loops without factory calls (torch.zeros(...) would land on the CPU there)."""
    return getattr(torch._C, 'DisableTorchFunction', contextlib.nullcontext)()


def paraxial(curv, thick, n, w=0, y0=None, u0=None, upto=None):
    """Paraxial trace (y, n*u) through all surfaces; returns lists of y at each surface and u after it."""
    B, S = curv.shape
    y = torch.ones(B) if y0 is None else y0; u = torch.zeros(B) if u0 is None else u0; nb = torch.ones(B)
    Y, U = [], []
    with plain_calls():
        for s in range(S if upto is None else upto):
            na = n[:, s, w]; u = (nb * u - y * curv[:, s] * (na - nb)) / na; nb = na
            Y.append(y); U.append(u)
            if s < S - 1: y = y + thick[:, s] * u
    return Y, U
def efl_bfl(curv, thick, n, w=0):
    """EFL and back focal distance from the last surface (paraxial, wavelength w)."""
    Y, U = paraxial(curv, thick, n, w); return -1.0 / U[-1], -Y[-1] / U[-1]
def bfl_colours(curv, thick, n):
    """Back focal distance (B, W) at every wavelength: efl_bfl()[1] of all of them in one pass."""
    B, S = curv.shape; W = n.shape[2]; y = torch.ones(B, W); u = torch.zeros(B, W); nb = torch.ones(B, W)
    with plain_calls():
        for s in range(S):
            na = n[:, s]; u = (nb * u - y * curv[:, s:s + 1] * (na - nb)) / na; nb = na; last = y
            if s < S - 1: y = y + thick[:, s:s + 1] * u
    return -last / u
def entrance_pupil(curv, thick, n, stop):
    """Distance of the paraxial entrance pupil from surface 1 (positive = behind it) and its magnification."""
    B = curv.shape[0]
    # ray crossing the axis at the stop: trace backwards is awkward; instead use two forward rays and combine
    def h_at_stop(y0, u0):
        Y, U = paraxial(curv, thick, n, 0, y0, u0, upto=stop)
        return Y[-1] + thick[:, stop - 1] * U[-1] if stop > 0 else y0
    ha = h_at_stop(torch.zeros(B), torch.ones(B)); hb = h_at_stop(torch.ones(B), torch.zeros(B))
    # chief ray with unit slope crosses the stop centre when y0 = -ha/hb; it crossed the axis (EP) at z = -y0/u0
    y0 = -ha / hb; return -y0, hb
NEWTON = 4          # Newton steps from the sphere's intersection onto an even asphere (|A| r^4 << sag: 3 reach 1e-12 f)


def asph_surfaces(asph):
    """Surface indices with a nonzero A4 or A6 in any design (one host sync per trace), as a set."""
    if asph is None: return set()
    return set(torch.nonzero(asph.abs().amax((0, 2)) > 0).flatten().tolist())


def asph_sag(c, a4, a6, h):
    """Sag of an even asphere (conic 0) at height h: sphere + A4 h^4 + A6 h^6."""
    h2 = h * h; return c * h2 / (1 + torch.sqrt(torch.clamp(1 - c * c * h2, min=1e-12))) + a4 * h2 * h2 + a6 * h2 * h2 * h2


def asph_hit(P, D, c, z, a4, a6):
    """Move points P (on the vertex sphere, along unit directions D) onto the asphere with vertex at z by Newton steps on
    F(t) = P_z + t D_z - z - sag(rho^2). Derivatives are taken in rho^2, so the axis needs no special case. Returns the
    points, the (unnormalised, +z) normal and 1 - c^2 rho^2 (> 0 where the sphere part exists)."""
    for _ in range(NEWTON):
        r2 = P[..., 0] ** 2 + P[..., 1] ** 2; arg = torch.clamp(1 - c * c * r2, min=1e-12); sq = torch.sqrt(arg)
        zs = c * r2 / (1 + sq) + a4 * r2 * r2 + a6 * r2 * r2 * r2
        g = c / (2 * sq) + 2 * a4 * r2 + 3 * a6 * r2 * r2                        # d sag / d rho^2
        F = P[..., 2] - z - zs; dF = D[..., 2] - 2 * g * (P[..., 0] * D[..., 0] + P[..., 1] * D[..., 1])
        P = P - (F / dF)[..., None] * D
    r2 = P[..., 0] ** 2 + P[..., 1] ** 2; arg = 1 - c * c * r2; sq = torch.sqrt(torch.clamp(arg, min=1e-12))
    g = c / (2 * sq) + 2 * a4 * r2 + 3 * a6 * r2 * r2
    return P, torch.stack([-2 * g * P[..., 0], -2 * g * P[..., 1], torch.ones_like(g)], -1), arg

def trace(curv, thick, n, rays_o, rays_d, w=0, return_fail=False, asph=None, clip=None, heights='max'):
    """Real rays. rays_o, rays_d: (B,R,3) start points (before surface 1, z measured from surface 1) and unit
    directions. Returns positions on the image plane (B,R,3), final directions, valid mask (B,R), max |h| per surface.
    asph (B,S,2) or None: even-asphere A4, A6 per surface (same length units as curv; round B). A surface whose A4 and
    A6 are 0 for every design is traced exactly as before, so spherical lenses give identical numbers.
    clip (B,S) or None: clear semi-apertures; a ray farther out on any surface is stopped (round B real light).
    w: one wavelength index, or a tensor (R,) with one per ray (rays of several fields and colours side by side).
    heights: 'max' = the last-but-one result as above, 'rays' = |h| of every ray (B,R,S), None = not needed (None)."""
    AS = asph_surfaces(asph); many = isinstance(w, torch.Tensor)
    B, S = curv.shape; P, D = rays_o, rays_d; nb = torch.ones(B, 1); z = torch.zeros(B, 1)
    ok = torch.ones(P.shape[:2], dtype=torch.bool); H = []; fail = torch.zeros(P.shape[:2])
    # fail: for each ray, how far it was from passing at the FIRST surface where it failed (miss: -disc, total internal
    # reflection: -k). Computed from still-valid inputs only, so it is well defined and smooth; 0 for rays that pass.
    with plain_calls():
        for s in range(S):
            c = curv[:, s:s + 1]; na = n[:, s][:, w] if many else n[:, s:s + 1, w]
            # intersect sphere through vertex (0,0,z) with curvature c:  c*(x^2+y^2+(Z)^2) - 2 Z = 0, Z = pz - z
            Pz = P[..., 2] - z; a_ = c * (D * D).sum(-1); b_ = D[..., 2] - c * (P[..., 0] * D[..., 0] + P[..., 1] * D[..., 1] + Pz * D[..., 2])
            cc = c * (P[..., 0] ** 2 + P[..., 1] ** 2 + Pz ** 2) - 2 * Pz
            disc = b_ * b_ - a_ * cc; fail = fail + torch.where(ok & (disc < 0), -disc, torch.zeros_like(disc)); ok = ok & (disc >= 0)
            t = cc / (b_ + torch.sqrt(torch.clamp(disc, min=0)))            # stable root nearest the vertex (works for c = 0)
            P = P + t[..., None] * D
            if s in AS:
                P, Nrm, arg = asph_hit(P, D, c, z, asph[:, s:s + 1, 0], asph[:, s:s + 1, 1])
                fail = fail + torch.where(ok & (arg <= 0), 1e-3 - arg, torch.zeros_like(arg)); ok = ok & (arg > 0)
            else:
                Nrm = torch.stack([-c * P[..., 0], -c * P[..., 1], 1 - c * (P[..., 2] - z)], -1)   # points towards +z
            Nrm = Nrm / Nrm.norm(dim=-1, keepdim=True)
            ci = (Nrm * D).sum(-1); mu = nb / na; k = 1 - mu * mu * (1 - ci * ci); fail = fail + torch.where(ok & (k < 0), -k, torch.zeros_like(k)); ok = ok & (k >= 0)
            D = mu[..., None] * D + (torch.sqrt(torch.clamp(k, min=0)) - mu * ci)[..., None] * Nrm
            if clip is not None: ok = ok & (torch.hypot(P[..., 0], P[..., 1]) <= clip[:, s:s + 1] * (1 + 1e-9))
            if heights: h = torch.where(ok, torch.hypot(P[..., 0], P[..., 1]), torch.zeros_like(P[..., 0])); H.append(h if heights == 'rays' else h.max(1).values)
            nb = na; z = z + thick[:, s:s + 1]
        t = (z - P[..., 2]) / D[..., 2]; P = P + t[..., None] * D           # z now = image plane
        H = torch.stack(H, -1) if heights else None
    if return_fail: return P, D, ok, H, fail
    return P, D, ok, H
def launch(curv, thick, n, stop, fno, field_deg, px, py):
    """Rays from infinity at field angle (deg, in y-z plane) through normalized pupil points (px, py) lists."""
    B = curv.shape[0]; f, _ = efl_bfl(curv, thick, n); zep, _ = entrance_pupil(curv, thick, n, stop)
    th = torch.deg2rad(torch.as_tensor(field_deg, dtype=torch.get_default_dtype())); R = len(px)
    px = torch.as_tensor(px, dtype=torch.get_default_dtype())[None]; py = torch.as_tensor(py, dtype=torch.get_default_dtype())[None]
    r = (f.abs() / fno / 2)[:, None]
    D = torch.stack([torch.zeros(B, R), torch.full((B, R), float(torch.sin(th))), torch.full((B, R), float(torch.cos(th)))], -1)
    # point on the entrance-pupil plane, then step back to z = -1 (before surface 1)
    Pep = torch.stack([px * r, py * r, zep[:, None].expand(B, R)], -1)
    tback = (Pep[..., 2] + 1.0) / D[..., 2]; return Pep - tback[..., None] * D, D
