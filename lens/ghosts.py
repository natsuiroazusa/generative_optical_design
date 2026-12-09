"""Ghost images from two reflections (paraxial), for designs of the free model of any element count.

Light from an on-axis point at infinity can reflect off surface j, travel back, reflect off an earlier surface i and
then go on to the sensor. If that twice-reflected light comes to a focus near the sensor it forms a visible ghost; if it
arrives as a large disc it only adds a faint veil. The sensor (and the filter stack on it) also reflects, so each
surface paired with the sensor gives a "sensor ghost", the typical ghost of digital cameras.

Method: the paraxial marginal ray (height 1/(2N) at the entrance pupil, f = 1 units) is traced along the ghost path with
signed refractive indices (a reflection turns n into -n, and distances travelled backwards are negative), using the
usual n'u' = nu - yc(n' - n) with u = dy/dz. At the sensor this gives the ghost's blur radius r (the image of the point
source is a disc of radius |y|) and where the ghost focuses (dz = -y/u from the sensor). Its irradiance relative to the
source energy is estimated as R_i R_j / (pi r^2), with reflectances: 0.5% for a coated air-glass surface, the Fresnel
value for a cemented joint, and 5% for the sensor (assumptions; parameters below). Not modelled: vignetting of ghost rays
by the lens rims, off-axis sources, coatings by wavelength. The stop is not a reflecting surface and is skipped.

ghosts(N, X, G, T, S) returns, per design, the worst ghost (highest irradiance), its surfaces, its radius and focus
position in mm, and the number of ghosts smaller than 0.5 mm in radius. tests/test_ghosts.py checks the path tracing on
a flat plate and a mirror."""
import numpy as np, torch
from lens import glass as TG, models

R_COATED, R_SENSOR, R_SMALL_MM = 0.005, 0.05, 0.5


def _refract(y, u, n1, n2, c):
    return (n1 * u - y * c * (n2 - n1)) / n2


def ghost_ray(curv, thick, n, y0, i, j):
    """Paraxial marginal ray (height y0, parallel) along the path: forward to surface j, reflect, back to surface i,
    reflect, forward to the image plane (the plane thick[-1] behind the last surface). j = S means the image plane
    itself (sensor ghost). curv, thick (B, S); n (B, S) index after each surface (wavelength d). Returns the height and
    slope at the image plane (B,), (B,)."""
    B, S = curv.shape; one = torch.ones(B); nb = lambda s: one if s == 0 else n[:, s - 1]
    y = y0 * one; u = torch.zeros(B)
    for s in range(j):                                                 # forward to surface j (j = S: to the sensor)
        u = _refract(y, u, nb(s), n[:, s], curv[:, s]); y = y + thick[:, s] * u
    n_in = n[:, S - 1] if j == S else nb(j); c_j = torch.zeros(B) if j == S else curv[:, j]
    u = _refract(y, u, n_in, -n_in, c_j); y = y - thick[:, j - 1] * u     # reflect at j, back to surface j - 1
    for s in range(j - 1, i, -1):                                      # backwards through the surfaces between i and j
        u = _refract(y, u, -n[:, s], -nb(s), curv[:, s]); y = y - thick[:, s - 1] * u
    u = _refract(y, u, -n[:, i], n[:, i], curv[:, i])                  # reflect at i (inside the medium after i)
    y = y + thick[:, i] * u
    for s in range(i + 1, S):
        u = _refract(y, u, n[:, s - 1], n[:, s], curv[:, s]); y = y + thick[:, s] * u
    return y, u


def reflectance(n, s, S):
    """Reflectance of surface s (S = the sensor)."""
    if s == S: return torch.full((n.shape[0],), R_SENSOR)
    a = torch.ones(n.shape[0]) if s == 0 else n[:, s - 1]; b = n[:, s]
    air = (a == 1.0) | (b == 1.0)
    return torch.where(air, torch.full_like(a, R_COATED), ((a - b) / (a + b)) ** 2)


def ghosts(N, X, G, T, S):
    """Per design: worst ghost irradiance (fraction of the source energy per mm^2), its surface pair (surface indices in the
    built lens; S_total = sensor), its blur radius and focus position (mm, + = behind the sensor), and the count of
    ghosts with a blur radius under R_SMALL_MM."""
    M = models.get(N); X = TG.T(X, torch.float64); G = TG.T(G, torch.long); Sp = TG.T(S, torch.float64); T = np.asarray(T); B = len(T)
    out = dict(worst=np.zeros(B), pair=np.zeros((B, 2), int), radius_mm=np.zeros(B), focus_mm=np.zeros(B), n_small=np.zeros(B, int))
    for t in np.unique(T):
        i = np.flatnonzero(T == t); it = torch.as_tensor(i)
        curv, thick, n3, stop, f0 = M.build(X[it], G[it], int(t)); n = n3[:, :, 0]; Ssurf = curv.shape[1]
        fmm = Sp[it, 0]; y0 = 0.5 / Sp[it, 1]; real = [s for s in range(Ssurf) if s != stop]
        best = torch.zeros(len(i)); bp = torch.zeros(len(i), 2, dtype=torch.long); br = torch.zeros(len(i)); bf = torch.zeros(len(i)); small = torch.zeros(len(i), dtype=torch.long)
        for a in real:
            for b in [s for s in real if s > a] + [Ssurf]:
                y, u = ghost_ray(curv, thick, n, y0, a, b); r = y.abs() * fmm
                E = reflectance(n, a, Ssurf) * reflectance(n, b, Ssurf) / (np.pi * torch.clamp(r, min=1e-3) ** 2)
                upd = E > best; best = torch.where(upd, E, best); br = torch.where(upd, r, br)
                bf = torch.where(upd, -y / u * fmm, bf); bp[upd] = torch.tensor([a, b]); small += (r < R_SMALL_MM).long()
        out['worst'][i] = best.cpu().numpy(); out['pair'][i] = bp.cpu().numpy(); out['radius_mm'][i] = br.cpu().numpy()
        out['focus_mm'][i] = bf.cpu().numpy(); out['n_small'][i] = small.cpu().numpy()
    return out
