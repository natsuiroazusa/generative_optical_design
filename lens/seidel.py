"""Third-order (Seidel) aberrations, surface by surface, for designs of the free model of any element count.

From two paraxial rays of the built lens (scaled to f = 1, wavelength d): the marginal ray (height 1/(2N) in the
entrance pupil, parallel to the axis) and the chief ray (through the centre of the entrance pupil at the full half
field). With slopes u = dy/dz and the paraxial refraction n'u' = nu - yc(n' - n), each surface contributes (Welford,
Aberrations of Optical Systems, ch. 7):

  A = n(u + yc), Abar = n(ubar + ybar c)       refraction invariants of the two rays
  S1 = -A^2 y D(u/n)    spherical aberration    S2 = -A Abar y D(u/n)   coma
  S3 = -Abar^2 y D(u/n) astigmatism             S4 = -H^2 c D(1/n)      field curvature (Petzval)
  S5 = (Abar/A)(S3 + S4) distortion             C1 = A y D(dn/n)        axial colour    C2 = Abar y D(dn/n) lateral colour
  (D(x) = x after the surface - x before it; dn = nF - nC; H = n(ubar y - u ybar), the Lagrange invariant)

The transverse ray aberration in the image (f units, meridional plane, pupil fraction rho, field fraction eta) is
  ey = +1/(2 n' u') [S1 rho^3 cos(phi) + S2 eta rho^2 (2 + cos 2phi) + (3 S3 + S4) eta^2 rho cos(phi) + S5 eta^3],
with u' the marginal ray's final slope (u = dy/dz here, so the sign is the opposite of Welford's form, which measures
angles the other way; checked against real rays: spherical aberration at f/8 agrees to a slope of 1.03). predicted() turns the sums into the same numbers that model.evaluate reports
in o['desc'] (transverse spherical aberration at the rim, tangential coma at 0.7 field, relative distortion), so the
two can be compared; on slow lenses they agree (tests/test_seidel.py). per_element() adds up each element's surfaces
(a cemented joint counts half to each of its two elements): which element carries the spherical aberration is what a
split move should act on."""
import numpy as np, torch
from lens import glass as TG, models

NAMES = ('S1', 'S2', 'S3', 'S4', 'S5', 'C1', 'C2')


def _topo(M, X, G, t, spec):
    curv, thick, n, stop, f0 = M.build(X, G, t); B, S = curv.shape
    zep = M.entrance_pupil(curv, thick, n, stop); fno, hf = spec[:, 1], spec[:, 2]
    y, u = 0.5 / fno, torch.zeros(B)                                  # marginal ray at surface 1
    ub = torch.tan(torch.deg2rad(hf)); yb = -zep * ub                  # chief ray at surface 1 (through the pupil centre)
    nb = torch.ones(B); dnb = torch.zeros(B); H = nb * (ub * y - u * yb)
    rows = []
    for s in range(S):
        c = curv[:, s]; na = n[:, s, 0]; dna = n[:, s, 1] - n[:, s, 2]
        A = nb * (u + y * c); Ab = nb * (ub + yb * c)
        u2 = (nb * u - y * c * (na - nb)) / na; ub2 = (nb * ub - yb * c * (na - nb)) / na
        d_un = u2 / na - u / nb; S1 = -A * A * y * d_un; S2 = -A * Ab * y * d_un; S3 = -Ab * Ab * y * d_un
        S4 = -H * H * c * (1 / na - 1 / nb); S5 = torch.where(A.abs() > 1e-15, Ab / A * (S3 + S4), torch.zeros_like(A))
        d_dn = dna / na - dnb / nb; C1 = A * y * d_dn; C2 = Ab * y * d_dn
        rows.append(torch.stack([S1, S2, S3, S4, S5, C1, C2], 1))
        u, ub, nb, dnb = u2, ub2, na, dna
        if s < S - 1: y = y + thick[:, s] * u; yb = yb + thick[:, s] * ub
    return torch.stack(rows, 1), u, nb, (y + thick[:, S - 1] * u, yb + thick[:, S - 1] * ub)


def seidel(N, X, G, T, S):
    """Per-surface coefficients (B, max surfaces, 7) in NAMES order (padded with 0), their sums (B, 7), the final
    marginal slope u' and index n' (B,), and the number of surfaces per design (B,)."""
    M = models.get(N); X = TG.T(X, torch.float64); G = TG.T(G, torch.long); S = TG.T(S, torch.float64); T = np.asarray(T)
    B = len(T); smax = max(len(M.LAYOUTS[t][0]) for t in np.unique(T))
    per = torch.zeros(B, smax, 7); uk = torch.zeros(B); nk = torch.ones(B); ns = np.zeros(B, int)
    for t in np.unique(T):
        i = np.flatnonzero(T == t); it = torch.as_tensor(i)
        r, u, n_, _ = _topo(M, X[it], G[it], int(t), S[it]); per[it, :r.shape[1]] = r; uk[it] = u; nk[it] = n_; ns[i] = r.shape[1]
    return dict(per_surface=per, sums=per.sum(1), uk=uk, nk=nk, n_surf=ns)


def predicted(sd, S, rho7=0.75, eta7=0.7):
    """Seidel predictions of o['desc'] columns 0 (transverse spherical aberration at the rim), 2 (tangential coma at
    eta7 field over the pupil fraction rho7, as model.evaluate measures it: mean of the two rim rays minus the chief
    ray) and 5 (relative distortion at the full field). f units except distortion (fraction)."""
    Ssum = sd['sums']; k = 1.0 / (2 * sd['nk'] * sd['uk']); S = TG.T(S, torch.float64)
    sa = k * Ssum[:, 0]; coma = k * 3 * Ssum[:, 1] * eta7 * rho7 ** 2; dist = k * Ssum[:, 4] / torch.tan(torch.deg2rad(S[:, 2]))
    return torch.stack([sa, coma, dist], 1)


def per_element(N, sd, T):
    """(B, N, 7): each element's share (its two surfaces; a cemented joint split half and half between its elements)."""
    M = models.get(N); T = np.asarray(T); B = len(T); out = torch.zeros(B, N, 7); per = sd['per_surface']
    for t in np.unique(T):
        i = torch.as_tensor(np.flatnonzero(T == t)); L = M.LAYOUTS[t][0]
        for s, (cv, _, _) in enumerate(L):
            if cv is None: continue                                   # the stop: a flat air surface contributes nothing
            e = cv // 2; side = cv % 2; joint = side == 1 and e < N - 1 and M.TOPOS[t][0][e]
            if joint: out[i, e] += 0.5 * per[i, s]; out[i, e + 1] += 0.5 * per[i, s]
            else: out[i, e] += per[i, s]
    return out
