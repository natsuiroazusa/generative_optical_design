"""Differentiable first- and third-order optics on token rows (lookjob15: physics consistency loss of the pre-training).

Why: lens.seidel / lens.preopt work per layout (one batch per layout, from the X vector of models.get(N)). Physics
guidance and a physics loss inside the denoiser need the same numbers straight from the network's continuous token
fields, for a batch of mixed element counts and layouts, with autograd. Every token becomes two surface slots:

  slot 2i   (front)  element: its front surface (a transparent dummy, c = 0, if cemented to the previous element);
                     stop: the stop plane; padding: nothing.             distance after: thick (element) or 0
  slot 2i+1 (back)   element: its back surface; stop / padding: nothing. distance after: space (0 inside a cemented pair)
  medium after a front slot = the element's glass; after a back slot = the next element's glass if cemented, else air.

A dummy slot (c = 0, same medium on both sides) leaves both paraxial rays unchanged and adds 0 to every Seidel sum, so
the sums equal lens.seidel's for any layout. Glass enters as continuous (nd, vd): nF - nC = (nd - 1) / vd (exactly the
catalogue relation), so the gradient also reaches the glass fields, which lens.preopt holds fixed.
"""
import math, torch

C_FRONT, C_BACK, THICK, SPACE, ND, VD, DPGF = range(7)       # order of lens.seqgen.CONT
ELEM, STOP = 1, 2


def slots(x, kind, cem):
    """x (B, L, 7) raw token numbers (model units), kind (B, L) long, cem (B, L) bool ->
    curv, dist (B, 2L) and n, dn (B, 2L) = index and dispersion AFTER each slot; stop slot index (B,)."""
    B, L, _ = x.shape; el = kind == ELEM; one = torch.ones_like(x[..., 0]); zero = torch.zeros_like(one)
    nd = torch.where(el, x[..., ND], one); dn = torch.where(el, (x[..., ND] - 1) / x[..., VD].clamp(min=10.0), zero)
    cem_prev = torch.zeros_like(el); cem_prev[:, 1:] = cem[:, :-1] & el[:, :-1]
    cf = torch.where(el & ~cem_prev, x[..., C_FRONT], zero); cb = torch.where(el, x[..., C_BACK], zero)
    d_front = torch.where(el, x[..., THICK], zero); d_back = torch.where(kind > 0, x[..., SPACE], zero)
    nd_next = torch.cat([nd[:, 1:], one[:, :1]], 1); dn_next = torch.cat([dn[:, 1:], zero[:, :1]], 1)
    cnext = cem & el
    n_back = torch.where(cnext, nd_next, one); dn_back = torch.where(cnext, dn_next, zero)
    il = lambda a, b: torch.stack([a, b], 2).reshape(B, 2 * L)
    curv = il(cf, cb); dist = il(d_front, d_back); n = il(nd, n_back); dnn = il(dn, dn_back)
    stop = 2 * (kind == STOP).float().argmax(1)
    return curv, dist, n, dnn, stop


def _trace(curv, dist, n, y, u):
    """Paraxial ray through all slots: heights at each slot (B, S), slopes after each slot (B, S)."""
    S = curv.shape[1]; nb = torch.ones_like(y); Y, U = [], []
    for s in range(S):
        na = n[:, s]; u = (nb * u - y * curv[:, s] * (na - nb)) / na; nb = na; Y.append(y); U.append(u); y = y + dist[:, s] * u
    return torch.stack(Y, 1), torch.stack(U, 1)


def optics(x, kind, cem, spec):
    """First- and third-order numbers of token rows. spec (B, >=3): focal length mm, f-number, half field deg.
    Returns dict: f0 (EFL in model units; > 0 required), sums (B, 7) Seidel S1..S5, C1, C2 at f = 1 (lens.seidel.NAMES),
    per (B, 2L, 7) per slot, uk, nk (final marginal slope and index), bfl (f units, from the last slot), Y, YB (marginal
    and chief ray heights at each slot, f units), curv, dist (scaled to f = 1)."""
    curv, dist, n, dn, stop = slots(x, kind, cem); B, S = curv.shape; ar = torch.arange(B, device=x.device)
    o1 = lambda: torch.ones(B, dtype=x.dtype, device=x.device); z1 = lambda: torch.zeros(B, dtype=x.dtype, device=x.device)
    Y1, U1 = _trace(curv, dist, n, o1(), z1())
    f0 = -1.0 / U1[:, -1]; fs = f0.abs().clamp(min=1e-6)                       # scale to |f| = 1 (sign kept in f0)
    curv = curv * fs[:, None]; dist = dist / fs[:, None]
    fno, hf = spec[:, 1], spec[:, 2]
    YA, _ = _trace(curv, dist, n, z1(), o1())
    YBb, _ = _trace(curv, dist, n, o1(), z1())
    zep = YA[ar, stop] / YBb[ar, stop]
    y, u = 0.5 / fno, torch.zeros_like(fno); ub = torch.tan(torch.deg2rad(hf)); yb = -zep * ub
    nb = torch.ones_like(y); dnb = torch.zeros_like(y); H = nb * (ub * y - u * yb); rows, Ys, YBs = [], [], []
    for s in range(S):
        c = curv[:, s]; na = n[:, s]; dna = dn[:, s]; Ys.append(y); YBs.append(yb)
        A = nb * (u + y * c); Ab = nb * (ub + yb * c)
        u2 = (nb * u - y * c * (na - nb)) / na; ub2 = (nb * ub - yb * c * (na - nb)) / na
        d_un = u2 / na - u / nb; S1 = -A * A * y * d_un; S2 = -A * Ab * y * d_un; S3 = -Ab * Ab * y * d_un
        S4 = -H * H * c * (1 / na - 1 / nb); safe = A.abs() > 1e-12
        S5 = torch.where(safe, Ab / torch.where(safe, A, torch.ones_like(A)) * (S3 + S4), torch.zeros_like(A))
        d_dn = dna / na - dnb / nb; C1 = A * y * d_dn; C2 = Ab * y * d_dn
        rows.append(torch.stack([S1, S2, S3, S4, S5, C1, C2], 1))
        u, ub, nb, dnb = u2, ub2, na, dna; y = y + dist[:, s] * u; yb = yb + dist[:, s] * ub
    per = torch.stack(rows, 1); bfl = -y / u                                    # from the end of the last slot's distance
    el = (kind == ELEM).float(); last_el = (el * torch.arange(kind.shape[1], dtype=el.dtype, device=el.device)).argmax(1)
    after = (torch.arange(S, device=dist.device)[None] >= (2 * last_el + 1)[:, None]).to(dist.dtype)
    bf = bfl + (dist * after).sum(1)                                              # back focus from the last glass surface (f units)
    return dict(f0=f0, sums=per.sum(1), per=per, uk=u, nk=nb, bfl=bfl, bf=bf, Y=torch.stack(Ys, 1), YB=torch.stack(YBs, 1),
                curv=curv, dist=dist, zep=zep)


def image_errors(o, spec, fields=((0.7, 0.75), (1.0, 0.6))):
    """Third-order transverse errors in um (as lens.preopt's residuals, before division by the tolerances):
    spherical at the rim, then per field (coma, tangential, sagittal, lateral colour), distortion (fraction), axial colour."""
    sm = o['sums']; k = 1.0 / (2 * o['nk'] * o['uk']); um = spec[:, 0] * 1000.0; r = [k * sm[:, 0] * um]
    for eta, rho in fields:
        r += [k * 3 * sm[:, 1] * eta * rho ** 2 * um, k * (3 * sm[:, 2] + sm[:, 3]) * eta ** 2 * rho * um,
              k * (sm[:, 2] + sm[:, 3]) * eta ** 2 * rho * um, k * sm[:, 6] * eta * um]
    r += [k * sm[:, 4] / torch.tan(torch.deg2rad(spec[:, 2])), k * sm[:, 5] * um]
    return torch.stack(r, 1)


# tolerance per image_errors column: preopt's tol_um (15) for the monochromatic terms, lateral colour 10 um,
# distortion 3% and axial colour 20 um (preopt's col_um); the guidance uses LOOSE x these (see phi()).
TOL = [15.0] + [15.0, 15.0, 15.0, 10.0] * 2 + [0.03, 20.0]


def residuals(x, kind, cem, spec, dead=10.0, geom=True):
    """Residual vector for a Gauss-Newton projection (B, R): third-order errors in tolerance units with a dead zone
    (|e| <= dead costs nothing: real lenses balance third order against higher orders; on the 238 real lenses the
    largest |e| per lens is 6-12 tolerances at the median and 15-22 at the 90th percentile, by f-number), then, if geom, one-sided validity residuals (focal length sign, back-focus window in units
    of 5 mm, root-sum-square of centre-thickness shortfalls below 0.005 f, root-sum-square of steepness excesses
    |c| h above 0.85 (lj15, front element free) and 0.95 (every surface) in units of 0.05, clear apertures from the
    paraxial rays and the lj15 vignetted pupils). 11 + 5 rows: the Gauss-Newton Jacobian costs 16 backward passes.
    Air gaps are kept positive by clamping in gn_step (a box constraint needs no Jacobian)."""
    o = optics(x, kind, cem, spec); e = image_errors(o, spec) / torch.tensor(TOL, dtype=x.dtype, device=x.device)
    r = [torch.sign(e) * torch.relu(e.abs() - dead)]
    if geom:                                                                      # 5 rows: kept few, so the Jacobian is cheap
        relu = torch.nn.functional.relu; el = kind == ELEM
        r.append(10.0 * relu(-o['f0'])[:, None])
        Ya, Yb = o['Y'].abs(), o['YB'].abs()                                     # clear semi-aperture as lens.preopt (lj15 pupils)
        h = torch.maximum(Ya, torch.maximum(0.7 * Yb + 0.75 * Ya, Yb + 0.45 * Ya)); ch = (o['curv'] * h).abs()
        first = torch.zeros_like(ch, dtype=torch.bool); fe = (kind == ELEM).float().argmax(1)
        ak = torch.arange(len(kind), device=kind.device); first[ak, 2 * fe] = True; first[ak, 2 * fe + 1] = True
        ex = relu(torch.where(first, torch.zeros_like(ch), ch) - 0.85) / 0.05 + relu(ch - 0.95) / 0.05     # element steepness (front free), hemisphere
        r.append(ex.pow(2).sum(1, keepdim=True).add(1e-12).sqrt())                # one row: root-sum-square of the excesses
        if spec.shape[1] >= 5:
            bfm = o['bf'] * spec[:, 0]; r.append(torch.stack([relu(spec[:, 3] - bfm), relu(bfm - spec[:, 4])], 1) / 5.0)
        r.append(((relu(0.005 - x[..., THICK]) * el / 0.005) ** 2).sum(1, keepdim=True).add(1e-12).sqrt())   # centre thickness, one row
    return torch.nan_to_num(torch.cat(r, 1), nan=0.0, posinf=0.0, neginf=0.0)


def gn_step(z, mu, sd, fmask, kind, cem, spec, dead=10.0, geom=True, lam=1e-2, cap=1.0):
    """One minimal-norm damped Gauss-Newton step on normalised token fields z (B, L, 7): the smallest change (in the
    network's own units) that removes the residuals to first order. Only existing fields move (fmask); the step's norm
    per row is capped at `cap` (normalised units). Returns the new z and the residual norm before the step."""
    f = lambda zz: residuals(torch.where(fmask, zz * sd + mu, torch.zeros_like(zz)), kind, cem, spec, dead, geom)
    r = f(z); B, R = r.shape
    J = torch.autograd.functional.jacobian(lambda zz: f(zz).sum(0), z, vectorize=True)      # (R, B, L, 7)
    J = (J.permute(1, 0, 2, 3) * fmask[:, None]).reshape(B, R, -1)
    A = J @ J.transpose(1, 2) + lam * torch.eye(R, dtype=z.dtype, device=z.device)
    st = -(J.transpose(1, 2) @ torch.linalg.solve(A, r[..., None]))[..., 0].reshape(z.shape)
    nrm = st.flatten(1).norm(dim=1).clamp(min=1e-12); st = st * (cap / nrm).clamp(max=1.0)[:, None, None]
    zn = torch.where(fmask, z + st, z)
    sp = zn[..., SPACE] * sd[SPACE] + mu[SPACE]; zn[..., SPACE] = torch.where(fmask[..., SPACE], (sp.clamp(min=0.0) - mu[SPACE]) / sd[SPACE], zn[..., SPACE])
    return zn, r.norm(dim=1)


def phys_loss(xhat, x0, kind, cem, spec, loose=3.0):
    """Training-time physics consistency (B,): Huber of the difference between the third-order image errors of the
    predicted clean lens xhat and of the true lens x0, in units of loose x tolerance (lens.seqgen loss, weighted by
    alpha_bar(t) there). It weights the few stiff directions that the isotropic noise loss cannot see: on 238 real lenses
    99.8% of the squared third-order error from an isotropic change comes from 3 directions, and a change of 0.003
    normalised units per field already moves the errors by one tolerance (median). Returned as log(1 + Huber sum)."""
    tol = loose * torch.tensor(TOL, dtype=xhat.dtype, device=xhat.device)
    e1 = image_errors(optics(xhat, kind, cem, spec), spec) / tol
    with torch.no_grad(): e0 = image_errors(optics(x0, kind, cem, spec), spec) / tol
    d = torch.nan_to_num(e1 - e0, nan=0.0, posinf=0.0, neginf=0.0); a = d.abs()
    h = torch.where(a < 1, 0.5 * d * d, a - 0.5).sum(1)
    return torch.log1p(h)          # robust: a nearly afocal clean estimate (f -> inf) gives errors of 1e8 tolerances early in training
