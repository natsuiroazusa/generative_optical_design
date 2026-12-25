"""Lens model v2 (GPU-ready). Variants:
  cemented  (14 vars): Tessar.  x = 7 curvatures (A1 A2 B1 B2 C3front cement C4back) + tA gAB tB gBstop gstopC tC3 tC4
  airspaced (15 vars): same + x[14] = air gap between C3 and C4 (both inner surfaces keep the cement curvature;
                       gap 0 reproduces the cemented Tessar exactly).
Quality is judged per image size: MTF frequencies scale with the image half-diagonal h = f tan(half field), so that a
full-frame lens (h = 21.63 mm) is tested at 20 lp/mm (865 line pairs per image diagonal). freq_mode='mm' keeps the old
fixed 10/20/30/40 lp/mm. Set TESSAR_DEVICE=cuda before import to run on the GPU."""
import os, json, numpy as np, torch
DEV = os.environ.get('TESSAR_DEVICE', 'cpu'); torch.set_default_device(DEV)
# LENS_DTYPE=float32 traces in single precision (lookjob11: for GPUs without real FP64, e.g. B300; on 3,000 confirmed
# lenses it changed 1 valid / look / good decision and MTF by <= 4e-4). Evaluation only: the polish's finite-difference
# Jacobians (step 1e-7 relative) need float64.
DT = torch.float32 if os.environ.get('LENS_DTYPE') == 'float32' else torch.float64; torch.set_default_dtype(DT)
from lens.rt import paraxial, efl_bfl, trace
_here = os.path.dirname(os.path.abspath(__file__))
CAT = json.load(open(os.path.join(_here, 'data', 'schott_curated.json'))); NG = len(CAT)
NDF = torch.tensor([[g['nd'], g['nF'], g['nC']] for g in CAT]); PRICE = torch.tensor([g['price'] for g in CAT])
NDVD = np.array([[g['nd'], g['vd']] for g in CAT]); LAM_D_MM = 0.5875618e-3; STOP = 4
N_DIAG = 20.0 * 2 * 21.63                                          # line pairs per image diagonal (= 20 lp/mm on full frame)
MM_FREQS = [10.0, 20.0, 30.0, 40.0]; REL_FREQS = [0.5, 1.0, 1.5, 2.0]
LIM = dict(glass_centre=1.0, glass_edge=0.8, air=0.1)
VARIANTS = {'cemented': dict(nvar=14, glass_surf=[0, 2, 5, 6]), 'airspaced': dict(nvar=15, glass_surf=[0, 2, 5, 7])}
# lookjob10: glass categories cut from the search (indices stay those of the full catalogue, so older results still read):
# very high index (nd >= ND_MAX: N-LASF46/31/9, SF57, the SF66-68 group), anomalous partial dispersion (fluor / phosphate
# crowns with dPgF >= ADF_DPGF above the normal line PgF = 0.6438 - 0.001682 vd, and the KZFS short flints) and the P-
# precision-moulding glasses (made for moulded aspheres). TESSAR_ALL_GLASS=1 restores the full catalogue.
ND_MAX = 1.845; ADF_DPGF = 0.02
DPGF = np.array([g['PgF'] - (0.6438 - 0.001682 * g['vd']) for g in CAT])
CUT = np.array([(g['nd'] >= ND_MAX) or (d >= ADF_DPGF) or ('KZFS' in g['name']) or g['name'].startswith('P-') for g, d in zip(CAT, DPGF)])
if os.environ.get('TESSAR_ALL_GLASS') == '1': CUT[:] = False
# lookjob11: LENS_GLASS=lj11 allows the anomalous-dispersion glasses again (fluor/phosphate crowns, KZFS); they are priced
# in through PRICE like every other glass. Only nd >= ND_MAX and the P- moulding glasses stay cut.
GLASS_POLICY = os.environ.get('LENS_GLASS', 'lj10')
if GLASS_POLICY == 'lj11': CUT = np.array([(g['nd'] >= ND_MAX) or g['name'].startswith('P-') for g in CAT])
ALLOWED = np.flatnonzero(~CUT)
def snap_glass(ndvd):
    """Nearest allowed catalogue glass to each (nd, vd)."""
    d = ((ndvd[:, None, 0] - NDVD[None, :, 0]) / 0.02) ** 2 + ((ndvd[:, None, 1] - NDVD[None, :, 1]) / 2.0) ** 2
    d[:, CUT] = np.inf
    return d.argmin(1)
def snap_glass3(v, w=(0.02, 2.0, 0.01)):
    """Nearest allowed catalogue glass to each (nd, vd, dPgF): dPgF (the departure of the partial dispersion from the
    normal line) tells an anomalous-dispersion glass from a normal one of the same nd and vd (lookjob11)."""
    v = np.asarray(v, float); d = sum(((v[:, None, k] - REF3[None, :, k]) / w[k]) ** 2 for k in range(3)); d[:, CUT] = np.inf
    return d.argmin(1)
REF3 = np.concatenate([NDVD, DPGF[:, None]], 1)
def T(a, dtype=None): return torch.as_tensor(a, dtype=dtype) if isinstance(a, torch.Tensor) else torch.as_tensor(np.asarray(a), dtype=dtype)
def build(x, gidx, variant):
    x = T(x, DT); B = x.shape[0]; G = NDF[T(gidx, torch.long)]; air = torch.ones(B, 3); z = torch.zeros(B)
    c = x[:, :7]; L = x[:, 7:14]
    if variant == 'cemented':
        curv = torch.stack([c[:, 0], c[:, 1], c[:, 2], c[:, 3], z, c[:, 4], c[:, 5], c[:, 6]], 1)
        thick = torch.stack([L[:, 0], L[:, 1], L[:, 2], L[:, 3], L[:, 4], L[:, 5], L[:, 6], z], 1)
        n = torch.stack([G[:, 0], air, G[:, 1], air, air, G[:, 2], G[:, 3], air], 1)
    else:
        g34 = torch.clamp(x[:, 14], min=0.0)
        curv = torch.stack([c[:, 0], c[:, 1], c[:, 2], c[:, 3], z, c[:, 4], c[:, 5], c[:, 5], c[:, 6]], 1)
        thick = torch.stack([L[:, 0], L[:, 1], L[:, 2], L[:, 3], L[:, 4], L[:, 5], g34, L[:, 6], z], 1)
        n = torch.stack([G[:, 0], air, G[:, 1], air, air, G[:, 2], air, G[:, 3], air], 1)
    f, _ = efl_bfl(curv, thick, n); curv = curv * f[:, None]; thick = thick / f[:, None]
    _, bfl = efl_bfl(curv, thick, n); thick = torch.cat([thick[:, :-1], bfl[:, None]], 1)
    return curv, thick, n
def entrance_pupil(curv, thick, n):
    B = curv.shape[0]
    def h_at_stop(y0, u0):
        Y, U = paraxial(curv, thick, n, 0, y0, u0, upto=STOP); return Y[-1] + thick[:, STOP - 1] * U[-1]
    return h_at_stop(torch.zeros(B), torch.ones(B)) / h_at_stop(torch.ones(B), torch.zeros(B))
def launch(zep, fno, th_deg, px, py):
    """Rays through entrance-pupil points px, py (R,) or (B, R) at field angle th_deg (B,), or (B, R) for one angle per ray."""
    B = zep.shape[0]; px = T(px, DT); py = T(py, DT)
    if px.dim() == 1: px = px[None].expand(B, -1); py = py[None].expand(B, -1)
    R = px.shape[1]; th = torch.deg2rad(th_deg); th = th if th.dim() == 2 else th[:, None].expand(B, R); r = (0.5 / fno)[:, None]
    D = torch.stack([torch.zeros(B, R), torch.sin(th), torch.cos(th)], -1)
    P = torch.stack([px * r, py * r, zep[:, None].expand(B, R)], -1); t = (P[..., 2] + 1.0) / D[..., 2]
    return P - t[..., None] * D, D
def fib(n):
    k = torch.arange(n, dtype=DT) + 0.5; r = torch.sqrt(k / n); a = k * 2.399963229728653
    return r * torch.cos(a), r * torch.sin(a)
def evaluate(x, gidx, spec, variant='cemented', mtf=True, fingerprint=False, nray=64, freq_mode='image'):
    spec = T(spec, DT); fmm, fno, hf = spec[:, 0], spec[:, 1], spec[:, 2]
    curv, thick, n = build(x, gidx, variant); B, S = curv.shape; zep = entrance_pupil(curv, thick, n); d = 0.01
    tanh = torch.tan(torch.deg2rad(hf))
    FAIL = []
    def tr(fld_frac, px, py, w, record=False):
        O, Dd = launch(zep, fno, hf * fld_frac, px, py); P_, D_, ok_, H_, f_ = trace(curv, thick, n, O, Dd, w, return_fail=True)
        if record: FAIL.append(f_.sum(1))
        return P_, D_, ok_, H_
    P0, _, ok0, H0 = tr(0.0, [0, 0, 1, -1, 0, 0], [1, 0.70710678, 0, 0, 1, -1], 0, True)
    P7, _, ok7, H7 = tr(0.7, [0, 0, 0], [1, -1, 0], 0, True)
    P1, D1, ok1, H1 = tr(1.0, [0, 0, 0, d, -d, 0.0, 0.0, 1.0, -1.0], [0, d, -d, 0, 0, 0.5, -0.5, 0, 0], 0, True)
    my = D1[..., 1] / D1[..., 2]; mx = D1[..., 0] / D1[..., 2]
    PF = tr(1.0, [0], [0], 1)[0]; PC = tr(1.0, [0], [0], 2)[0]
    PF7 = tr(0.7, [0], [0], 1)[0]; PC7 = tr(0.7, [0], [0], 2)[0]
    desc = torch.stack([P0[:, 0, 1], P0[:, 1, 1], (P7[:, 0, 1] + P7[:, 1, 1]) / 2 - P7[:, 2, 1],
                        -(P1[:, 1, 1] - P1[:, 2, 1]) / (my[:, 1] - my[:, 2]), -(P1[:, 3, 0] - P1[:, 4, 0]) / (mx[:, 3] - mx[:, 4]),
                        (P1[:, 0, 1] - tanh) / tanh, efl_bfl(curv, thick, n, 1)[1] - efl_bfl(curv, thick, n, 2)[1], PF[:, 0, 1] - PC[:, 0, 1]], 1)
    valid = ok0.all(1) & ok7.all(1) & ok1.all(1)
    H = torch.stack([H0, H7, H1], 0).max(0).values * 1.05; c = curv; t = thick
    sag = lambda cc, h: cc * h * h / (1 + torch.sqrt(torch.clamp(1 - (cc * h) ** 2, min=1e-12)))
    marg = []
    for s in range(S - 1):
        glass = n[:, s, 0] > 1.0; h = torch.maximum(H[:, s], H[:, s + 1])
        edge = (t[:, s] + sag(c[:, s + 1], h) - sag(c[:, s], h)) * fmm; ctr = t[:, s] * fmm
        same = (c[:, s] - c[:, s + 1]).abs() < 1e-12                       # air between equal curvatures (C3-C4 gap): >= 0 is fine
        if s in (STOP - 1, STOP):
            # next to the iris: the glass may bulge through the opening (negative axial gap is allowed), but it must clear
            # the iris edge (beam height at the stop) and its own clear aperture by 0.1 mm
            hi = H[:, STOP]; e_iris = (t[:, s] + sag(c[:, s + 1], hi) - sag(c[:, s], hi)) * fmm
            air_m = torch.minimum(e_iris, edge) - LIM['air']
        else:
            air_m = torch.where(same, ctr, torch.minimum(ctr - LIM['air'], edge - LIM['air']))
        marg.append(torch.where(glass, torch.minimum(ctr - LIM['glass_centre'], edge - LIM['glass_edge']), air_m))
    marg.append((0.95 - (H * c.abs()).max(1).values) * 10)
    M = torch.stack(marg, 1); out = dict(desc=desc, margins=M, valid=valid & (M.min(1).values >= 0), rays_ok=valid, ray_fail=torch.stack(FAIL, 1).sum(1))
    # colour criteria, scaled to a full-frame-sized image (half-diagonal 21.63 mm)
    himg = fmm * tanh; ff = 21.63 / himg
    out['lat_colour_um'] = torch.stack([(PF7[:, 0, 1] - PC7[:, 0, 1]).abs(), (PF[:, 0, 1] - PC[:, 0, 1]).abs()], 1) * fmm[:, None] * 1000 * ff[:, None]
    foci = torch.stack([efl_bfl(curv, thick, n, w)[1] for w in (0, 1, 2)], 1) * fmm[:, None]
    out['axial_colour_dof'] = (foci.max(1).values - foci.min(1).values) / (4 * LAM_D_MM * fno ** 2)   # spread of d/F/C foci / total depth of focus
    gs = VARIANTS[variant]['glass_surf']
    vol = torch.stack([np.pi * ((torch.maximum(H[:, s], H[:, s + 1]) * fmm + 1.0) ** 2) * t[:, s] * fmm / 1000 for s in gs], 1)
    out['cost'] = (vol * PRICE[T(gidx, torch.long)]).sum(1); out['diam_mm'] = 2 * H.max(1).values * fmm
    if freq_mode == 'mm': FR = torch.tensor(MM_FREQS)[None].expand(B, -1)
    else: FR = (N_DIAG / (2 * fmm * tanh))[:, None] * torch.tensor(REL_FREQS)[None]
    out['freqs'] = FR
    if mtf:
        fx, fy = fib(nray); res = []
        for frac, sy in ((0.0, 1.0), (0.7, 1.0), (1.0, 0.5)):
            Ps, Ds, oks = [], [], []
            for w in (0, 1, 2):
                P, Dd, ok, _ = tr(frac, fx, fy * sy, w); Ps.append(P); Ds.append(Dd); oks.append(ok)
            res.append((torch.cat(Ps, 1), torch.cat(Ds, 1), torch.cat(oks, 1)))
        P, Dd, ok = res[0]; sl = Dd[..., :2] / Dd[..., 2:3]; p = P[..., :2] - P[..., :2].mean(1, keepdim=True); u = sl - sl.mean(1, keepdim=True)
        dz = -(p * u).sum((1, 2)) / (u * u).sum((1, 2)); out['focus_shift'] = dz
        nu_c = 1.0 / (LAM_D_MM * fno); q = torch.clamp(FR / nu_c[:, None], max=1.0); phi = torch.arccos(q)
        dl = 2 / np.pi * (phi - torch.cos(phi) * torch.sin(phi)); mt = []
        for P, Dd, ok in res:
            Q = (P[..., :2] + dz[:, None, None] * Dd[..., :2] / Dd[..., 2:3]) * fmm[:, None, None]
            Q = torch.where(ok[..., None], Q, torch.nan); Q = Q - torch.nanmean(Q, 1, keepdim=True)
            for ax in (1, 0):
                ph = 2 * np.pi * FR[:, None, :] * Q[..., ax:ax + 1]
                cs = torch.nanmean(torch.cos(ph), 1); sn = torch.nanmean(torch.sin(ph), 1); mt.append(torch.sqrt(cs ** 2 + sn ** 2) * dl)
        out['mtf'] = torch.stack(mt, 1)
    if fingerprint:
        pt = torch.linspace(-1, 1, 9); fp = []
        for frac in (0.0, 0.5, 0.7, 1.0):
            sy = 0.5 if frac == 1.0 else 1.0
            Pt = tr(frac, torch.zeros(9), pt * sy, 0)[0]; Ps = tr(frac, torch.tensor([0.25, 0.5, 0.75, 1.0]), torch.zeros(4), 0)[0]; Pc = tr(frac, [0], [0], 0)[0]
            fp += [Pt[..., 1] - Pc[:, :, 1], Ps[..., 0]]
        out['fingerprint'] = torch.cat(fp, 1) * fmm[:, None]
    return out
