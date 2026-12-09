"""lens.ghosts: the two-reflection path tracing on cases with known answers, and the per-design summary."""
import numpy as np, torch
from lens import ghosts as GH, models, specs as PL


def _plate(B=1, t=0.1, nglass=1.5, bfl=0.5):
    """A flat glass plate (surfaces 0, 1) followed by image distance bfl."""
    curv = torch.zeros(B, 2); thick = torch.tensor([[t, bfl]]).repeat(B, 1); n = torch.tensor([[nglass, 1.0]]).repeat(B, 1)
    return curv, thick, n


def test_flat_plate_ghost_keeps_its_height():
    curv, thick, n = _plate(); y, u = GH.ghost_ray(curv, thick, n, 0.1, 0, 1)
    assert torch.allclose(y, torch.tensor([0.1])) and torch.allclose(u, torch.zeros(1))
    y, u = GH.ghost_ray(curv, thick, n, 0.1, 1, 2)                  # sensor ghost off the plate's back face
    assert torch.allclose(y, torch.tensor([0.1])) and torch.allclose(u, torch.zeros(1))


def test_concave_reflection_matches_the_mirror_equation():
    """Surface 1 (curvature c, air on both sides) reflects parallel light, which then reflects off flat surface 0 and goes
    on to the image plane: the unfolded path after the curved mirror is d + d + img long, so the height there is
    y0 (1 + 2c (2d + img)) and the slope 2 y0 c (a concave c = -2 focuses after 0.25 and the height flips sign at 0.5)."""
    c, d, img, y0 = -2.0, 0.1, 0.3, 0.1
    curv = torch.tensor([[0.0, c]]); thick = torch.tensor([[d, img]]); n = torch.tensor([[1.0, 1.0]])
    y, u = GH.ghost_ray(curv, thick, n, y0, 0, 1)
    assert torch.allclose(y, torch.tensor([y0 * (1 + 2 * c * (2 * d + img))])) and torch.allclose(u, torch.tensor([2 * y0 * c]))
    assert abs(float(y) + y0) < 1e-12


def test_summary_on_real_designs():
    M = models.get(6); rng = np.random.default_rng(4); X, G, T = M.random_designs(rng, 200, rng.integers(0, M.NT, 200))
    S = PL.spec5(np.full(200, 50.0), 2.8, rng.integers(0, 3, 200)); ok = M.prescreen(X, G, T, S)
    i = np.flatnonzero(ok)[:50]; g = GH.ghosts(6, X[i], G[i], T[i], S[i])
    assert np.isfinite(g['worst']).all() and (g['worst'] > 0).all() and (g['radius_mm'] >= 0).all()
