"""Spot arm for lookjob17 round A (proposal of 2026-12-21; not yet run at scale): a spot ask (encoder) and a spot
prediction (head) bolted onto lens.seqgen15.Denoiser15 in 'additive' mode (the lookjob17 network: 1024 x 8, additive,
nq 40, lmax 18), both zero-initialised so a loaded lookjob17 network is unchanged until they learn.

  SpotEncoder  (B, 720) encoded landings (spot_labels: asinh(um / 8), NaN = failed ray) + per-field given mask (B, 5)
               -> (B, width), added to the network's condition vector (the same place round A adds the length and
               colour inputs). Rays of a field not given, or failed, enter as 0 with a per-ray valid flag (so 720 + 360
               + 5 inputs). Last layer zero-initialised.
  SpotHead     pooled hidden state (B, width) -> (B, 720) predicted landings. Last layer zero-initialised.
  spot_drop    training mask: spots given on P_GIVE = 30% of rows; within those, each field dropped a further 15%
               (rows left with no field become not-given). Rows without spot labels are never given.
  spot_loss    Huber on encoded landings, only fields NOT given to the encoder and rays that pass; weight LAM_SPOT 0.05
               (same order as lam_q 0.1 for the quality head).
Sampling: give the asked spots (e.g. a dragged corner spot, a tiny spot = zeros) with the given-mask; guidance as the
quality numbers (eps_none + w (eps_spot - eps_none)); in the small test only w = 1-2 was tried.

Integration sketch (Denoiser15.forward, additive branch):
    c = self.cond(torch.cat([spec, q * qm, qm, bv * bm, bm, te], 1))
    c = c + self.spot_enc(spot, spot_given)                       # new
    h = h + self.pos[...] + c[:, None]
  and with heads=True return also self.spot_head(pooled). Loss15: total += LAM_SPOT * spot_loss(pred, spot, given, has)."""
import torch, torch.nn as nn, torch.nn.functional as Fn

NF, NW, NR = 5, 3, 24; NSPOT = NF * NW * NR * 2; P_GIVE = 0.30; P_FIELD_DROP = 0.15; LAM_SPOT = 0.05


class SpotEncoder(nn.Module):
    def __init__(s, width, hidden=512):
        super().__init__(); s.net = nn.Sequential(nn.Linear(NSPOT + NSPOT // 2 + NF, hidden), nn.SiLU(), nn.Linear(hidden, width))
        nn.init.zeros_(s.net[-1].weight); nn.init.zeros_(s.net[-1].bias)

    def forward(s, spot, given):
        """spot (B, 720) encoded landings (NaN allowed), given (B, 5) bool per field."""
        B = spot.shape[0]; x = spot.view(B, NF, NW * NR, 2); ok = torch.isfinite(x).all(-1) & given[:, :, None]
        x = torch.where(ok[..., None], x, torch.zeros_like(x)).view(B, -1)
        return s.net(torch.cat([x, ok.view(B, -1).to(x.dtype), given.to(x.dtype)], 1))


class SpotHead(nn.Module):
    def __init__(s, width, hidden=512):
        super().__init__(); s.net = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, hidden), nn.SiLU(), nn.Linear(hidden, NSPOT))
        nn.init.zeros_(s.net[-1].weight); nn.init.zeros_(s.net[-1].bias)

    def forward(s, pooled): return s.net(pooled)


def spot_drop(has, gen=None):
    """(B, 5) bool given-mask: has (B,) bool rows with spot labels."""
    B = has.shape[0]; dev = has.device; r = lambda *sh: torch.rand(*sh, generator=gen, device=dev)
    g = (has & (r(B) < P_GIVE))[:, None] & (r(B, NF) >= P_FIELD_DROP)
    return g & g.any(1, keepdim=True)


def spot_loss(pred, spot, given, has):
    """Mean Huber over rays of fields not given, on rows with labels, where the ray passes."""
    B = spot.shape[0]; t = spot.view(B, NF, NW * NR * 2); p = pred.view(B, NF, NW * NR * 2)
    m = (has[:, None] & ~given)[..., None] & torch.isfinite(t)
    l = Fn.huber_loss(p, torch.nan_to_num(t), reduction='none', delta=1.0)
    return (l * m).sum() / m.sum().clamp(min=1)
