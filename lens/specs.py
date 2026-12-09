"""lookjob9 shared plan: spec grid, back-focus groups, layout weights (cemented joints penalised), and the split of the
144 layouts over the GPU workers (the same split for the random-design bank and for the loop)."""
import numpy as np
from lens import model as F
FMM = [21, 24, 28, 35, 45, 50, 60, 75, 90, 105, 135]; FNO = [1.4, 1.8, 2.0, 2.8, 3.5, 4.5, 5.6, 8.0]
NGRP = len(F.BF_GROUPS)
CELLS = [(f, n, g) for f in FMM for n in FNO for g in range(NGRP)]          # 264 specs
JOINTS = np.array([sum(c) for c, p in F.TOPOS])                             # cemented joints per layout
def layout_weight(floor=1 / 8):
    """Share of starts a layout gets in the loop: halved per cemented joint, never below `floor` (so every layout is
    still sampled and the census stays complete)."""
    return np.maximum(0.5 ** JOINTS, floor)
def assign(W, w=None, layouts=None):
    """Greedy balanced split of the layouts (default: all 144) over W workers by expected work (layout weight). Deterministic."""
    w = layout_weight() if w is None else np.asarray(w, float); load = np.zeros(W); out = [[] for _ in range(W)]
    for t in sorted(range(F.NT) if layouts is None else layouts, key=lambda t: (-w[t], t)):
        k = int(np.argmin(load)); out[k].append(t); load[k] += w[t]
    return [sorted(o) for o in out]
def hf_of(f): return np.degrees(np.arctan(21.63 / np.asarray(f, float)))
def spec5(f, fno, grp):
    """Spec rows (f mm, f-number, half field, back focus low, high) for back-focus group grp (0, 1, 2)."""
    f = np.asarray(f, float); fno = np.broadcast_to(np.asarray(fno, float), f.shape); g = np.broadcast_to(np.asarray(grp, int), f.shape)
    lo = np.array([F.BF_GROUPS[i][0] for i in g.ravel()]).reshape(f.shape); hi = np.array([F.BF_GROUPS[i][1] for i in g.ravel()]).reshape(f.shape)
    return np.stack([f, fno, hf_of(f), lo, hi], -1)
def group_of_spec(S):
    """Back-focus group index of 5-column spec rows (from the low bound)."""
    return np.searchsorted(np.array([25.0, 38.0]), np.asarray(S, float)[:, 3] + 1e-9).astype(int)   # float64: in float32, 25 + 1e-9 == 25 (lookjob9 bug)
