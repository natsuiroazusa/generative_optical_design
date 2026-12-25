"""Round B network widening: a network trained without the asphere fields, loaded with LJ_ASPH=1, samples exactly the
same numbers (asphere fields held at 0). Each side runs in its own process because LJ_ASPH is read at import."""
import os, subprocess, sys, json, numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE = r'''
import sys, numpy as np, torch
from lens import seqgen as SG, seqgen15 as SQ, tokens as TK, models, specs as PL
path, mode = sys.argv[1], sys.argv[2]
rows = []
for N in (4, 6):
    M = models.get(N); rng = np.random.default_rng(N); X, G, T = M.random_designs(rng, 6, rng.integers(0, M.NT, 6)); rows += list(TK.to_tokens(X, G, T, N))
tok, _ = TK.pad(rows); S = PL.spec5(np.full(len(tok), 50.0), 2.8, np.zeros(len(tok), int))
if mode == 'save':
    torch.manual_seed(0); net = SQ.Denoiser15(width=32, layers=2, heads=2, mode='additive', nq=10)
    for p in net.parameters(): torch.nn.init.normal_(p, std=0.05)
    SQ.save_net(path, net.state_dict(), net.cfg, SG.Norm(tok), SG.QNorm(d=dict(mu=np.zeros(10), sd=np.ones(10))))
net, norm, qn, _ = SQ.load_net(path, device='cpu')
out, _ = SQ.sample(net, norm, qn, tok, S, want={}, bar=None, split=None, steps=6, seed=3)
np.save(path + '.' + mode + '.npy', out)
'''


def test_widened_net_samples_the_same(tmp_path):
    p = str(tmp_path / 'net.pt'); env = dict(os.environ, PYTHONPATH=ROOT)
    for mode, asph in (('save', '0'), ('wide', '1')):
        subprocess.run([sys.executable, '-c', CODE, p, mode], check=True, env=dict(env, LJ_ASPH=asph), cwd=ROOT)
    a, b = np.load(p + '.save.npy'), np.load(p + '.wide.npy')
    assert a.shape[-1] == 10 and b.shape[-1] == 14
    assert np.array_equal(a, b[..., :10]) and not b[..., 10:].any()
