"""CPU checks of lens.seqgen15 (lookjob15's network) on the example lenses: both bar modes run forward and backward with
every loss term finite, guided sampling with infilling returns lenses of the asked structure, and net files round-trip.
Tiny sizes; run with TESSAR_DEVICE=cpu (about a minute)."""
import glob, os, numpy as np, pytest, torch
from lens import api, tokens as TK, seqgen as SG, seqgen15 as SQ


def _rows():
    rows, S = [], []
    for p in sorted(glob.glob(os.path.join(os.path.dirname(__file__), '..', 'examples', '*.json'))):
        L = api.load(p); rows.append(TK.to_tokens(L.X[None], L.G[None], np.array([L.T]), L.N)[0]); S.append(np.asarray(L.S, float))
    tok, _ = TK.pad(rows * 4, SG.L_MAX); S = np.array(S * 4)
    return tok, S


@pytest.mark.parametrize('mode', ['prefix', 'additive'])
def test_seqgen15_train_and_sample(mode, tmp_path):
    torch.manual_seed(0); tok, S = _rows(); n = len(tok); norm = SG.Norm(tok)
    Q = np.random.default_rng(0).normal(size=(n, SG.NQ)); Q[0, 2] = np.nan; qn = SG.QNorm(Q)
    bv, bm = SQ.bits(n, {'lj16': [np.ones(n), np.ones(n), np.arange(n) % 2], 'lj16r': None})
    D = SQ.prep15(tok, S, norm, Q, qn, bv, bm, np.arange(n) % 3 - 1, device='cpu')
    assert all(v.dtype != torch.float64 for v in D.values())
    net = SQ.Denoiser15(64, 2, 4, mode=mode).float(); assert all(p.dtype == torch.float32 for p in net.parameters())
    loss = SQ.Loss15(norm); g = torch.Generator().manual_seed(0); opt = torch.optim.Adam(net.parameters(), 1e-3)
    for _ in range(3):
        tot, parts = loss(net, D, torch.arange(n), g, lam_phys=0.03)
        assert torch.isfinite(tot) and set(parts) == {'eps', 'phys', 'q', 'pol'} and all(torch.isfinite(v) for v in parts.values())
        opt.zero_grad(); tot.backward(); opt.step()
    assert SQ.noise_loss(net, D, torch.arange(n), 0.3) > 0
    known = np.zeros(tok.shape[:2] + (SG.NC,), bool); known[..., SQ.GLS] = True
    out, h = SQ.sample(net, norm, qn, tok, S, steps=4, known=known, known_tok=tok, heads_at=0.5, snap_glass_at=0.3)
    assert out.shape == tok.shape and np.isfinite(out).all() and h.shape == (n, SQ.NOUT)
    assert (out[..., TK.K['kind']] == tok[..., TK.K['kind']]).all() and (out[..., TK.K['glass']] == tok[..., TK.K['glass']]).all()
    out2, _ = SQ.sample(net, norm, qn, tok, S, steps=4, split=None, bar=None, init_tok=tok, t0=0.4, snap_glass_at=0.2)
    assert np.isfinite(out2).all()
    p = str(tmp_path / 'net.pt'); SQ.save_net(p, net.state_dict(), net.cfg, norm, qn)
    net2, n2, q2, d = SQ.load_net(p, device='cpu'); assert d['cfg']['mode'] == mode and np.allclose(n2.mu, norm.mu)
    with torch.no_grad():
        a = net(D['x0'], D['kind'].long(), D['cem'], D['spec'], D['q'], D['qm'], D['bv'], D['bm'], torch.full((n,), 0.5, dtype=torch.float32), D['kind'] != TK.PAD)
        b = net2(D['x0'], D['kind'].long(), D['cem'], D['spec'], D['q'], D['qm'], D['bv'], D['bm'], torch.full((n,), 0.5, dtype=torch.float32), D['kind'] != TK.PAD)
    assert torch.allclose(a, b)
