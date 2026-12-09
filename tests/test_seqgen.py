"""lens.seqgen: the sequence generator trains on mixed element counts and its samples decode into the models."""
import numpy as np
from lens import seqgen as SG, tokens as TK, models, specs as PL


def test_train_and_sample_mixed_counts():
    rows, specs = [], []
    for N in (4, 6, 7):
        M = models.get(N); rng = np.random.default_rng(N); X, G, T = M.random_designs(rng, 40, rng.integers(0, M.NT, 40))
        rows += list(TK.to_tokens(X, G, T, N)); specs.append(PL.spec5(np.full(40, 50.0), 4.0, rng.integers(0, 3, 40)))
    tok, _ = TK.pad(rows); S = np.concatenate(specs)
    gen = SG.SeqGen(tok, S, width=32, layers=2, heads=2); rng = np.random.RandomState(0)
    l0 = gen.step(64, rng); [gen.step(64, rng) for _ in range(30)]; l1 = gen.step(64, rng)
    assert np.isfinite(l0) and np.isfinite(l1)
    out = gen.sample(tok[::10], S[::10], steps=5)
    dec = TK.from_tokens(out); assert sorted(dec) == [4, 6, 7]
    for N, (X, G, T, ix) in dec.items():
        assert X.shape == (len(T), models.get(N).NV) and (G >= 0).all()


def test_quality_conditioning_and_glass_snap():
    """Quality numbers from a real evaluation condition the model; asking for a subset samples and decodes; an anomalous
    glass round-trips through (nd, vd, dpgf)."""
    from lens import glass as TG
    N = 5; F = models.get(N); C = models.criteria(N); F.set_bar('lj11'); rng = np.random.default_rng(1)
    X, G, T = F.random_designs(rng, 64, rng.integers(0, F.NT, 64)); S = PL.spec5(np.full(64, 50.0), 4.0, rng.integers(0, 3, 64))
    o = F.evaluate(X, G, T, S, nray=64); Q = SG.quality(F, C, o, S)
    assert Q.shape == (64, SG.NQ) and np.isfinite(Q).all()
    tok = TK.to_tokens(X, G, T, N); gen = SG.SeqGen(tok, S, Q, width=32, layers=2, heads=2)
    for _ in range(5): assert np.isfinite(gen.step(32, np.random.RandomState(0)))
    out = gen.sample(tok[:8], S[:8], steps=4, want=dict(mtf=-0.3, steep=-0.5), guidance=2.0)
    (Xs, Gs, Ts, ix), = TK.from_tokens(out).values(); assert (Gs >= 0).all() and len(Ts) == 8
    g = int(np.argmax(TG.DPGF)); assert TG.snap_glass3(TG.REF3[[g]])[0] == g or TG.CUT[g]
