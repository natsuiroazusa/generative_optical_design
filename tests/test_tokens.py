"""lens.tokens: exact round trip between the model's variables and token rows, for every element count; the split move."""
import os, numpy as np, pytest
from lens import tokens as TK, models, glass as TG, DATA


@pytest.mark.parametrize('N', [3, 4, 5, 6, 7, 8])
def test_round_trip_every_layout(N):
    M = models.get(N); rng = np.random.default_rng(10 + N); T = np.repeat(np.arange(M.NT), 3)
    X, G, T = M.random_designs(rng, len(T), T); X = M.canon(X, T)
    tok = TK.to_tokens(X, G, T, N); assert tok.shape == (len(T), N + 1, TK.NF)
    (X2, G2, T2, idx), = TK.from_tokens(tok).values()
    assert np.array_equal(idx, np.arange(len(T))) and np.array_equal(T2, T) and np.array_equal(G2, G)
    assert np.array_equal(X2, X)


def test_round_trip_real_lenses():
    V = np.load(os.path.join(DATA, 'verdicts18.npz'))
    tok = TK.to_tokens(V['X'], V['G'], V['T'], 6); (X2, G2, T2, _), = TK.from_tokens(tok).values()
    assert np.array_equal(X2, models.get(6).canon(V['X'], V['T'])) and np.array_equal(T2, V['T'])


def test_mixed_batch():
    rows = []
    for N in (4, 6, 7):
        M = models.get(N); rng = np.random.default_rng(N); X, G, T = M.random_designs(rng, 5, rng.integers(0, M.NT, 5))
        rows += list(TK.to_tokens(X, G, T, N))
    tok, mask = TK.pad(rows); out = TK.from_tokens(tok)
    assert sorted(out) == [4, 6, 7] and mask.sum() == 5 * (5 + 7 + 8)


def test_split_halves_power():
    M = models.get(6); rng = np.random.default_rng(3); X, G, T = M.random_designs(rng, 40, rng.integers(0, M.NT, 40))
    tok = TK.to_tokens(X, G, T, 6)
    for b in range(len(tok)):
        for e in range(6):
            s = TK.split(tok[b], e); N, cem, p = TK.structure(s); assert N == 7
            out = TK.from_tokens(s[None]); assert list(out) == [7]
            el = s[s[:, TK.K['kind']] == TK.ELEM]; nd = el[:, TK.K['nd']]
            ph = (nd - 1) * (el[:, TK.K['c_front']] - el[:, TK.K['c_back']])
            r = tok[b][tok[b][:, TK.K['kind']] == TK.ELEM][e]; ph0 = (r[TK.K['nd']] - 1) * (r[TK.K['c_front']] - r[TK.K['c_back']])
            assert np.isclose(ph[e], ph0 / 2) and np.isclose(ph[e + 1], ph0 / 2)


def test_structure_moves_decode():
    M = models.get(6); rng = np.random.default_rng(5); X, G, T = M.random_designs(rng, 60, rng.integers(0, M.NT, 60))
    tok = TK.to_tokens(X, G, T, 6); made = {'remove': 0, 'add': 0, 'cement': 0, 'uncement': 0}
    for b in range(len(tok)):
        for e in range(6):
            for name, r, n_expect in (('remove', TK.remove(tok[b], e), 5), ('cement', TK.cement(tok[b], e), 6),
                                      ('uncement', TK.uncement(tok[b], e), 6), ('add', TK.add(tok[b], e, int(TG.ALLOWED[0])), 7)):
                if r is None: continue
                N, cem, p = TK.structure(r); assert N == n_expect, name
                assert list(TK.from_tokens(r[None])) == [n_expect]; made[name] += 1
    assert all(v > 0 for v in made.values()), made
