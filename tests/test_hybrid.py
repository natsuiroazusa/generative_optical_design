"""lens.hybrid: a resin layer on a spherical glass surface instead of a glass asphere, against exact cases."""
import os, numpy as np, pytest
from lens import hybrid as HY, tokens as TK, models

REAL = os.path.join(os.path.dirname(__file__), '..', 'jobs', 'lookjob13', 'data', 'real13.npz')
needs_real = pytest.mark.skipif(not os.path.exists(REAL), reason='real-lens rebuilds not available (not distributed)')


def lens(a_front=(0.0, 0.0), a_back=(0.0, 0.0), S=(50.0, 2.8, 23.4)):
    """Two positive menisci around a stop; the aspheres go on the last one."""
    row = lambda kind, **k: [dict(dict(kind=kind), **k).get(n, 0.0) for n in TK.TOKEN_FIELDS[:10]] + [0.0] * 4
    t = np.array([row(TK.ELEM, c_front=1.2, c_back=0.7, thick=0.1, space=0.12, nd=1.8, vd=45.0), row(TK.STOP, space=0.1), row(TK.ELEM, c_front=-0.6, c_back=-1.3, thick=0.08, space=0.0, nd=1.7, vd=50.0)])
    t[2, 10:12], t[2, 12:14] = a_front, a_back; return HY.from_tokens(t, S)


def real(N=6):
    """Sharp real lenses of N elements in catalogue glass: the model's figures and the surface lists."""
    F = models.get(N); old = F.BAR_NAME; F.set_bar('lj17fa')
    try:
        Z = np.load(REAL, allow_pickle=True); X, G, T, ix = TK.from_tokens(Z['tokens'].astype(float))[N]; S = np.stack([Z['f'], Z['fno'], Z['hf'], np.full(len(Z['f']), 15.0), np.full(len(Z['f']), 1e9)], 1)[ix]
        o = F.evaluate(X, G, T, S, nray=256); m = F.mtf_score(o).numpy(); ok = o['rays_ok'].numpy() & (m[:, 0] > 0.6); t = TK.to_tokens(X, G, T, N); return m[ok], [HY.from_tokens(t[i], S[i]) for i in np.flatnonzero(ok)]
    finally: F.set_bar(old)


@needs_real
def test_surface_list_is_the_model():
    m, Ls = real(); assert len(Ls) >= 5
    f = np.array([HY.figures(L, 256) for L in Ls]); assert np.abs(f - m).max() < 0.01 and np.median(np.abs(f - m)) < 0.001       # F and C indices come from vd and dpgf here
    assert all(abs(HY.paraxial(L)[0] - 1) < 1e-6 for L in Ls)


def test_layer_of_the_same_glass_is_invisible():
    """Resin with the glass's own index: the sphere under it does nothing, so the plain swap is exact."""
    for a in (dict(a_front=(-0.4, 0.3)), dict(a_back=(0.5, -0.2))):
        L = lens(**a); N = HY.add_layers(L, dict(nd=1.7, vd=50.0)); (s, side, h), = N['layer']; assert side == (1 if 'a_front' in a else -1) and len(N['c']) == len(L['c']) + 1
        N['d'][s + side] -= N['d'][s]; N['d'][-1] = L['d'][-1]                                  # the layer takes the place of as much glass
        assert np.allclose(HY.figures(L), HY.figures(N), atol=1e-9) and abs(HY.paraxial(N)[0] - HY.paraxial(L)[0]) < 1e-9
        t = HY.thickness(N, s, side, HY.CARRY * h); q = HY.sag(0.0, L['a'][HY.faces(L)[0][0]], np.linspace(0, HY.CARRY * h, 200)); assert abs(t.min() - HY.T_MIN) < 1e-9 and np.allclose(np.ptp(t) / L['f'], np.ptp(q))


@needs_real
def test_swap_keeps_the_rays_and_the_layer_thin():
    """An asphere put on the last glass-air surface of a sharp real lens: the refitted layer brings the lens back."""
    _, Ls = real(); L = max(Ls, key=lambda q: HY.figures(q)[0]); s = L['el'][-1][1]; h = HY.clear(L, s); L['a'][s] = (0.03 / L['f'] / h ** 4, 0.0); a, b = HY.figures(L), HY.figures(HY.add_layers(L)); N = HY.swap(L); c = HY.figures(N)
    assert np.abs(c - a).max() < 0.02 and np.abs(c - a).max() <= np.abs(b - a).max(); r = HY.report(L, N); x, = r['layers']; assert abs(x['thinnest'] - HY.T_MIN) < 1e-6 and x['spread'] <= HY.EASY[1] + 5e-3 and r['kind'] == 'easy'


def test_layers_are_no_elements():
    """Elements, and with them every rule on them, stay as they were; cemented aspheres and stops carry no layer."""
    L = lens(a_front=(-0.4, 0.0), a_back=(0.5, 0.0)); N = HY.add_layers(L); assert len(N['layer']) == 2 and len(N['el']) == len(L['el']) and N['stop'] == L['stop']
    for (f0, b0), (f1, b1) in zip(L['el'], N['el']): assert np.allclose(N['n'][f1], L['n'][f0]) and L['c'][f0] == N['c'][f1] and L['c'][b0] == N['c'][b1]      # glass to glass
    front = lens(); front['a'][0] = (0.2, 0.0); assert HY.add_layers(front)['stop'] == front['stop'] + 1


def test_classes():
    L = lens(a_back=(0.05, 0.0)); N = HY.add_layers(L); a = N['a'].copy(); R = []
    for k in (1, 120, 600): N['a'] = a * k; HY.set_thickness(N); R.append(HY.report(L, N))
    assert [r['kind'] for r in R] == ['easy', 'hard', 'no'] and [r['over'] for r in R] == [[], [], ['slope']]
    assert R[0]['headroom'][2] < R[0]['headroom'][1] + 1e-3 and abs(HY.report(L, HY.add_layers(L), kelvin=0.0)['headroom'][2] - R[0]['headroom'][1]) < 1e-12
