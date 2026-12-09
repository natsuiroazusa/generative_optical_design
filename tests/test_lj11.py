"""Bar lj11 (lookjob11): weighted wavelengths reduce to the old MTF with equal weights; the f/16 iris check rejects a
front-stop lens whose first surface pokes through the open iris and keeps a mid-stop one; the new outputs exist."""
import os, numpy as np
from lens import models, DATA

V = np.load(os.path.join(DATA, 'verdicts18.npz')); NAMES = list(V['names'])


def _row(name):
    i = NAMES.index(name); return V['X'][[i]].astype(float), V['G'][[i]].astype(int), V['T'][[i]].astype(int), V['S'][[i]].astype(float)


def test_lj11_weights_iris_outputs():
    F = models.get(6); old = F.BAR_NAME
    try:
        F.BARS['_t_eq'] = dict(F.BARS['lj10'], wl_w=(1, 1, 1)); F.BARS['_t_noiris'] = dict(F.BARS['lj11'], iris=None)
        X, G, T, S = _row('rep-e')
        F.set_bar('lj10'); m0 = F.evaluate(X, G, T, S, nray=256)['mtf']; F.set_bar('_t_eq'); m1 = F.evaluate(X, G, T, S, nray=256)['mtf']
        assert float((m0 - m1).abs().max()) < 1e-9
        F.set_bar('lj11'); o = F.evaluate(X, G, T, S, nray=128)
        assert bool(o['valid'][0]) and o['steep_el'].shape == (1, 6) and float(o['axial_colour_um'][0]) > 0 and 0 < float(o['cra_deg'][0]) < 60
        X, G, T, S = _row('f18-h')                                     # front stop, first surface through the open iris
        assert F.TOPOS[int(T[0])][1] == 0
        F.set_bar('_t_noiris'); assert bool(F.evaluate(X, G, T, S, nray=128)['valid'][0])
        F.set_bar('lj11'); assert not bool(F.evaluate(X, G, T, S, nray=128)['valid'][0])
    finally:
        F.set_bar(old)
