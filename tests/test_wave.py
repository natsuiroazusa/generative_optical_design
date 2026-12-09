"""lens.wave: on a lens stopped down until aberrations vanish, the wave MTF must be the diffraction limit."""
import os, numpy as np
from lens import wave as WV, models, DATA, generator as G9, glass as TG


def test_diffraction_limit_at_f32():
    M = models.get(6); M.set_bar('lj10'); V = np.load(os.path.join(DATA, 'verdicts18.npz')); i = np.array([3])
    S = V['S'][i].astype(float).copy(); S[:, 1] = 32.0
    m = G9._np(WV.wave_mtf(6, V['X'][i], V['G'][i], V['T'][i], S, grid=40, wavelengths=(0,)))[0, :2]
    FR = np.array([10.0, 20.0, 30.0, 40.0]); q = FR * TG.LAM_D_MM * 32.0; phi = np.arccos(q)
    dl = 2 / np.pi * (phi - np.cos(phi) * np.sin(phi))
    assert np.allclose(m, dl[None], atol=0.01)
