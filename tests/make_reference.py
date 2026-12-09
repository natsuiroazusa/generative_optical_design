"""Regenerate tests/data/reference.npz (only when a change to the optics or criteria is intended; say so in the commit).
Usage: TESSAR_DEVICE=cpu python tests/make_reference.py"""
import os, numpy as np
os.environ.setdefault('TESSAR_DEVICE', 'cpu')
from lens import model as F, generator as G9, DATA
F.set_bar('lj10'); V = np.load(os.path.join(DATA, 'verdicts18.npz'))
o = F.evaluate(V['X'], V['G'], V['T'], V['S'], nray=1024)
np.savez(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'reference.npz'),
         **{k: G9._np(o[k]) for k in ('desc', 'mtf', 'margins', 'valid', 'cost')})
print('wrote tests/data/reference.npz')
