"""The free 5-element lens model: lens/model.py's source with N = 5, built when this module is imported, so there is one
source and no generated copy on disk (this replaces lookjob9's make_free5c.py / free5c.py). Same optics, rules and
criteria; its own bar state (set_bar here does not change lens.model)."""
from lens import model as _m6
_A = 'N = 6; NV = 4 * N + 1; NV6 = NV; NMARG = 22'
_src = open(_m6.__file__).read()
assert _src.count(_A) == 1, 'lens/model.py changed: update the N = 6 line this module substitutes'
_src = _src.replace(_A, 'N = 5; NV = 4 * N + 1; NV5 = NV; NMARG = 20') + '\nevaluate5 = evaluate\n'
exec(compile(_src, _m6.__file__.replace('model.py', 'model.py[N=5]'), 'exec'), globals())
del _m6, _A, _src
