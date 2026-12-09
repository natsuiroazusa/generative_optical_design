"""Criteria and polish for the 5-element model: lens/criteria.py's source bound to lens.model5 (replaces core5c.py)."""
from lens import criteria as _c6
_A = 'from lens import glass as TG, model as F, basepolish as LC'
_src = open(_c6.__file__).read()
assert _src.count(_A) == 1, 'lens/criteria.py changed: update the import line this module substitutes'
_src = _src.replace(_A, 'from lens import glass as TG, model5 as F, basepolish as LC')
exec(compile(_src, _c6.__file__.replace('criteria.py', 'criteria.py[N=5]'), 'exec'), globals())
del _c6, _A, _src
