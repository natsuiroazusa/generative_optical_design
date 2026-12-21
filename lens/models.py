"""The free lens model and its criteria for any element count N (3 to 16).

lens/model.py is written for N = 6 but every part of it (layouts, variables, ray tracing, rules, margins) follows from
its constant N, so the model for another N is the same source with that line changed. get(N) builds it once per process
and registers it as lens.model_n{N}; criteria(N) does the same for lens/criteria.py bound to that model. N = 6 returns
lens.model / lens.criteria themselves. lens.model5 / lens.criteria5 (the 5-element model of lookjob8-10) give the same
numbers as get(5) / criteria(5) (tests/test_models.py).

Margin count: one per gap between consecutive surfaces (at most 2N) + 6 system rules + 3 element rules (lj10) + 1 back-focus
window = 2N + 10 (22 for N = 6, 20 for N = 5, as before)."""
import sys, types
from lens import model as _m6, criteria as _c6

N_MIN, N_MAX = 3, 16          # lookjob17: up to 16 (the trace and rules follow N; networks before lookjob17 cover 4-10)
_N_LINE = 'N = 6; NV = 4 * N + 1; NV6 = NV; NMARG = 22'
_LET_LINE = "LET = 'ABCDEFGH'[:N]"
_C_IMPORT = 'from lens import glass as TG, model as F, basepolish as LC'


def _build(name, path, src):
    mod = types.ModuleType(name); mod.__file__ = path; mod.__package__ = 'lens'
    sys.modules[name] = mod                                         # registered before exec, as a normal import would be
    try:
        exec(compile(src, path, 'exec'), mod.__dict__)
    except Exception:
        del sys.modules[name]; raise
    return mod


def get(N):
    """The free N-element model module (lens.model itself for N = 6)."""
    N = int(N)
    if N == 6: return _m6
    if not N_MIN <= N <= N_MAX: raise ValueError(f'element count {N} outside {N_MIN}..{N_MAX}')
    name = f'lens.model_n{N}'
    if name in sys.modules: return sys.modules[name]
    src = open(_m6.__file__).read()
    assert src.count(_N_LINE) == 1 and src.count(_LET_LINE) == 1, 'lens/model.py changed: update lens/models.py'
    src = src.replace(_N_LINE, f'N = {N}; NV = 4 * N + 1; NV{N} = NV; NMARG = 2 * N + 10')
    src = src.replace(_LET_LINE, "LET = 'ABCDEFGHIJKLMNOP'[:N]")
    return _build(name, _m6.__file__.replace('model.py', f'model.py[N={N}]'), src)


def criteria(N):
    """Residuals, acceptance, polish and verify for the free N-element model (lens.criteria itself for N = 6)."""
    N = int(N)
    if N == 6: return _c6
    name = f'lens.criteria_n{N}'
    if name in sys.modules: return sys.modules[name]
    get(N)
    src = open(_c6.__file__).read()
    assert src.count(_C_IMPORT) == 1, 'lens/criteria.py changed: update lens/models.py'
    src = src.replace(_C_IMPORT, f'from lens import glass as TG, basepolish as LC; import lens.models as _LM; F = _LM.get({N})')
    return _build(name, _c6.__file__.replace('criteria.py', f'criteria.py[N={N}]'), src)
