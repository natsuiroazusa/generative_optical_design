"""Check the GUI's numpy optics against the package's own judge (lens.api.check, needs torch), and the polish / drag /
move code on a few library lenses.   python gui/tools/selftest.py [n]"""
import os, sys, json, time
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [HERE, os.path.dirname(HERE)]
os.environ.setdefault('TESSAR_DEVICE', 'cpu'); os.environ.setdefault('LENS_GLASS', 'lj11')
import numpy as np, optics as O, solve as SV, library as LB
lib = LB.load_samples(); n = int(sys.argv[1]) if len(sys.argv) > 1 else 12
pick = [lib[i] for i in np.linspace(0, len(lib) - 1, n).astype(int)]
try:
    from lens import api; have = True
except Exception as e:
    have = False; print('package judge not available (torch?):', e)
worst = 0.0
for p in pick:
    L = O.Lens(p); L.refocus(); m = O.metrics(L, 1024)
    line = f"{p['name'][:46]:46s} headroom {m['mtf_headroom']:.3f}"
    if have:
        r = api.check(api.from_prescription({k: v for k, v in p.items() if k != 'focus_shift_mm'}), bar='lj16', nray=1024)
        mine = [*m['mtf_fig']['0.0'], *m['mtf_fig']['0.7'], *m['mtf_fig']['1.0']]; ref = [c['value'] for c in r['checks'][:6]]
        d = float(np.max(np.abs(np.array(mine) - np.array(ref)))); worst = max(worst, d); line += f"  package {r['mtf_headroom']:.3f} ({r['level']}), max MTF diff {d:.1e}"
    print(line)
if have: print('largest MTF figure difference vs the package:', f'{worst:.1e}', 'OK (prescriptions are stored to 4 decimals)' if worst < 1e-4 else 'CHECK')
p = pick[len(pick) // 2]; L = O.Lens(p); t = time.time(); L2, log = SV.polish(L, iters=6); print('polish', log, f'{time.time() - t:.1f} s')
F = SV.features(L, 160); t = time.time(); L3, lg = SV.drag(L, 2, 'outer', 6, F[2]['outer'][6] * 0.85, max_steps=2); print('drag', lg['reached'], lg['why'], f'{time.time() - t:.1f} s')
for mv in ('split', 'remove', 'cement', 'uncement'):
    try: getattr(SV, 'move_' + mv)(p, 1); print(mv, 'ok')
    except ValueError as e: print(mv, 'not applicable:', e)
