"""Build the GUI's curated library from a search's found*.npz (default: lookjob14's found14.npz).

    python gui/tools/build_library.py path/to/found14.npz gui/samples/lookjob14_picks.json

Per spec cell (focal length x f-number), up to 4 lenses: the soundest (fewest sound-form flags), then fewest elements,
then the highest MTF headroom; plus the fewest-element good lens of the cell. numpy only."""
import os, sys, json, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import optics as O, library as LB

src = sys.argv[1]; dst = sys.argv[2]; per = int(sys.argv[3]) if len(sys.argv) > 3 else 4
z = np.load(src, allow_pickle=False); tok, S, N, hd = z['tok'], z['S'], z['N'], z['headroom']
cells = {}
for i in range(len(tok)): cells.setdefault((round(float(S[i, 0]), 1), round(float(S[i, 1]), 2)), []).append(i)
out = []; t0 = time.time()
for (f, fno), ix in sorted(cells.items()):
    ix = sorted(ix, key=lambda i: (N[i], -hd[i]))[:40]; scored = []
    for i in ix:
        try:
            p = LB.tokens_to_prescription(tok[i], S[i]); L = O.Lens(p); fl = O.soundness(L)
        except Exception as e:
            continue
        bad = [x['key'] for x in fl if not x['ok']]; scored.append((len(bad), int(N[i]), -float(hd[i]), i, p, bad))
    if not scored: continue
    scored.sort(key=lambda r: r[:3]); pick = scored[:per]
    fewest = min(scored, key=lambda r: (r[1], r[0], r[2]))
    if fewest not in pick: pick.append(fewest)
    for nb, n_, h, i, p, bad in pick:
        p['name'] = f"{f:.0f} mm f/{fno:g}, {n_} el. ({p['layout']})"; p['group'] = f'lookjob14 good: {f:.0f} mm'
        p['source'] = f"{os.path.basename(src)}#{i}"; p['headroom_lj15'] = round(-h, 3); p['form_flags'] = bad
        out.append(p)
json.dump(out, open(dst, 'w', encoding='utf-8'), indent=0)
print(len(out), 'lenses from', len(cells), 'cells in', round(time.time() - t0), 's')
