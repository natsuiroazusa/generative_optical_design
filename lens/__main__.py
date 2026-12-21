"""Command line: python -m lens <command>

  check   PRESCRIPTION.json [--bar lj14r] [--rays 1024] [--json]   every check on one lens
  draw    PRESCRIPTION.json [-o lens.png]                          section with rays
  design  --f 50 --fno 2 --elements 6 [--layout "A B C | D E F"] [--network net.pt] [--n 64] [--keep 5] [--out DIR]
          candidates for a spec: network proposals (or random starts), polished and checked; writes the best as JSON + PNG
  layouts N                                                        the layouts of the N-element model
  glasses [TEXT]                                                   catalogue glasses (name, nd, vd, relative price)"""
import argparse, json, os, sys


def _table(rep):
    print(f"level: {rep['level'].upper()}   ({rep['elements']} elements, {rep['layout']}, {rep['spec']['focal_length']:.1f} mm f/{rep['spec']['f_number']:.2f}, "
          f"half field {rep['spec']['half_field_deg']:.1f} deg; bar {rep['bar']}, {rep['rays_per_field']} rays)")
    print(f"MTF headroom (worst figure / good floor): {rep['mtf_headroom']:.2f}")
    for c in rep['checks']:
        lim = ', '.join(f"{k.replace('_', ' ')} {v:.3g}" for k, v in c.items() if k not in ('check', 'value'))
        print(f"  {c['check']:32s} {c['value']:9.4g}   ({lim})")
    if 'relative_illumination_ev' in rep:
        ri = rep['relative_illumination_ev']
        print(f"  relative illumination (EV)       0.7 field {ri['field_07']:+.2f}, corner {ri['corner']:+.2f} (floor {ri['floor_corner']:+.2f}); "
              f"corner pupil {100 * ri['pupil_fraction_corner']:.0f}% open")
    print(f"  back focus {rep['back_focus_mm']:.2f} mm, length {rep['length_mm']:.1f} mm, glass cost {rep['glass_cost']:.1f} (relative)")
    if not rep['rays_traced']: print('  some rays fail to pass the lens')
    for r in rep['failed_rules']: print(f"  FAILS: {r['rule']} (margin {r['margin']:.3g})")
    for n in rep.get('notes', []): print(f'  note: {n}')


def main(argv=None):
    ap = argparse.ArgumentParser(prog='python -m lens', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('check'); a.add_argument('file'); a.add_argument('--bar', default=None); a.add_argument('--rays', type=int, default=1024); a.add_argument('--json', action='store_true')
    a = sub.add_parser('draw'); a.add_argument('file'); a.add_argument('-o', '--out', default=None)
    a = sub.add_parser('design'); a.add_argument('--f', type=float, required=True); a.add_argument('--fno', type=float, required=True)
    a.add_argument('--elements', type=int, required=True); a.add_argument('--layout', default=None); a.add_argument('--network', default=None)
    a.add_argument('--n', type=int, default=64); a.add_argument('--keep', type=int, default=5); a.add_argument('--out', default='designs'); a.add_argument('--seed', type=int, default=0)
    a = sub.add_parser('layouts'); a.add_argument('N', type=int)
    a = sub.add_parser('glasses'); a.add_argument('text', nargs='?', default='')
    args = ap.parse_args(argv)
    from lens import api
    if args.cmd == 'check':
        rep = api.check(api.load(args.file), nray=args.rays, bar=args.bar or api.BAR)
        print(json.dumps(rep, indent=1)) if args.json else _table(rep)
    elif args.cmd == 'draw':
        out = args.out or os.path.splitext(args.file)[0] + '.png'; api.draw(api.load(args.file), out); print(out)
    elif args.cmd == 'design':
        os.makedirs(args.out, exist_ok=True)
        res = api.design(args.f, args.fno, args.elements, layout=args.layout, n=args.n, network=args.network, seed=args.seed)
        counts = {k: sum(r['level'] == k for _, r in res) for k in ('good', 'look', 'valid', 'invalid')}
        print(f"{args.n} starts ({'network ' + args.network if args.network else 'random'}): " + ', '.join(f'{v} {k}' for k, v in counts.items()))
        for i, (lz, rep) in enumerate(res[:args.keep]):
            base = os.path.join(args.out, f'candidate_{i + 1}'); json.dump(lz.prescription() | dict(level=rep['level']), open(base + '.json', 'w'), indent=1)
            pic = _draw(api, lz, base + '.png'); print(f"{base}.json{pic}  {rep['level']}, headroom {rep['mtf_headroom']:.2f}, {lz.layout}")
    elif args.cmd == 'layouts':
        for i, nm in enumerate(api.layouts(args.N)): print(i, nm)
    elif args.cmd == 'glasses':
        from lens import glass as TG
        for i, g in enumerate(TG.CAT):
            if args.text.upper() in g['name'].upper():
                print(f"{g['name']:12s} nd {g['nd']:.5f}  vd {g['vd']:5.1f}  price {g['price']:.1f}{'   (not in the search set)' if TG.CUT[i] else ''}")


def _draw(api, lz, path):
    """The lens picture where matplotlib is installed (pip install "lens[plot]"); the JSON is written either way."""
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        return ' (no picture: matplotlib not installed)'
    api.draw(lz, path); return ' + .png'


if __name__ == '__main__':
    sys.exit(main())
