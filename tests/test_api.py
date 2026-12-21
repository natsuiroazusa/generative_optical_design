"""The plain interface (lens.api) and the command line: prescriptions round-trip, the examples pass, rule names line up
with the model's margins, and bad input gives clear errors."""
import json, os, subprocess, sys
import numpy as np, pytest
from lens import api, models

HERE = os.path.dirname(os.path.abspath(__file__)); EX = os.path.join(HERE, '..', 'examples')
# examples/lens_*.json: good under the rules of their time (lj14r); examples/lookjob17/: good under the default rules
EXAMPLES = [(f, 'lj14r') for f in sorted(os.listdir(EX)) if f.endswith('.json')] if os.path.isdir(EX) else []
EX17 = os.path.join(EX, 'lookjob17')
EXAMPLES += [(os.path.join('lookjob17', f), api.BAR) for f in sorted(os.listdir(EX17)) if f.endswith('.json')] if os.path.isdir(EX17) else []


@pytest.mark.parametrize('name,bar', EXAMPLES)
def test_examples_are_good_and_round_trip(name, bar):
    lens = api.load(os.path.join(EX, name)); rep = api.check(lens, nray=256, bar=bar)
    assert rep['level'] == 'good' and not rep['failed_rules'] and rep['mtf_headroom'] >= 1.0
    again = api.from_prescription(lens.prescription())
    assert again.N == lens.N and again.T == lens.T and (again.G == lens.G).all()
    assert np.allclose(api.check(again, nray=256, bar=bar)['mtf_headroom'], rep['mtf_headroom'], rtol=1e-3)   # prescriptions keep 4 decimals


def test_rule_names_match_margins():
    for N in (4, 8):
        for bar in ('lj11', 'lj14r'):
            F = models.get(N); F.set_bar(bar); rng = np.random.default_rng(N); T = np.arange(0, F.NT, max(1, F.NT // 6))
            X, G, T = F.random_designs(rng, len(T), T); S = np.repeat(np.array([[50., 2.8, 23.4, 15., 1e9]]), len(T), 0)
            M = F.evaluate(X, G, T, S, nray=16)['margins']
            assert all(len(api.rule_names(F, t, S[i])) == M.shape[1] for i, t in enumerate(T))


def _simple(**kw):
    p = dict(focal_length=50, f_number=4, sequence=[
        dict(radius_front=25.0, radius_back=-200.0, thickness=4.0, glass='N-SK16', air_after=3.0),
        dict(radius_front=-40.0, radius_back=22.0, thickness=1.5, glass='F2', air_after=2.0),
        dict(stop=True, air_after=2.0),
        dict(radius_front=80.0, radius_back=-30.0, thickness=3.5, glass='N-SK16')])
    p.update(kw); return p


def test_a_triplet_reads_and_reports():
    lens = api.from_prescription(_simple()); assert lens.N == 3 and lens.layout == 'A B | C'
    rep = api.check(lens, nray=64)
    assert rep['level'] in ('good', 'look', 'valid', 'invalid') and len(rep['checks']) >= 9
    assert 'relative_illumination_ev' in api.check(lens, nray=64, bar='lj17rfadi')     # the r rule sets have the light floor


def test_glass_by_index_and_errors():
    p = _simple(); p['sequence'][0]['glass'] = dict(nd=1.62, vd=60.3)
    lens = api.from_prescription(p); assert any('N-SK16' in n for n in lens.notes)
    p['sequence'][0]['glass'] = 'NOT-A-GLASS'
    with pytest.raises(ValueError, match='unknown glass'): api.from_prescription(p)
    q = _simple(); q['sequence'] = [s for s in q['sequence'] if not s.get('stop')]
    with pytest.raises(ValueError, match='stop'): api.from_prescription(q)


def test_command_line_check():
    if not EXAMPLES: pytest.skip('no examples')
    env = {**os.environ, 'TESSAR_DEVICE': 'cpu'}
    out = subprocess.run([sys.executable, '-m', 'lens', 'check', os.path.join(EX, EXAMPLES[0][0]), '--rays', '64', '--json'], capture_output=True, text=True, env=env, cwd=os.path.join(HERE, '..'))
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout)['level'] in ('good', 'look', 'valid', 'invalid')


def test_air_gaps_find_a_rim_crossing():
    """Two surfaces facing across an air space that cross near the rim: on the axis the gap is positive."""
    p = _simple(); p['sequence'][0].update(radius_back=-30.0, air_after=0.3); p['sequence'][1].update(radius_front=-28.0)
    g = api.air_gaps(api.from_prescription(p))
    first = [r for r in g if r['surfaces'] == (2, 3)][0]
    assert first['axis_gap_mm'] > 0 and first['min_gap_mm'] < first['axis_gap_mm']
