"""The contrast hammer (lens/hammer.c) and its wrapper: it compiles, keeps a passing lens passing, and refuses what it
cannot take."""
import os, shutil, json
import numpy as np, pytest
from lens import api, hammer as H, pipeline as P

HERE = os.path.dirname(__file__)
EX = os.path.join(HERE, '..', 'examples', 'net19', '11_300mm_f4_5el.json')
has_cc = any(shutil.which(c) for c in ('cc', 'gcc', 'clang')) or bool(os.environ.get('CC'))
needs_cc = pytest.mark.skipif(not has_cc, reason='no C compiler')


def test_limits_of_the_app_version():
    assert H.length_limit(35) == pytest.approx(2.5 * 47.6) and H.length_limit(85) == pytest.approx(1.2 * 85) and H.length_limit(200) == pytest.approx(200)
    assert H.why_not(dict(focal_length=50, f_number=2.0, half_field_deg=23.4, sequence=[{'stop': True}])) == ''
    assert 'f-number' in H.why_not(dict(focal_length=50, f_number=22.0, half_field_deg=23.4, sequence=[{'stop': True}]))
    assert 'full-frame' in H.why_not(dict(focal_length=50, f_number=2.0, half_field_deg=10.0, sequence=[{'stop': True}]))


def test_hammer_only_with_network_19s_procedure():
    lens = api.load(EX)
    with pytest.raises(ValueError):
        P.finish(lens.N, lens.X[None], lens.G[None], np.array([lens.T]), np.asarray(lens.S, float)[None], procedure='lookjob17', finisher='hammer')


@needs_cc
def test_compiles_once():
    a = H.binary(); assert os.path.exists(a) and os.access(a, os.X_OK); assert H.binary() == a


@needs_cc
def test_a_passing_lens_stays_passing():
    lens = api.load(EX); assert H.judge(lens)[0]
    out, info = H.run(lens, seconds=2.0, seed=1, arm='G')
    assert info['passes'] is True and H.judge(out)[0]
    assert out.N == lens.N and out.layout == lens.layout                  # layout and element count never change
    if info['taken'] != 'start': assert info['contrast'] >= info['contrast_start'] - 1e-6
