import json
import numpy as np
import pytest

from desktop.articulation import Interpretation, Target, capture_scale, read_scale, request
from desktop.behavior_model import context
from ui.bridge_session import clean_session
from tests.test_behavior_model import make


def fixture(reverse=False, gap=.0):
    x = np.array([context(k,.4,gap) for k in [2,9,-2,-9]*6])
    y = np.array([3.,18.,3.,18.]*6)
    return Interpretation.estimate(x,np.arange(len(x))-1,y[::-1] if reverse else y)


def test_opposite_assignments_same_distribution():
    a, b = fixture(),fixture(True)
    assert np.array_equal(a.depths,b.depths)
    small,large = context(2,.4,0.),context(9,.4,0.)
    assert a.predict(small)<a.predict(large)
    assert b.predict(small)>b.predict(large)


def test_no_gap_and_relative_pitch():
    c = context(2,.2,0.)
    d = context(2,.2,.15)
    assert fixture().predict(c,c)==fixture(gap=.1).predict(d,d)
    p,q=make(),make(transpose=5,level=4)
    assert p.interpretation is not None
    assert p.interpretation.predict(c)==pytest.approx(q.interpretation.predict(c))


def test_receiver_does_not_change_behavior():
    m = fixture()
    c = context(2,.35,0)
    a = request(m,c,None,np.arange(5.),1.)
    b = request(m,c,None,np.arange(5.)+12,1.)
    assert a.rank==b.rank and a.depth!=b.depth
    assert not request(m,c,None,None,1.).adapted
    assert request(m,None,c,None,1.) is None
    assert request(m,c,c,None,0.) is None
    assert request(None,c,c,None,1.) is None


def test_sparse_or_invalid_profiles():
    assert make(broken=True).interpretation is None
    assert Interpretation.estimate(np.ones((9,5)),np.arange(9)-1,np.ones(9)) is None
    for invalid in (None,[],[1,2],[-1,2,3,4,5],[1,2,3,5,4],[1,2,3,4,float("nan")]):
        assert read_scale(invalid) is None
    assert read_scale([1,2,3,4,5]).shape==(5,)


def test_attack_is_local_smooth_and_bounded():
    sr=44100
    dry=np.ones(sr//4,dtype=np.float32)*.17
    target=Target(.8,18.,1.,True,10.)
    wet=dry.copy()
    target.realize(wet,sr,.02)
    assert np.max(abs(np.diff(wet)))<.001
    assert .39<np.min(wet/dry)<.95
    assert np.array_equal(wet[int(.09*sr):],dry[int(.09*sr):])
    for audio in (np.zeros_like(dry),dry[:25],dry*1.e-4):
        original=audio.copy()
        target.realize(audio,sr,.02)
        np.testing.assert_array_equal(audio,original)


def test_capture_scale_robust_to_gain_and_stereo(tmp_path):
    sr=8000
    y=np.ones(sr*4)
    f=tmp_path/"style.npz"
    rows=[dict(t_on=k*.5,dur=.5,note_idx=k) for k in range(8)]
    np.savez(f,meta=json.dumps(rows))
    for k in range(1,8):
        y[k*4000:k*4000+240]*=k/10
    a=capture_scale(y,sr,f)
    b=capture_scale(np.c_[y,y]*.5,sr,f)
    assert len(a)==5 and a[-1]>a[0]
    np.testing.assert_allclose(a,b,atol=1.e-5)


def test_opt_in_session_only():
    assert "articulation" not in clean_session({"version":1})
    assert "articulation" not in clean_session({"articulation":"true"})
    assert clean_session({"articulation":True})["articulation"] is True
