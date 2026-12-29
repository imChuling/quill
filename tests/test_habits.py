"""Independent synthetic causality and state checks for the desktop branch."""
import json
from types import SimpleNamespace

import numpy as np

from desktop.behavior_model import BehaviorModel
from desktop.habits import Habits, read, features, signature
from desktop.receiver import Response
from ui.bridge_session import clean_session


def example(sign=1):
    rng=np.random.default_rng(29)
    c=rng.normal(size=(30,5)).clip(-1,1)
    y=rng.normal(size=(30,7))
    y[:,0]=sign*3*c[:,0]
    return BehaviorModel(y,c,[(i,i+1) for i in range(30)])


def test_conditional_accent_reverses_with_recorded_evidence():
    # Same pitches in the two performances, opposite emphasis on ascents.
    for sign in (-1,1):
        m=example(sign)
        h=Habits(m,None,np.ones((14,6))*.25)
        last=SimpleNamespace(values=m.mean,cue=None)
        a=h.expected(m,np.array([1,1,0,0,0]),last)
        b=h.expected(m,np.array([-1,1,0,0,0]),last)
        assert sign*(a[0]-b[0])>.5
        assert h.expected(m,np.array([1,1,0,0,0]),last)[0]==a[0]


def test_no_previous_action_or_pitch_at_first_note():
    c=np.array([.3,.5,0,0,0])
    x=features(c,None,np.zeros(6))
    assert not x[[5,6,7,11,12,13]].any()
    m=example()
    t,design,_=signature(m)
    assert t.shape==(14,6)
    np.testing.assert_allclose(design.mean(0),0,atol=1e-12)
    assert Habits.load(m,None) is None


def test_no_change_without_reliability():
    m=example()
    baseline=SimpleNamespace(adjust=lambda *args: (args[-2].copy(),args[-1].copy()))
    h=Habits(m,baseline,np.zeros((14,6)))
    last=SimpleNamespace(values=m.mean,cue=None)
    cost=np.zeros(30)
    z,r=h.adjust(m,m.cues[2],last,cost,np.zeros(7),m.residual)
    np.testing.assert_array_equal(r,m.residual)
    assert not z.any() and not cost.any()


def test_optional_table_validation(tmp_path):
    p=tmp_path/'habit_map.json'
    for w in ([],np.full((14,6),np.nan),np.full((14,6),1.01),np.ones((6,14))):
        p.write_text(json.dumps(dict(version=1,reliability=np.asarray(w).tolist())))
        assert read(p) is None
    p.write_text(json.dumps(dict(version=1,reliability=np.ones((14,6)).tolist())))
    assert read(p).shape==(14,6)
    assert 'habits' not in clean_session({'habits':'true'})
    assert clean_session({'habits':True})['habits']


def test_cached_contour_preserves_edges():
    t=np.arange(480)/250.
    for duration in [.26,.43,.62]:
        for slope in [-4.,4.]:
            a=Response(duration,0.,slope,0.,1.,habits=True).contour(t,t*0)
            assert np.max(abs(a))<=3.60001
            assert not a[t<.054].any() and not a[t>.71].any()
            assert slope*(a[73]-a[30])>0
