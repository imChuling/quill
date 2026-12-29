"""Policy tests with the same marginals and different performing contexts."""
from types import SimpleNamespace as Obj
import numpy as np
import pytest

from desktop.decision82 import features, Model, Observation
from desktop.technique81 import apply
from ui.bridge_session import clean_session


def example(sign):
    obs, slides, joins, waves = [], {}, {}, {}
    for j in range(20):
        step = 2 if j%2 else -2
        yes = step == sign*2
        obs.append(Observation(j, features(step,0.4,0),1.,True,yes,yes,yes,0.32))
        if yes:
            slides[j]=joins[j]=Obj(step=step,row=j)
            waves[j]=(j,0.32,0.84)
    return Model(obs), Obj(slides=slides,joins=joins,waves=waves)


@pytest.mark.parametrize("sign",[-1,1])
def test_context_reverses_decisions_despite_equal_rates(sign):
    model, bank = example(sign)
    for step in (2,-2):
        q=Obj(step=step,elapsed=0.4)
        a,b,c,trace=model.plan(bank,q,True,0,"on")
        assert bool(a)==bool(b)==bool(c)==(step*sign>0)
        _,_,_,prior=model.plan(bank,q,True,0,"prior")
        assert prior["slide"]==0.5 and prior["join"]==0.5
        assert prior["ages"][0][1]==0.5
        assert trace["slide"]!=prior["slide"]


def test_risk_sets_and_late_onset():
    a=[Observation(i,features(2,.35,-2),1.4 if i>=10 else .48,False,False,False,i>=10,.72) for i in range(16)]
    m=Model(a)
    assert not m.tasks[.36][2] and len(m.tasks[.60][0])==6
    assert m.tasks[.90][2]==1 and not m.tasks['join'][1].size
    w=m.plan(Obj(waves={k:(k,.72,.97) for k in range(10,16)}),Obj(step=2,elapsed=.35),False,-2,"on")[2]
    assert w[1]==.90


def test_silence_and_midi_separation():
    model, bank=example(1)
    j,s,w,z=model.plan(bank,Obj(step=2,elapsed=.4),False,0,"on")
    assert j is s is None
    assert w and not z["joined"]
    assert Model([]).plan(Obj(),Obj(step=2,elapsed=.4),True,0,"on")[:3]==(None,None,None)


def test_legacy_manual_and_decay():
    for k in ["impact","pulsed"]:
        ctl = (np.ones(10),)
        g=Obj(local_kind=k)
        assert apply(Obj(art81=Obj()),g,ctl,61,Obj(),.1,1.,"on",policy="on") is ctl
        assert not hasattr(g,"decision82")


def test_session_and_features():
    assert clean_session({"decision82":True})["decision82"]
    assert "decision82" not in clean_session({"decision82":"false"})
    assert features(66-64,.5,2)==features(73-71,.5,2)
    assert features(2,.5,2)!=features(2,.5,-2)
    assert features(2,.5,2)!=features(2,.29,2)

