from types import SimpleNamespace as Obj
import numpy as np
from desktop.profile83 import periodic, boundary, Profile, FPS
from desktop.decision82 import Model, Observation, features
from ui.bridge_session import clean_session


def test_drift_dropout_and_real_cycles():
    t = np.arange(FPS) / FPS
    u = 10*np.sin(2*np.pi*5.5*t)+11*t
    for y in [np.ones_like(t), 50*t, np.where((t>.33)&(t<.67), np.nan, u),
              42*np.exp(-10*t), np.round(100*t/45)*45]:
        assert periodic(y) is None
    for y in (u, u+400):
        start, period, cents, quality = periodic(y)
        assert abs(FPS/period-5.5)<.3 and abs(cents-10)<1 and quality>.85


def edge(depth, hole=False, ratio=1):
    t = np.arange(500)/FPS-.8
    hz = 220*ratio*2**((t>=0).astype(float)/6)
    if hole:
        hz[abs(t)<.018] = np.nan
    return Obj(hz=hz, pitch_hop=1/FPS, levels=-21-depth*np.exp(-.5*(t/.024)**2),
               level_start=0,level_hop=1/FPS)


def test_edges_allow_unknown_and_reject_pitch_disagreement():
    for ratio in [1,2]:
        assert boundary(edge(2,ratio=ratio),.8,2)[0]=="join"
        assert boundary(edge(18,True,ratio),.8,2)[0]=="break"
        assert boundary(edge(8,ratio=ratio),.8,2) is None
    assert boundary(edge(1,True),.8,2) is None
    assert boundary(edge(1),.8,-2) is None
    assert boundary(edge(1),.01,2) is None


def profile(n):
    obs=[Observation(i,features(2,.4,0),1.,False,False,False,False,0.) for i in range(6)]
    t=np.arange(FPS)/FPS
    return Profile(Obj(art81=Obj(waves={},joins={},slides={},held=6,n=6),
        decision82=Model(obs), bank=Obj(reference=None),
        long_pitch={i:9*np.sin(2*np.pi*5.2*t) for i in range(n)}))


def test_weak_evidence_never_creates_style():
    p=profile(2)
    assert p.anchor is None and not p.waves
    p=profile(6)
    assert len(p.carrier)==6 and abs(p.anchor[0]-5.2)<.2
    g=Obj()
    q=Obj(step=2,elapsed=.4)
    j,s,w=p.plan(g,q,False,0,"on",None,None,None)
    assert not j and not s and w[1]>=.36
    assert abs(w[0].cycle.mean())<1e-6 and np.max(abs(w[0].cycle))<=35
    assert p.plan(Obj(),q,True,0,"edges",None,None,None)==(None,None,None)
    assert p.plan(Obj(tech_vibrato=True),q,True,0,"on",None,None,None)==(None,None,None)


def test_old_sessions_unchanged():
    assert "profile83" not in clean_session({"profile83":"false"})
    assert "profile83" not in clean_session({})
    assert clean_session({"profile83":True})["profile83"]

