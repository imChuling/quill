from types import SimpleNamespace as Obj
import numpy as np
import pytest

from desktop.touch84 import Touch, observe, render
from desktop.decision82 import features
from ui.bridge_session import clean_session


def reference(valley,step=2,level=0):
    t=np.arange(600)*.005-1.5
    return Obj(hz=330*2**(np.where(t<0,0.,step)/12),pitch_hop=.005,
               levels=-22+level-valley*np.exp(-.5*(t/.032)**2),level_start=0,level_hop=.005)


def test_observation_invariance():
    for depth,label in ((1,"connected"),(8,"unknown"),(18,"restart")):
        a=reference(depth)
        b=reference(depth,level=-15)
        b.hz*=2
        z,w,c=observe(a,1.5,2)
        np.testing.assert_allclose(z,observe(b,1.5,2)[0],atol=1e-8)
        assert c==label and 0<w<=1 and z[0]>z[-1]


def test_abstention():
    a=reference(0)
    assert observe(a,.04,2) is None
    assert observe(a,1.5,-2) is None
    a.hz[300]=np.nan
    assert observe(a,1.5,2) is None
    a=reference(20)
    a.hz[300]=np.nan
    assert observe(a,1.5,2)[2]=="restart"
    a.levels[300]=np.nan
    assert observe(a,1.5,2) is None


def sequence(sgn,n=30):
    rows=[]
    for i in range(n):
        k=2 if i%2 else -2
        z,w,c=observe(reference(16 if sgn*k>0 else 2,k),1.5,k)
        rows.append((i,features(k,.4,0),z,w,c))
    return Touch(rows)


def test_context_reverses_with_equal_marginals():
    a,b=sequence(1),sequence(-1)
    np.testing.assert_allclose(a.base,b.base)
    x=features(2,.4,0)
    assert a.weight>.8 and b.weight>.8
    assert a.estimate(x)[0]-b.estimate(x)[0]>8
    np.testing.assert_allclose(a.estimate(x,"stable"),b.estimate(x,"stable"))
    assert sequence(1,7).weight==0
    assert sequence(1,3).estimate(x) is None
    assert sequence(0).weight==0


@pytest.mark.parametrize("kind,joined",[("impact",True),("sustain",False),("pulsed",True)])
def test_respects_gap_and_free_actions(kind,joined):
    g=Obj(local_kind=kind,decision82=dict(joined=joined,step=2,elapsed=.38,past=0))
    sequence(1).plan(g,1.,"on")
    assert not hasattr(g,"touch84")


def test_receiver_separation_and_splice():
    t=np.arange(round(.16*44100))/44100
    y=.12*np.sin(2*np.pi*330*t)+.05*np.sin(2*np.pi*1650*t)
    plan=dict(db=[11,9,7,4,1,0],amount=1.,mode="on")
    def output(slope,free=False):
        x=y.copy()
        render(x,44100,64,plan,Obj(rate=35,free=free),(slope,1.,6),.2)
        assert np.isfinite(x).all() and max(abs(x))<.3
        assert np.array_equal(x[4500:],y[4500:])
        return x
    assert not np.array_equal(output(-.3),output(1.3))
    assert np.array_equal(output(1,True),y)
    plan["mode"]="energy84"
    assert np.array_equal(output(-.3),output(1.3))


def test_old_sessions():
    assert "touch84" not in clean_session({})
    assert "touch84" not in clean_session({"touch84":"true"})
    assert clean_session({"touch84":True})["touch84"]


def test_preserve_existing_attack_contrast():
    # A fast and a soft entry for the same planned transition should not
    # collapse onto the same absolute level.
    sr=44100
    t=np.arange(round(.16*sr))/sr
    plan=dict(db=[8,7,4,2,1,0],stable=[7,6,4,2,1,0],amount=1.,mode="on")
    contrast=[]
    for depth in (1,10):
        y=.19*np.sin(2*np.pi*220*t)*10**(-depth*np.maximum(0,1-t/.1)/20)
        x=y.copy()
        render(x,sr,57,plan,Obj(rate=30,free=False),(1.1,1.,8),.2)
        region=t<.102
        assert abs(10*np.log10(np.mean(x[region]**2)/np.mean(y[region]**2)))<.1
        contrast.append(10*np.log10(np.mean(x[t<.055]**2)))
    assert contrast[0]-contrast[1]>5
