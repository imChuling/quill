"""Synthetic receiver checks, independent of private captures."""
import numpy as np
import torch

from desktop.receiver import Response, settle, spectral_slope
from desktop.excitation import Excitation
from ui.bridge_session import clean_session


def profile(slope=4.):
    return Response(.42, -1., slope, .17, 1., .015, -14.)


def test_multi_duration_response_preserves_entry_and_tail():
    t = np.arange(450)/250.
    up = profile().contour(t, np.zeros_like(t))
    down = profile(-4.).contour(t, np.zeros_like(t))
    assert abs(up).max() <= 3.6
    assert np.all(up[t < .054] == 0) and np.all(up[t > .71] == 0)
    for length in (.26, .38, .54):
        early, late = np.interp(np.array([.31,.66])*length, t, up-down)
        assert late > early


def test_inverse_uses_receiver_no_new_harmonics():
    x = torch.tensor([[[1.,0.,0.,0.]], [[1.,.5,.3,.3]], [[1.,.08,.01,0.]]])
    k = torch.arange(1,5,dtype=torch.float32)
    axis = torch.log2(k)
    ones = torch.ones(3,1,1)
    a = spectral_slope(x,k,axis,.25*ones,0*ones,ones,.1*ones)
    assert a[0].item()==torch.tensor(.1).item()
    assert a[1].item()!=a[2].item()
    assert (a-.1).abs().max() <= .244
    assert torch.equal((x*torch.exp2(a*axis))==0,x==0)


def test_context_is_scoped_across_sustain_and_next_note():
    hook = Excitation(8, 5)
    plan = torch.zeros(3, 60)
    plan[0,:12] = .25
    plan[2,:] = 1
    out = torch.ones(1,60,1),torch.ones(1,60,8),torch.ones(1,60,5)
    with hook.key(plan,0,90):
        classic = hook(None,None,out)
        with hook.key(plan,0,90,adaptive=True):
            new = hook(None,None,out)
            assert not torch.equal(new[1],classic[1])
            assert torch.equal(new[2],classic[2])
            assert torch.isfinite(new[1]).all()
        assert torch.equal(hook(None,None,out)[1],classic[1])
    assert hook.state.get() is None and not hook.adaptive.get()


def test_no_added_pitch_or_retroactive_edit():
    p = profile()
    hz = np.full(160,440.)
    ctl = hz,None,200
    curve = 28*np.sin(np.linspace(0,2*np.pi,48))
    assert p.pitch(ctl,69,2,curve,.4) is ctl
    altered = p.pitch(ctl,69,0,curve,.4)[0]
    assert np.max(np.abs(1200*np.log2(altered/440.)))<=16.01
    np.testing.assert_array_equal(altered[[0,-1]], [440.,440.])
    np.testing.assert_array_equal(ctl[0], hz)
    np.testing.assert_array_equal(p.pitch(ctl,69,0,np.zeros(48),.4)[0],hz)


def test_finite_no_noise_floor_boost_and_monotonic_limit():
    x = np.zeros(3200,dtype='f')
    np.testing.assert_array_equal(settle(x,16000,250,np.zeros(50),profile()),x)
    y = .03*np.sin(2*np.pi*440*np.arange(len(x))/16000)
    z = settle(y,16000,250,np.zeros(50),profile())
    assert np.isfinite(z).all()
    assert abs(z).max() < .043


def test_session_opt_in():
    assert 'receiver_response' not in clean_session({})
    assert 'receiver_response' not in clean_session({'receiver_response':'true'})
    assert clean_session({'receiver_response':True})['receiver_response']

