"""Receiver dynamics, isolated from user material and app storage."""
from contextvars import ContextVar
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from desktop.continuum import Continuum, DIMS, GRID, PARTS, coefficients, controls, learn


def profile():
    shape = np.tile(-np.arange(PARTS)*1.4-7., (len(GRID),1))
    shape[:,2] += np.sin(GRID)
    beta = np.zeros((*shape.shape,DIMS))
    beta[:,2,0] = 4.
    beta[:,3,1] = 3.
    beta[:,4,2] = 5.
    return dict(version=1,body=shape.tolist(),trust=np.ones_like(shape).tolist(),beta=beta.tolist())


def test_effort_distinct_from_pressure():
    note = np.repeat(np.arange(4),3)
    key = np.repeat([60,60,67,67],3)
    age = np.tile([.03,.1,.48],4)
    level = np.repeat([0,8,11,19],3)+np.tile([-3,1,2],4)
    x = controls(note,key,age,level)
    np.testing.assert_allclose(x,controls(note,key,age,level+32.))
    np.testing.assert_allclose(x[:6],x[6:])
    assert x[0,0]<0<x[3,0] and x[0,1]<0<x[2,1]


def test_fail_closed(tmp_path):
    p = profile()
    p['beta'][0][3][2]=float("inf")
    with pytest.raises(ValueError):
        Continuum(p,None)
    assert learn(None,None,None,{},tmp_path/'missing.npz') is None
    f=tmp_path/'weights.npz'
    np.savez(f,**{f'w{i}':np.zeros(10) for i in range(6)})
    with pytest.raises(ValueError):
        coefficients(GRID,None,f)


def rig():
    ac = SimpleNamespace(state=ContextVar("state", default=None),
                         touch=ContextVar("touch", default=94),neutral=.25)
    span = SimpleNamespace(acoustic=ac,key=ContextVar("key", default=60))
    model = Continuum(profile(),span)
    model.actions = ContextVar("action",default=None)
    return ac,model


def render(ac,model,count=160,pitch=60.,pressure=.25):
    f = torch.full((1,count,1),440.*2**((pitch-69.)/12))
    ac.state.set((6,f))
    h = torch.ones(1,count,32)
    h[:,:,6]=0.
    amp = torch.full_like(f,.48)
    noise = torch.full_like(f,.018)
    x,y,z=model(None,(f,torch.full_like(f,pressure)),(amp,h,noise))
    assert z is noise and torch.equal(y[:,:9],h[:,:9])
    assert torch.equal(y[:,:,6],h[:,:,6])
    assert torch.equal(y[:,:,PARTS:],h[:,:,PARTS:])
    def energy(a):
        return a.norm(dim=-1,keepdim=True)/a.sum(-1,keepdim=True)
    torch.testing.assert_close(energy(h)*amp, energy(y)*x)
    return y


def test_velocity_pressure_action_and_causality():
    ac,model=rig()
    ac.touch.set(50)
    soft=render(ac,model)
    ac.touch.set(115)
    hard=render(ac,model)
    assert soft[0,-1,2]<hard[0,-1,2]
    louder=render(ac,model,pressure=.55)
    assert hard[0,-1,3]<louder[0,-1,3]
    plan=torch.tensor([[.24],[0.],[1.]]).expand(3,200).clone()
    model.actions.set((plan,6,115))
    action=render(ac,model)
    assert action[0,-1,3]>hard[0,-1,3]
    plan[:,90:]=0
    torch.testing.assert_close(action[:,:90],render(ac,model,90))
    plan[1,:]=.35
    torch.testing.assert_close(hard,render(ac,model))


def test_fractional_pitch_and_pressure_continuity():
    ac,model=rig()
    a=render(ac,model,pitch=59.999,pressure=.24999)
    b=render(ac,model,pitch=60.001,pressure=.25001)
    assert torch.max((a-b).abs()) < .001
    model.motion=0.
    ac.touch.set(35)
    a=render(ac,model)
    ac.touch.set(115)
    torch.testing.assert_close(a,render(ac,model))

