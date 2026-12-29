"""Timbre-side acoustic response. Synthetic material only."""
from contextvars import ContextVar
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from desktop import acoustics as ac


def observed():
    ids = np.repeat(np.arange(12), 6)
    key = 65. + 2*(ids % 2)
    age = np.tile([.03,.06,.13,.24,.4,.78], 12)
    level = 6.*((ids//2)%3-1)
    db = np.full((len(key), ac.PARTS), -19.)
    db[:, 0] = -3.
    db[:, 1] += .57*level + 6*np.exp(-age/.065)
    db[:, 2] -= 5*(1.-np.exp(-np.maximum(age-.12,0)/.32))
    db[:, 3] += 3*(key-65)
    w = np.ones_like(db)/6.
    w[:, -1] = 0.
    return ids, key, age, level, w, db


def test_learn_separates_colour_and_level():
    profile = ac.fit(*observed())
    slopes = np.array(profile['beta'])
    assert slopes[0,1] > 3 and slopes[1,1] > 1 and slopes[2,2] < -1
    assert abs(slopes[0,3]) < .05
    assert profile['shape'][47][3] > profile['shape'][45][3] + 4.
    assert np.max(np.array(profile['trust'])[:,-1]) == 0
    assert not set(profile) - {'version','notes','pitches','beta','shape','trust'}


def test_insufficient_evidence():
    ids, key, age, level, w, db = observed()
    assert ac.fit(ids,key*0+50,age,level,w,db) is None
    assert ac.fit(ids,key,age,level,w*0,db) is None
    assert ac.fit(*(x[:18] for x in observed())) is None


def test_reject_corrupt_profile():
    profile = ac.fit(*observed())
    profile['shape'][4][0] = float('nan')
    with pytest.raises(ValueError):
        ac.AcousticResponse(profile, None, .25)


def test_keyboard_touch_transient_and_energy():
    clarity = SimpleNamespace(state=ContextVar('test_acoustic', default=None))
    model = ac.AcousticResponse(ac.fit(*observed()), clarity, .25)
    pitch = torch.full((1,180,1), 440.*2**(-4/12))
    loud = torch.full_like(pitch,.25)
    h = torch.full((1,180,30),.1)
    h[:,:,0] = .8
    h[:,:,7] = 0.
    out = (loud.clone(),h,torch.ones_like(loud)*.1)
    def render():
        return model(None,(pitch,loud),out)
    assert render() is out
    clarity.state.set((8,pitch))
    token = model.touch.set(43)
    a,soft,n = render()
    model.touch.reset(token)
    assert model.touch.get()==94
    model.touch.set(119)
    b,hard,m = render()
    assert n is m is out[2]
    assert torch.equal(soft[:,:11],h[:,:11])
    assert torch.equal(soft[:,:,7],h[:,:,7])
    assert torch.equal(soft[:,:,17:],h[:,:,17:])
    assert torch.all(hard[:,90:,1] > soft[:,90:,1])
    def energy(x):
        return x.norm(dim=-1,keepdim=True)/x.sum(-1,keepdim=True)
    torch.testing.assert_close(a*energy(soft),loud*energy(h))
    torch.testing.assert_close(b*energy(hard),loud*energy(h))
    clarity.state.set((0,pitch*2))
    assert torch.equal(render()[1],h)

