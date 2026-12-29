"""Unrecorded-key transfer, using synthetic spectra and no private checkpoint."""
from contextvars import ContextVar
from types import SimpleNamespace
import json

import numpy as np
import pytest
import torch

from desktop import span


def table(monkeypatch, tmp_path, prior=None, num=6):
    note = np.repeat(np.arange(num),4)
    keys = 58 + 2*(note % 3)
    weights = np.ones((len(note),span.PARTS))
    weights[:,-1] = 0.
    db = -3.-.75*span.ORDER[None,:] - .22*(keys[:,None]-60.)
    obs = (note,keys,None,note,weights,db)
    monkeypatch.setattr(span,'observations',lambda *a:obs)
    path = tmp_path/'input.npz'
    np.savez(path,meta=json.dumps([dict(midi=63.)]))
    return span.learn(None,None,path,prior)


def test_support_and_sparse_capture(monkeypatch, tmp_path):
    assert table(monkeypatch,tmp_path,num=4) is None
    q = table(monkeypatch,tmp_path)
    assert not q['learned'] and q['keys']==[58,60,62,63]
    w = np.array(q['support'])
    assert np.max(w[[38,40,42,43]])==0
    assert w[41,0] > w[56,0] > 0
    assert not w[:,-1].any()
    assert w[-1,6]==0
    assert set(q)=={'version','learned','keys','shape','support'}


def test_checkpoint_and_bad_data(monkeypatch,tmp_path):
    f=tmp_path/'net.npz'
    shapes=[(32,19),(32,),(16,32),(16,),(1,16),(1,)]
    params={f'w{i}':np.zeros(shape) for i,shape in enumerate(shapes)}
    np.savez(f,**params)
    assert table(monkeypatch,tmp_path,f)['learned']
    params['w1'][4]=np.nan
    np.savez(f,**params)
    with pytest.raises(ValueError):
        span.parameters(f)
    q=table(monkeypatch,tmp_path)
    q['support'][2][0]=1.1
    with pytest.raises(ValueError):
        span.KeyResponse(q,None)


def test_key_isolation_and_gain(monkeypatch,tmp_path):
    q=table(monkeypatch,tmp_path)
    state=ContextVar('receiver',default=None)
    ctx=SimpleNamespace(state=state,neutral=.25,beta=torch.ones((3,18)),
                        touch=ContextVar('vel',default=90))
    hook=span.KeyResponse(q,ctx)
    f=torch.full((1,90,1),440*2.**(-8/12))
    h=torch.ones(1,90,32)
    h[:,:,3]=0.
    amp=torch.ones_like(f)
    noise=amp.clone()
    out=amp,h,noise
    def play():
        return hook(None,(f,amp*.25),out)
    assert play() is out
    state.set((6,f))
    hook.key.set(60)
    assert play() is out
    token=hook.key.set(61)
    gain,changed,n=play()
    assert n is noise and torch.equal(changed[:,:9],h[:,:9])
    assert not torch.equal(changed,h)
    assert torch.equal(changed[:,:,3],h[:,:,3])
    assert torch.equal(changed[:,:,18:],h[:,:,18:])
    def energy(x):
        return x.norm(dim=-1,keepdim=True)/x.sum(-1,keepdim=True)
    torch.testing.assert_close(energy(h),gain*energy(changed))
    state.set((6,f*2))
    assert play() is out
    hook.key.reset(token)
    assert hook.key.get()==60

