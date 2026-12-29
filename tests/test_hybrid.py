"""Synthetic controls. Does not need research weights, ports or an audio device."""
from types import SimpleNamespace

import numpy as np
import pytest

from desktop.hybrid import Body, next_valid_row, receiving_depth
from desktop.hybrid_capture import analyze, relative_pitch


def note(f, sr=24000):
    t = np.arange(sr)/sr
    hz = f*2**((20*np.sin(2*np.pi*6*t))/1200)
    phase = 2*np.pi*np.cumsum(hz)/sr
    x = .25*np.sin(phase)+.14*np.sin(phase*2+.25)
    return x,dict(midi=69+12*np.log2(f/440),dur=.9,t_on=.05,level_db=-15,note_idx=0)


def test_cents_transfer_not_source_frequency_or_level():
    a,m = note(440)
    b,n = note(660)
    u,v = relative_pitch(a,24000,m),relative_pitch(.1*b,24000,n)
    assert len(u)==len(v)==225
    assert np.corrcoef(u,v)[0,1]>.99
    assert 12 < np.std(u) < 16
    assert not len(relative_pitch(np.zeros_like(a),24000,m))


def test_body_and_key_continuity():
    x,m = note(440)
    snap = dict(H_env=np.ones((64,4)), N_env=np.ones((32,4)),noise_centers_hz=np.geomspace(80,11000,32))
    def extract(a):
        return analyze(a,24000,np.full(250,440.),.004,[m],snap)
    data = extract(x)
    np.testing.assert_allclose(data["spectrum"],extract(.04*x)["spectrum"],atol=1e-6)
    assert data["spectrum"].shape==(1,32) and not len(data["depths"])
    assert not {"audio","reference_hz","note_idx","t_on","dur"}.intersection(data)
    with pytest.raises(ValueError):
        extract(np.zeros_like(x))
    voice = Body(data,24000)
    original = data["detail"].copy()
    key = voice.start(72,94,None,0,250)
    y = .1*np.sin(np.arange(24000)*2*np.pi*523.25/24000)
    start = key.color(y[:3840],np.full(40,523.25))
    full = key.color(y,np.full(250,523.25))
    assert np.isfinite(full).all()
    np.testing.assert_allclose(start[:3200],full[:3200],atol=1e-6)
    np.testing.assert_array_equal(original,data["detail"])
    assert np.argmax(abs(np.fft.rfft(full)))==523


def test_mapping_never_changes_break_class_and_needs_support():
    assert receiving_depth(23,np.arange(4),np.ones(11))==23
    for depth in (0.,6.,10.,10.1,17.,25.):
        for destination in (np.zeros(11),np.full(11,30.)):
            assert (receiving_depth(depth,np.arange(20),destination)>10)==(depth>10)


def test_silence_advances_only_the_cursor():
    phrase=SimpleNamespace(order=[3,0,1,2],quiet={0,1})
    p=SimpleNamespace(phrase=phrase,position=1,last_off=None)
    next_valid_row(p,1.)
    assert p.position==3 and phrase.order==[3,0,1,2]
