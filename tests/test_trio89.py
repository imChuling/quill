"""Receiver and effort controls, independent of any private audio."""

from types import SimpleNamespace as N

import numpy as np
import torch
from desktop.body89 import Body, capture, doublet
from desktop.motion89 import Dynamics, Plan, AGES


def test_repeated_split_vs_pitch_change():
    sr = 16000
    t = np.arange(sr * 5) / sr
    a = np.sin(2 * np.pi * 490 * t)
    b = np.sin(2 * np.pi * 495.5 * t)
    assert doublet(a, sr) is None
    assert doublet(np.where(t < 2, a, b), sr) is None
    assert doublet(a + b, sr)["windows"] >= 4
    assert abs(doublet(a + b, sr)["gap"] - 5.5) < 0.3
    assert capture(None, a + b, sr, False) is None


def test_ring_prefix_and_frequency():
    sr = 16000
    t = np.arange(2 * sr) / sr
    x = np.sin(2 * np.pi * 440 * t).astype("float32")
    obj = Body(dict(version=1, pair=dict(hz=440.0, gap=6.0, ratio=0.75)))
    new = obj.ring(x, sr, 69, True)
    assert np.array_equal(new[:4000], obj.ring(x[:4000], sr, 69, True))
    assert np.array_equal(x[:140], new[:140])
    assert obj.ring(x, sr, 28, True) is x
    p = np.abs(np.fft.rfft(new * np.hanning(len(x))))
    assert p[874] > p[880] * 10 and p[886] > p[880] * 10
    assert 0.94 < np.std(new) / np.std(x) < 1.06
    assert Body({}).ring(x, sr, 69, True) is x


def test_bounded_colour():
    age = np.tile([0.04, 0.08, 0.15, 0.45], 6)
    keys = np.repeat(np.arange(64, 70), 4)
    ids = keys - 64
    db = np.tile(np.linspace(-3, -55, 18), (24, 1))
    db[age < 0.05, 1:4] += 5
    obs = (ids, keys, age, age * 0, np.ones_like(db), db)
    receiver = Body(capture(obs, None, None, False))
    h = torch.ones((1, 12, 18))
    time = torch.arange(12).view(1, -1, 1) / 20.0
    changed = receiver.spectrum(67, h, time)
    assert torch.isfinite(changed).all() and not torch.equal(h, changed)
    assert torch.allclose(h[..., 16:], changed[..., 16:])
    assert torch.all(abs(20 * torch.log10(changed / h)) < 2.4)
    assert torch.equal(receiver.spectrum(30, h, time), h)


def bank(sign):
    t = np.arange(1800) * 0.005
    levels = -28.0 + sign * 6 * np.sin(2 * np.pi * t / 1.2)
    return N(
        reference=N(levels=levels, level_start=0.0, level_hop=0.005),
        meta=[dict(t_on=i * 1.2, dur=1.1) for i in range(7)],
    )


def test_direction_and_offset_invariance():
    a = bank(1)
    x = Dynamics(a, False)
    a.reference.levels += 16
    y = Dynamics(a, False)
    other = Dynamics(bank(-1), False)
    u = x.plan(1, False, False, 0.7)
    v = y.plan(1, False, False, 0.7)
    assert np.allclose(u.target, v.target)
    assert not np.allclose(u.target, other.plan(1, False, False, 0.7).target)
    assert x.plan(1, False, True, 0.7) is None
    assert not Dynamics(N(reference=None), False).rows


def test_no_clip_or_dc_on_silence():
    plan = Plan(1, False, np.ones_like(AGES) * 6, 1.0, None)
    x = np.zeros(16000)
    plan.apply(x, 16000)
    assert not x.any()
    y = np.ones(32000) * 0.1
    plan.apply(y, 16000)
    assert np.isclose(20*np.log10(y.max()/.1), 3.7*.76, atol=1e-4)
    default=np.ones_like(y)*.1
    Plan(1,False,plan.target,.7,None).apply(default,16000)
    assert .1 < default.max() < .13
    assert y[0] == 0.1
    attack = Plan(1, False, None, 0.7, 0.025)
    orig = y.copy()
    attack.apply(y, 16000)
    assert np.array_equal(y[2400:], orig[2400:])


def test_continuous_drive_and_impact_have_different_mode_balance():
    s = 16000
    t = np.arange(2 * s) / s
    x = np.sin(2 * np.pi * 440 * t)
    tmodel = Body(dict(version=1, pair=dict(hz=440.0, gap=6.0, ratio=0.75)))

    def magnitude(impact):
        y = tmodel.ring(x, s, 69, impact)
        return abs(np.fft.rfft(y * np.hanning(len(y))))

    a, b = magnitude(False), magnitude(True)
    assert a[880] > 8 * a[892] > 0.1 * a[880]
    assert b[886] > 10 * b[880]


def test_short_dip_does_not_accumulate_into_gain_offset():
    d = Dynamics(bank(1), False)
    d.template[True] = np.zeros_like(AGES)
    pulse = np.zeros_like(AGES)
    pulse[10:15] = -10
    d.rows[1] = (True, pulse)
    z = d.plan(1, True, False, 0.7).target
    assert min(z) < -8 and max(abs(z[15:])) < 0.01
