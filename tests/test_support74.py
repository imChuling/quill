from types import SimpleNamespace as NS

import numpy as np
import pytest

from desktop import support74 as s
from desktop.modal73 import Bank
from ui.bridge_session import clean_session


def test_repeated_tail():
    d = np.r_[np.full(50, -80.0), np.tile(-8 - 12 * np.arange(430) * 0.005, 5)]
    spec = s.estimate(d, 0.005)
    assert spec["free"] and abs(spec["rate"] - 12) < 0.3
    assert s.receiver({"support74": spec}, "mock").rate == spec["rate"]


@pytest.mark.parametrize("bad", [np.zeros(400), np.full(400, np.nan), np.ones(20)])
def test_empty(bad):
    assert s.estimate(bad, 0.01) is None
    assert s.receiver({"support74": {"version": 1, "rate": np.inf}}, "mock") is None
    assert "support_response" not in clean_session({"support_response": 1})
    assert clean_session({"support_response": True})["support_response"]


def scene(rate=12, kind="sustain"):
    age = np.arange(500) / s.FPS
    b = s.Actions(None)
    b.rows[0] = s.contour(
        4 * np.cos(2 * np.pi * 5 * age) - 15 + np.tanh((age - 0.5) * 8) * 3
    )
    t = s.Receiver(dict(rate=rate), None)
    g = NS(boundary=NS(goal=np.zeros(600)), player=NS(row=0), local_kind=kind)
    if kind == "impact":
        g.fall_db_s = 9
    return g, b, t


def test_separate_loss():
    for rate in [9, 35]:
        g, b, t = scene(rate, "impact")
        assert s.prepare(g, b, t, 71, 92, 0) is None and g.fall_db_s == 9
        u = s.prepare(g, b, t, 71, 92, 1)
        assert u.rate == g.fall_db_s == rate and not u.mode.any()
    slow = s.prepare(*scene(9), 71, 92, 1)
    fast = s.prepare(*scene(35), 71, 92, 1)
    assert slow.row == fast.row and slow.depth == fast.depth > 2
    assert np.max(abs(slow.mode - fast.mode)) > 0.01
    assert (s.follow(np.ones(128), 0.125) > 0.999).all()


def test_cycle():
    g, b, t = scene()
    b.cycle = (5, 4)
    u = s.prepare(g, b, t, 69, 88, 1)
    sr = 24000
    signal = 0.1 * np.sin(2 * np.pi * 440 * np.arange(sr) / sr)
    y = s.correct_cycle(signal, sr, u)
    assert np.array_equal(y[:3000], signal[:3000])
    assert np.max(abs(y)) < 0.14
    assert not s.correct_cycle(np.zeros_like(signal), sr, u).any()
    rms = np.mean(y.reshape(-1, 240) ** 2, 1)
    assert abs(np.fft.rfft(rms - rms.mean())).argmax() == 5


def test_sustained_phase_and_release():
    sr = 24000
    b = Bank(dict(version=1, modes=[[2.54, 0.2, 6, 5]]))
    u = s.prepare(*scene(), 69, 80, 1)
    x = 0.1 * np.sin(2 * np.pi * 440 * np.arange(sr) / sr)
    y = s.resonate(b, u, x, sr, 69, 80, 1)
    assert np.array_equal(y[:3400], s.resonate(b, u, x[:3840], sr, 69, 80, 1)[:3400])
    assert np.std((y - x)[16000:]) > 0.001
    assert np.array_equal(x, s.resonate(b, u, x, sr, 127, 80, 1))
    gain = s.release(12, sr)
    assert gain[0] == 1 and gain[-1] < 1e-6 and np.all(np.diff(gain) <= 0)
    p = s.tail_basis(sr, 69, tuple(b.modes), len(gain))
    assert p.snapshot(y, 200) is None
    a = p.snapshot(y, 12000)
    z = y[12000:13000].copy()
    out = z.copy()
    p.mix(a, z, 0)
    for i in range(0, len(out), 128):
        p.mix(a, out[i : i + 128], i)
    assert np.allclose(z, out) and z[0] == y[12000]
    assert np.max(abs(np.diff(z))) < 0.025
