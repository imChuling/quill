from types import SimpleNamespace as NS

import numpy as np
import pytest

from desktop import flow75 as f, support74 as s
from ui.bridge_session import clean_session


@pytest.mark.parametrize("rate", [7.8, 30.0, 54.0])
def test_unforced_and_constant_input(rate):
    t = f.clock(150)
    assert max(f.innovation(-rate * t, rate)) < 1e-9
    assert np.allclose(f.innovation(np.zeros_like(t), rate), 1)
    db = -rate * t
    db[90:] += 6.0
    z = f.innovation(db, rate)
    assert np.argmax(z) == 90 and z[91:].max() < 1e-9


def ref(notes=5):
    t = f.clock(250 * notes)
    return NS(
        levels=-18.0 + 1.3 * np.sin(2 * np.pi * 5.1 * t) + np.sin(2 * np.pi * 1.3 * t),
        level_start=0.0,
        level_hop=0.004,
        hz=440.0 * 2 ** ((7 * np.sin(2 * np.pi * 5.1 * t)) / 1200),
        pitch_hop=0.004,
    )


def fit(n=5):
    r = ref(n)
    bank = NS(reference=r, meta=[dict(t_on=i, dur=1.0) for i in range(n)])
    actions = NS(cycle=None, rows=range(n), rate=30.0)
    return f.Motion(bank, actions)


def test_pitch_invariance():
    r = ref()
    a = f.pitch_residual(r, f.clock(250))
    assert np.std(a) > 2
    r.hz *= 2.56
    assert np.allclose(a, f.pitch_residual(r, f.clock(250)))
    r.hz[:] = np.nan
    assert not f.pitch_residual(r, f.clock(250)).any()


def test_fallback_and_passive():
    assert not fit(2).paths
    r = ref()
    r.levels = -11 - 12 * f.clock(len(r.levels))
    assert f.fragment(r, dict(dur=1.0, t_on=0.0), 12) is None
    r.levels[:] = np.nan
    assert f.fragment(r, dict(dur=1.0, t_on=0.0), 12) is None
    assert "flow_response" not in clean_session({"flow_response": 1})
    assert clean_session({"flow_response": True})["flow_response"]


def test_continuation():
    a = fit()
    x, rows = a.paths[1]
    assert rows[0] == 1 and len(set(rows[:5])) == 5
    assert len(x) >= 6 * f.FPS
    assert np.isfinite(x).all()
    assert np.std(x[-250:, 2]) > 2
    assert np.array_equal(x, fit().paths[1][0])
    assert np.max(np.abs(np.diff(x[:, 0]))) < 1


def state():
    return NS(support74=s.State(np.ones(1538) * 0.3, np.zeros(1538), 12, False, 1, 0))


def test_receiver_and_guard():
    m = fit()
    a, b = state(), state()
    for g, r in [(a, 9), (b, 40)]:
        f.attach(g, m, s.Receiver(dict(rate=r), None), 67, 1.0)
    assert a.flow75.rows == b.flow75.rows
    assert not np.allclose(a.flow75.db, b.flow75.db)
    g = state()
    f.attach(g, m, s.Receiver(dict(rate=9), None), 67, 0.0)
    assert not hasattr(g, "flow75")
    g.tech_vibrato = True
    f.attach(g, m, s.Receiver(dict(rate=9), None), 67, 1.0)
    assert not g.flow75.cents.any()


def test_attack_silence_and_splice():
    g = state()
    f.attach(g, fit(), s.Receiver(dict(rate=20), None), 71, 1.0)
    hz = np.ones(1538) * 440
    x = f.tune(hz, g.flow75)
    assert np.array_equal(hz[:40], x[:40])
    assert np.std(x[90:]) > 0.2
    sr = 24000
    t = np.arange(2 * sr) / sr
    w = 0.1 * np.sin(2 * np.pi * 440 * t)
    z = f.realize(w, sr, g.flow75)
    first = f.realize(w[: int(0.86 * sr)], sr, g.flow75)
    assert np.allclose(z[: int(0.65 * sr)], first[: int(0.65 * sr)])
    assert np.array_equal(w[:3500], z[:3500])
    assert np.max(abs(z)) < 0.17
    assert not np.any(f.realize(np.zeros_like(w), sr, g.flow75))
