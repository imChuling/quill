from types import SimpleNamespace as S

import numpy as np
import pytest

from desktop.evolution import OFFSET, Evolution, Motion, advance, apply, measure, observe


@pytest.mark.parametrize("depth", [0.0, 14.0, 29.0])
def test_periodic_trend(depth):
    y = 5 + 70 * OFFSET + depth * np.sin(2 * np.pi * 5.6 * OFFSET + 0.3)
    d, h, _ = measure(y)
    assert d == pytest.approx(depth, abs=0.2)
    if depth:
        assert h == pytest.approx(5.6)
    assert measure(np.where(OFFSET < 0, 0, 55))[0] == 0


def source(key=69):
    t = np.arange(0, 12, 0.005)
    f = 440 * 2 ** ((key - 69) / 12 + np.sin(2 * np.pi * t * 5.6) * 17 / 1200)
    return S(
        reference=S(hz=f, pitch_hop=0.005),
        meta=[dict(t_on=i, midi=key, dur=1.8) for i in range(0, 12, 2)],
    )


def test_missing_and_transpose():
    a = source()
    m = Evolution.learn(observe(a))
    assert m.active == m.count == 6
    assert np.allclose(m.depth, Evolution.learn(observe(source(61))).depth)
    a.reference.hz[:1500] = np.nan
    assert Evolution.learn(observe(a)) is None
    assert observe(S()) == []
    assert len(observe(source(), end=1.6)) == 1
    assert np.isnan(observe(source(), end=1.6)[0].depth[-1])


def test_context_and_gap():
    _, h = advance(None, 60, 0.0)
    x, h = advance(h, 65, 0.24)
    y, h = advance(h, 60, 0.52)
    assert x[0] > 0 and y[0] < 0 and y[4] < 0
    assert not advance(h, 65, 2.0)[0].any()
    rows = [
        Motion(i, 65 + i % 3, z, np.full(8, v), np.full(8, 6.0), np.zeros(8, complex))
        for i, (z, v) in enumerate([(x, 20.0), (y, 8.0)] * 18)
    ]
    model = Evolution.learn(rows)
    assert model.estimate(x).min() > model.estimate(y).max() + 5
    assert model.confidence > 0
    assert Evolution.learn(rows[:10]).confidence == 0


def test_control_boundaries():
    m = Evolution.learn(observe(source()))
    p = S(evolution=m, key_history=None)
    g = S(now=0.0, local_kind="sustain")
    ctl = (np.full(1000, 440.0), np.linspace(0.0, 1.0, 1000), 250, None)
    d = S(slide=True, travel=0.28)
    assert apply(p, g, ctl, 69, 0.0, d) is ctl
    out = apply(p, g, ctl, 69, 1.0, d)
    assert out[1] is ctl[1] and np.array_equal(out[0][:88], ctl[0][:88])
    assert np.ptp(out[0][100:]) > 5
    assert np.isfinite(out[0]).all()
    g.local_kind = "pulsed"
    assert apply(p, g, ctl, 69, 1.0, d) is ctl


def test_wide_cycle_keep_phase_and_bound_generated_depth():
    d, rate, _ = measure(143 * np.sin(2 * np.pi * OFFSET * 5.8))
    assert d == 35.0 and rate == pytest.approx(5.8)
    m = Evolution.learn(observe(source()))
    p = S(evolution=m, key_history=None)
    g = S(now=0.0, local_kind="sustain")
    u = np.sin(2 * np.pi * 5.5 * np.arange(2000) / 250 + 0.37) * 80
    hz = 440 * np.exp2(u / 1200)
    ctl = (hz, np.ones(len(hz)), 250)
    out = apply(p, g, ctl, 69, 1.0, S(wave=0))
    assert g.linked["evolution_preserve"]
    assert np.corrcoef(1200 * np.log2(out[0] / 440), u)[0, 1] > 0.998
    assert np.allclose(m.clock(2000, 250)[1][:, :1750], m.native[1])
    for fps in [100, 250, 1000]:
        z = np.full(fps * 2, 440.0)
        o = apply(p, g, (z, z, fps), 69, 1.0, S())
        assert np.max(np.abs(1200 * np.log2(o[0] / 440))) < 35.01


def test_restored_wave_takes_precedence_over_initial_plan():
    p = S(evolution=Evolution.learn(observe(source())), key_history=None)
    g = S(now=0.0, local_kind="sustain", tech_vibrato=(4, 5.1, 72.0))
    hz = 440 * np.exp2(72 * np.sin(np.arange(1200) * 2 * np.pi * 5.1 / 250) / 1200)
    out = apply(p, g, (hz, hz, 250), 69, 1.0, S(wave=None))
    assert g.linked["evolution_preserve"]
    assert np.corrcoef(out[0], hz)[0, 1] > 0.998
