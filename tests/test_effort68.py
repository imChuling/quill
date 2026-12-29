"""Channel separation and real-time boundary invariants."""

from types import SimpleNamespace as Obj
import numpy as np
from desktop.effort68 import observe, balance, Timing, Effort, AGES, shared
from ui.bridge_session import clean_session


def test_independent_channels_no_f0():
    t = np.arange(170) * 0.01
    v = np.sin(2 * np.pi * 5.2 * t)
    a = observe(-31 + 1.5 * v)
    b = observe(-11 + 1.5 * v)
    assert a.am and not a.tilt and np.allclose(a.level, b.level)
    c = observe(-20 + 0 * v, 3 * v)
    assert c.tilt and not c.am and not c.level.any()
    assert np.std(c.brightness) > 1
    assert not observe(-20 + 0 * v).am
    assert observe(np.full(60, np.nan)) is None


def test_held_constant_pitch_change_partial_ratio():
    sr = 24000
    t = np.arange(2 * sr) / sr
    phase = 2 * np.pi * 320 * t
    k = 0.42 * np.exp(0.45 * np.sin(2 * np.pi * 4.5 * t))
    wave = (np.sin(phase) + k * np.sin(phase * 3)) / np.sqrt(1 + k * k)
    rows = [dict(t_on=0, dur=2)]
    c = balance(wave, sr, np.full(201, 320.0), 0.01, rows)
    assert abs(np.nanmedian(c)) < 1e-4 and np.nanstd(c) > 2
    assert observe(np.full(200, -25.0), c).tilt


def test_censored_keys_do_not_count_as_absence():
    m = Timing([[0, 0], [0, 0], [1, 0.3]], [0.21, 1.4, 0.24], [np.inf, 0.34, 0.17])
    assert not m.risk[0].any()
    assert m.risk[1, :2].all() and not m.risk[1, 2:].any()
    assert m.hit[2, 0] and m.risk[2].sum() == 1
    m.adapt(shared([m]))
    p = m.predict((2, -0.5))[1]
    assert np.isfinite(p).all() and np.all((0 < p) & (p < 1))


def test_context_changes_incidence_and_short_takes_shrink():
    m = Timing([[2, -0.5], [-2, 0.5]] * 18, [1.0] * 36, [0.18, np.inf] * 18)
    beta = shared([m])
    assert m.adapt(beta).predict((2, -0.5))[1][0] > m.predict((-2, 0.5))[1][0]
    assert 0 < Timing([(1.0, 0.0)], [0.45], [0.2]).adapt(beta).offset < 1
    assert len(Timing([], [], []).adapt(beta).predict((0, 0))[1]) == len(AGES)


def test_action_bounds_and_guarded_attack():
    t = np.arange(500) * 0.004
    ref = Obj(
        levels=-20 + 6 * np.sin(4.5 * 2 * np.pi * t), level_hop=0.004, level_start=0
    )
    m = [dict(note_idx=0, t_on=0.0, dur=1.8, level_db=-20)]
    p = Obj(held_actions=Obj(rows=[0]), bank=Obj(meta=m, reference=ref))
    model = Effort(p)
    q = Obj(step=0, pace=0)
    a = np.full(760, -15.0)
    g = Obj(held_trace={}, boundary=Obj(goal=a))
    model.apply(q, g, 0.0)
    assert g.boundary.goal is a
    model.apply(q, g, 1.0)
    assert g.effort_report["am"]
    assert np.allclose(g.boundary.goal[:31], a[:31])
    assert (
        np.max(g.boundary.goal - a) <= 1.801 and np.min(g.boundary.goal - a) >= -3.351
    )
    assert np.all(a == -15) and abs(g.action_drive).max() <= 1.0
    assert np.all(g.boundary.goal[450:] == -15)
    g = Obj(boundary=Obj(goal=a))
    model.apply(q, g, 1.0)
    assert g.boundary.goal is a


def test_roundtrip():
    assert clean_session(dict(energy_motion=True))["energy_motion"]
    assert "energy_motion" not in clean_session(dict(energy_motion="true"))


def test_zero_time_capture_and_late_amplitude_motion():
    from desktop.effort68 import extract

    t = np.arange(0.01, 2, 0.005)
    db = -21 + (t > 1.0) * np.sin(2 * np.pi * 5.2 * t)
    ref = Obj(level_hop=0.005, levels=db, level_start=0.01)
    c = extract([dict(t_on=0.0, dur=2.0, level_db=-21.0)], ref)[0]
    assert c.am and 0.83 < c.entry < 1.17
