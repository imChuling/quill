"""Regression guards for relative, causal controls."""

from types import SimpleNamespace as S
import numpy as np
import pytest
from desktop.gesture_clock import (
    GestureClock,
    turns,
    project,
    approach,
    receiver,
    renewals,
)


def bank(pitch=66, gain=0.0):
    t = np.arange(0.0, 3.0, 0.005)
    p = pitch + np.tanh(3.8 * np.sin(2 * np.pi * 6 * t))
    db = gain - 19.0 + 3.0 * np.cos(2 * np.pi * 6 * t)
    return S(
        meta=[],
        reference=S(
            hz=440 * np.exp2((p - 69) / 12),
            pitch_hop=0.005,
            levels=db,
            level_hop=0.005,
            level_start=0.0,
        ),
    )


def clock(pitch=66, gain=0.0):
    return GestureClock.fit(bank(pitch, gain), S(profiles={"sustain": None}, events=[]))


def test_shelf_and_gain_invariance():
    a, b = clock(), clock(71, 7.0)
    assert len(a.moves) == len(b.moves) > 20
    for x, y in zip(a.moves, b.moves):
        np.testing.assert_allclose(x.curve, y.curve, atol=1.0e-6)
        np.testing.assert_allclose(x.approach, y.approach, atol=1.0e-6)
        assert abs(x.step - y.step) < 1.0e-5
        assert x.kind == "turn"


@pytest.mark.parametrize("kind", ["sine", "single", "flat", "missing", "narrow"])
def test_abstention(kind):
    t = np.arange(0.0, 3.0, 0.005)
    p = {
        "sine": 1.1 * np.sin(2 * np.pi * 6 * t),
        "single": 4.0 * np.tanh((t - 1.0) * 9.0),
        "flat": 0 * t,
        "missing": t * np.nan,
        "narrow": 0.3 * np.sin(2 * np.pi * 6 * t),
    }[kind]
    assert not turns(440 * 2 ** (p / 12), 0.005)


def test_pulse_is_not_a_pitch_change():
    t = np.arange(0.0, 2.0, 0.005)
    pitch = np.full_like(t, 440.0)
    level = -14.0 - 12.0 * np.cos(2 * np.pi * t / 0.14)
    assert not renewals(pitch, 0.005, np.zeros_like(t), 0.0, 0.005)
    events = renewals(pitch, 0.005, level, 0.0, 0.005)
    assert len(events) >= 8 and all(e[3] == 0 for e in events)


def test_rapid_control_bounded_and_rejoins():
    b = clock()
    g = S(
        local_kind="sustain",
        previous=65,
        linked=None,
        boundary=S(interval=0.13, goal=np.zeros(650)),
    )
    decision = S(slide=None, scoop=None)
    assert project(b, g, 67, 89, 250.0, 1.0, decision)
    assert g.linked["level_only"] and g.linked["fast_kind"] == "turn"
    assert abs(g.boundary.goal).max() <= 3.5 and not g.boundary.goal[75:].any()
    hz = np.full(500, 440 * 2 ** (-2 / 12))
    result = approach(g, (hz, None, 250.0), 67, 1.0)
    delta = 1200 * np.log2(result[0] / hz)
    assert -35 <= min(delta) < -1 and not delta[17:].any()
    assert not project(b, g, 67, 89, 250.0, 0.0, decision)
    assert not b.choose(2, 0.50, 90)
    assert not b.choose(0, 0.10, 90)
    assert not b.choose(-9, 0.12, 90)


def test_hold_stops_at_departure_and_ignores_free_impact():
    t = np.arange(0.0, 2.0, 0.005)
    z = bank()
    z.reference.hz = np.where(t < 0.73, 440.0, 554.0)
    z.reference.levels = -25.0 + 5.0 * t
    z.meta = [dict(t_on=0.0, midi=69, dur=1.8)]
    assert GestureClock.fit(z, S(profiles={"impact": None}, events=[])) is None
    c = GestureClock.fit(z, S(profiles={"sustain": None}, events=[]))
    assert 0.70 <= c.bodies[0].duration < 0.75
    g = S(
        local_kind="sustain",
        previous=-1,
        linked={"unified_at": 0.0, "unified_row": 0},
        boundary=S(interval=0.42, goal=np.zeros(750)),
    )
    assert project(c, g, 61, 84, 250, 1.0, S(slide=None, scoop=None))
    assert g.boundary.goal[150] > 0 and not g.boundary.goal[250:].any()


def test_receiver_requires_measured_partials():
    import torch
    from desktop.acoustics import PARTS

    g = S(
        force_curve=np.linspace(0, 1, 750),
        identity_drive=True,
        linked={"row": 1},
        previous=-1,
    )
    t = S(continuous=True, acoustic=None)
    receiver(g, t, 250)
    assert not hasattr(g, "phase_response")
    t.acoustic = S(beta=torch.ones((3, PARTS)))
    receiver(g, t, 250)
    assert g.linked["short_response"] and torch.max(abs(g.phase_response)) < 1.4
    other = S(**vars(g))
    t.acoustic = S(beta=-torch.ones((3, PARTS)))
    receiver(other, t, 250)
    torch.testing.assert_close(g.phase_response, -other.phase_response)
