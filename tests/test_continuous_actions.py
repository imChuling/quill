"""Negative controls and constraints for the 0.48 action index."""

from dataclasses import replace
from types import SimpleNamespace as S

import numpy as np
import pytest
import torch

from desktop.continuous_actions import (
    aligned,
    evolving,
    fallback,
    modulate,
    phrasing,
    proposals,
    response,
    supplemental,
    support,
)
from desktop.fidelity import turns
from desktop.motion import Event
from neural.perform import FPS


def make(change, gap=False, length=1.1):
    t = np.arange(0, length, 0.005)
    hz = 440 * np.exp2(change(t) / 12)
    if gap:
        hz[abs(t - 0.5) < 0.022] = 0
    db = -21 + 2 * (t > 0.5) - 3 * np.exp(-(((t - 0.5) / 0.02) ** 2))
    return S(hz=hz, pitch_hop=0.005, level_start=0.0, level_hop=0.005, levels=db)


def nav():
    return S(
        time=np.array([0.1, 0.86]), pitch=np.array([69.0, 71.0]), rows=np.array([0, 1])
    )


@pytest.mark.parametrize("step", [-4, -1, 1, 3])
def test_step_is_not_a_slide_or_a_new_note(step):
    ref = make(lambda t: step * (t >= 0.5))
    events = supplemental(ref, nav(), [])
    assert len(events) == 1 and events[0].span is None
    e = events[0]
    assert abs(e.step - step) < 0.01 and e.row in (0, 1)
    assert not supplemental(ref, nav(), [e])
    assert not supplemental(ref, nav(), [], [(0.2, 0.85)])
    assert supplemental(ref, nav(), [], [(0.15, 0.51)])
    direct = nav()
    direct.time[1] = 0.502
    assert not supplemental(ref, direct, [])
    router = S(extra=events, previous_event=None, router=S(meta=[dict(t_on=0.11)]))
    assert fallback(router, step, 0.42, 0) is e
    assert fallback(router, -step, 0.42, 0) is None


@pytest.mark.parametrize("kind", ["gap", "silence", "turn", "slide", "drift", "nan"])
def test_abstain(kind):
    f = dict(
        turn=lambda t: 0.65 * np.sin(2 * np.pi * 6 * t),
        slide=lambda t: 3 * np.clip((t - 0.42) / 0.16, 0, 1),
        drift=lambda t: t,
        nan=lambda t: t * np.nan,
    )
    ref = make(f.get(kind, lambda t: 2 * (t > 0.5)), kind == "gap")
    if kind == "silence":
        ref.levels[98:103] = -92
    assert not supplemental(ref, nav(), [])


@pytest.mark.parametrize("rate", [3.7, 4.5, 5.2, 6.0, 6.7, 7.8, 8.4])
@pytest.mark.parametrize("depth", [0.45, 0.65, 0.80, 1.0])
def test_repeated_pitch_returns_are_not_note_changes(rate, depth):
    ref = make(lambda t: depth * np.sin(2 * np.pi * rate * t + 0.3))
    assert not supplemental(ref, nav(), [])


def test_long_recording_cross_chunk():
    ref = make(lambda t: 2 * (t >= 30.0), length=65)
    events = proposals(ref.hz, ref.pitch_hop)
    assert len(events) == 1 and abs(events[0][0] - 30) < 0.01


@pytest.mark.parametrize("step", [-2, 1])
def test_fit_guard(step):
    ref = make(lambda t: step / (1 + np.exp(-56 * (t - 0.50))))
    event = Event(
        0, step, 0.4, 2.0, 0.03, np.linspace(1, 0, 46), 0.5, 69, 69 + step, 1.0, 0.18
    )
    a = aligned(event, ref)
    assert a is not None and a[0] == 1 and a[-1] == 0 and np.max(np.diff(a)) <= 0
    assert aligned(replace(event, span=None), ref) is None
    ref.hz[99] = 0
    assert aligned(event, ref) is None


def test_timbre_response_is_bounded_and_separate():
    v = support(make(lambda t: 2 * (t >= 0.5)), 0.5)
    assert v and 0 < v.confidence <= 1
    event = S(time=0.5)
    index = S(selected=event, accents={0.5: v})
    goal = np.zeros(int(FPS))
    g = S(
        previous=68,
        prior_db=0.0,
        boundary=S(goal=goal),
        linked=dict(voiced_join=0, voiced_slide=None),
    )
    phrasing(index, g, 1.0)
    assert 0 < goal.max() <= 1.65
    assert np.all(goal[:10] == 0) and not goal[-1]
    original = goal.copy()
    g.phase_response = torch.zeros(200, 8)
    response(g, None)
    assert not torch.any(g.phase_response)
    response(g, np.ones((4, 8)) * 5)
    assert 0 < torch.max(torch.abs(g.phase_response)) <= 1.05
    assert not torch.any(g.phase_response[-10:])
    np.testing.assert_array_equal(goal, original)


def test_delayed_turn_preserves_attack():
    t = np.arange(FPS * 2) / FPS
    raw = 52 * np.sin(2 * np.pi * 5 * t) * (1 + 0.12 * np.sin(2 * np.pi * t))
    turn = turns(raw)
    item = evolving(raw, turn)
    assert item is not None
    p = S(motion_index=S(runs={4: item}, turns={4: turn}))
    g = S(
        linked=dict(turn_row=4, turn_begin=0.22, recovered=True, measured_turn=True),
        tech_vibrato=(4, 5.0, 52.0),
    )
    ctl = (440 * np.ones(len(t)), None, FPS)
    f = modulate(g, ctl, p, 69, 1.0)[0]
    np.testing.assert_allclose(f[t <= 0.22], 440)
    c = 1200 * np.log2(f / 440)
    assert 40 < np.max(abs(c)) <= 75.001
    assert g.linked["run_cycles"] >= 3
    assert modulate(S(linked={}), ctl, p, 69, 1.0) is ctl
