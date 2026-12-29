"""Causal action scheduling on controlled inventories."""

from types import SimpleNamespace as N
import numpy as np
import pytest
from desktop.sequence88 import Sequence, FPS


def inventory(positive=True):
    n = 12
    ids = np.arange(n)
    steps = np.tile([2, -2], n // 2)
    waves = {i: N(row=i) for i in ids}
    return N(
        ids=ids,
        steps=steps,
        edge=np.ones(n, bool),
        glide=np.full(n, positive),
        dur=np.ones(n),
        delay=np.where(steps == 2, 0.14, 9),
        waves=waves,
        starts=np.full(n, 0.14),
        chains={i: [N(depth=20, values=np.zeros(40))] for i in ids},
        slides={i: N(row=i, step=steps[i], glide=N(duration=0.16)) for i in ids},
        weights=lambda d: (steps == d["step"]).astype(float),
    )


def context(step=2):
    return N(decision82=dict(step=step, joined=True, elapsed=0.4), profile83={})


def test_require_real_neighbor():
    seq = Sequence(inventory())
    g = context(-2)
    p = N(previous_slide81=(2, 0.6), last_on=1.0)
    j, s, _ = seq.plan(p, g, None, None, None, "on")
    assert s is j and j.row == 3 and g.sequence88["consecutive"]
    assert seq.slide(context().decision82, np.ones(12), 2) is None
    assert seq.slide(g.decision82, np.ones(12), 11) is None
    assert Sequence(inventory(False)).slide(g.decision82, np.ones(12), None) is None


@pytest.mark.parametrize("condition", ["break", "detached", "wrong", "short"])
def test_no_glide(condition):
    seq = Sequence(inventory())
    g = context()
    if condition == "break":
        g.profile83["break_row"] = 3
    if condition == "detached":
        g.decision82["joined"] = False
    if condition == "wrong":
        g.decision82["step"] = 4
    if condition == "short":
        g.decision82["elapsed"] = 0.06
    j, s, w = seq.plan(N(), g, None, N(row=2), None, "on")
    assert j is None and s is None and w is None


def test_clock_and_ramp():
    e = inventory()
    seq = Sequence(e)
    g = context()
    wave = (e.waves[2], 0.25, 0.8)
    _, slide, plan = seq.plan(N(), g, None, None, wave, "on")
    assert plan[0].row == slide.row and plan[1] >= 0.16 + 0.062
    _, _, weak = seq.plan(N(), context(-2), None, None, wave, "clock88")
    assert weak[1] > plan[1]
    g.trajectory86 = {"wave": {"start": 70}}
    pitch = 440 + np.sin(np.arange(200) / 6)
    ctl = (pitch, None, FPS, None, None, None)
    result = seq.finish(g, ctl)
    assert np.array_equal(result[0][:71], pitch[:71])
    assert np.array_equal(result[0][135:], pitch[135:])
    assert np.any(result[0] != pitch)
    assert result[1:] == ctl[1:]


def test_bypass():
    seq = Sequence(inventory())
    for g, mode in [(context(), "off"), (N(decision82={}, held_restrike=True), "on")]:
        assert seq.plan(None, g, 1, 2, 3, mode) == (1, 2, 3)
        assert not hasattr(g, "sequence88")
    g = context()
    g.tech_slide = g.tech_vibrato = True
    assert seq.plan(N(), g, 1, 2, 3, "on") == (1, 2, 3)
