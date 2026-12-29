"""Counterexamples and MIDI history invariants for the opt-in path."""

from types import SimpleNamespace as S
import numpy as np
import pytest

from desktop.gesture_clock import GestureClock, Body, AGE
from desktop.sequence_clock import SequenceClock, carry, runs
from tests.test_gesture_clock import bank


@pytest.mark.parametrize("hop", [0.005, 0.01])
def test_staircase_transposition_and_drift(hop):
    p = np.repeat([60.0, 62.0, 64.0, 66.0, 68.0], round(0.10 / hop))
    a, b = [runs(440 * np.exp2((p + offset - 69) / 12), hop) for offset in [0, 7]]
    assert len(a) == len(b) == 3
    np.testing.assert_allclose(np.asarray(a)[:, [0, 1, 3]], np.asarray(b)[:, [0, 1, 3]])
    assert a[0][0] == pytest.approx(0.1)
    assert [round(v[3]) for v in a] == [2, 2, 2]
    # A narrow return through 64–63–65 is ambiguous with wide vibrato.
    narrow = np.repeat([60.0, 62.0, 64.0, 63.0, 65.0], round(0.10 / hop))
    assert len(runs(440 * np.exp2((narrow - 69) / 12), hop)) == 1


@pytest.mark.parametrize("span", [0.25, 0.9, 1.6, 2.1])
def test_smooth_modulation_is_not_a_run(span):
    t = np.arange(0.0, 2.0, 0.005)
    for p in (
        4 * np.tanh((t - 1) * 9),
        span * np.sin(2 * np.pi * 5 * t),
        np.linspace(-6, 6, len(t)),
        np.full_like(t, np.nan),
    ):
        assert not runs(440 * np.exp2(p / 12), 0.005)


def test_level_only_and_impact_fallback():
    for ref in (None, S(levels=np.zeros(200), level_hop=0.005)):
        assert (
            GestureClock.fit(S(reference=ref), S(profiles={"sustain"}), include_sequence=True)
            is None
        )
    assert GestureClock.fit(bank(), S(profiles={"impact"}), include_sequence=True) is None


def test_predecessor_and_interruption():
    old, c = GestureClock.fit(bank(), S(profiles={"sustain"}, events=[]), include_sequence=True)
    before = old.choose(2, 0.095, 85)
    first = next(m for m in c.moves if m.start in c.follow)
    g = S(player=S(key_history=None), now=1.0)
    c.begin(g)
    c.last = first.start
    g.player.key_history = (None, 65, 1.0)
    g.now = 1.095
    c.begin(g)
    m = c.choose(2 * np.sign(c.follow[first.start].step), 0.095, 85)
    assert m is c.follow[first.start] and c.continued
    c.last = m.start
    g.player.key_history = (None, 67, 1.19)
    g.now = 1.28
    c.begin(g)
    assert c.pending is None and c.carry is None
    assert old.choose(2, 0.095, 85) is before


def test_pool_has_no_zero_padding_or_tail():
    curves = [np.minimum(3.0 * AGE[:n], 3.0) for n in (60, 78, 125, 135)]
    b = {i: Body(float(i), AGE[len(x) - 1], x) for i, x in enumerate(curves)}
    assert SequenceClock([], dict(list(b.items())[:2])).support is None
    c = SequenceClock([], b)
    assert len(c.support[0]) == 78
    t = np.arange(600) / 250
    y = np.zeros_like(t)
    c.develop(t, y.copy(), 250, b[2], y, {})
    assert y[145] > 0 and not y[:62].any() and not y[t >= b[2].duration].any()
    single = np.zeros_like(t)
    SequenceClock([], {}).develop(t, single.copy(), 250, b[2], single, {})
    np.testing.assert_array_equal(y[t >= 0.78], single[t >= 0.78])
    # The other notes rise. A measured decrescendo must still fall.
    down = Body(0.0, b[2].duration, -b[2].curve)
    y.fill(0.0)
    c.develop(t, y.copy(), 250, down, y, {})
    assert y.min() < 0 and y.max() == 0


def test_carry_is_target_local_and_causal():
    import torch
    from desktop.acoustics import FPS

    c = SequenceClock([], {})
    receiver = object()

    def apply(prev, trained):
        phase = torch.zeros((70, 8))
        g = S(clock=c, phase_response=phase, linked={"identity": True}, now=0.1, previous=prev)
        history = torch.ones_like(phase)
        history[round(0.1 * FPS) + 1 :] = -2
        c.carry = (receiver, 0.0, history)
        carry(g, trained)
        return g.phase_response

    assert not apply(-1, receiver).any()
    assert not apply(63, object()).any()
    effect = apply(63, receiver)
    assert 0.5 < float(effect[0, 0]) < 0.6 and not effect[round(0.14 * FPS) :].any()
    assert effect.min() >= 0
    c.reset()
    assert c.carry is None
