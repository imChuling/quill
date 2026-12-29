"""Adversarial pitch tracks and causal action tests for Connected accents."""

from types import SimpleNamespace as S

import numpy as np
import pytest

from desktop.action_chain import ActionChain, steps, returns
from desktop.gesture_clock import GestureClock, project


def recording(gain=0.0, transpose=0):
    hop = 0.005
    hz = 440 * np.exp2((np.repeat([0, 2, 4, 1, -1, 2, 0, 3, 1, -2, 0], 24) + transpose) / 12)
    db = np.repeat([-13, -16, -12, -19, -15, -18, -14, -15, -19, -11, -13], 24) + gain
    return S(meta=[], reference=S(hz=hz, levels=db, pitch_hop=hop, level_hop=hop, level_start=0.0))


def load(record):
    return GestureClock.fit(
        record, S(profiles={"sustain"}, events=[]), include_sequence=True, include_chain=True
    )


@pytest.mark.parametrize("hop", [0.003, 0.005, 0.005805, 0.01, 0.012])
def test_abstain(hop):
    t = np.arange(0, 2, hop)
    cases = [t * 7, np.zeros_like(t), np.full_like(t, np.nan), 5 * np.tanh(10 * (t - 0.6))]
    cases.extend(
        a * np.sin(2 * np.pi * f * t) for f in [4, 5, 6, 7, 8] for a in [0.72, 1.2, 1.6, 2.1]
    )
    for p in cases:
        hz = 440 * np.exp2(p / 12)
        assert steps(hz, hop) == [] and returns(hz, hop) == []


def test_asymmetric_repeating_excursion_and_missing_evidence():
    y = np.zeros(300)
    for i in range(40, 260, 44):
        y[i : i + 10] = -1.55
    notes = returns(440 * np.exp2(y / 12), 0.005)
    assert len(notes) == 5 and all(x[3] < 0 for x in notes)
    assert not returns(440 * np.exp2(y[:89] / 12), 0.005)
    y[y < 0] = np.nan
    assert not returns(440 * np.exp2(y / 12), 0.005)
    assert steps([], 0.0) == returns([], 0.0) == []


def test_relative_evidence_is_gain_and_key_invariant():
    _, base, first = load(recording())
    _, _, second = load(recording(5.0, 6))
    assert len(first.evidence) >= 6
    assert base is not first and len(first.moves) == len(set(m.start for m in first.moves))
    assert first.evidence.keys() == second.evidence.keys()
    for key, (rel, delta) in first.evidence.items():
        other = second.evidence[key]
        assert rel == pytest.approx(other[0])
        if delta is not None:
            assert delta == pytest.approx(other[1])
    np.testing.assert_allclose(
        [m.curve for m in first.moves], [m.curve for m in second.moves], atol=1.0e-6
    )


def play(line):
    _, _, c = load(recording())
    p = S(key_history=None)
    out = []
    for i, pitch in enumerate(line):
        prev = line[i - 1] if i else -1
        g = S(
            now=1.0 + i * 0.12,
            previous=prev,
            prior_pitch=prev,
            player=p,
            local_kind="sustain",
            boundary=S(goal=np.zeros(450), interval=0.12),
        )
        c.begin(g)
        project(c, g, pitch, 86, 250, 1.0, S(slide=None, scoop=None))
        assert np.max(np.abs(g.boundary.goal)) <= 3.5
        assert np.all(g.boundary.goal[100:] == 0)
        out.append(g.boundary.goal.copy())
        p.key_history = (None, pitch, g.now)
    return c, out


def test_first_keys_are_prefix_invariant_and_gaps_reset():
    prefix = [65, 67, 69, 66, 64, 67]
    c, x = play(prefix)
    _, y = play(prefix + [66, 60, 68])
    np.testing.assert_array_equal(x, y[: len(x)])
    assert sum(np.ptp(a) > 0.1 for a in x) >= 3
    c.previous_level = 4.0
    c.begin(S(now=3.2, player=S(key_history=(None, 67, c.when)), previous=67))
    assert c.previous_level is None and c.pending is None and c.carry is None
    c.reset()
    assert c.when is None


def test_disallowed_actions_and_low_support():
    c = ActionChain([], {}, lambda t: np.zeros_like(t))
    assert not c.evidence and c.choose(1, 0.1, 85) is None
    _, _, c = load(recording())
    assert c.choose(-2, 0.42, 86) is None
    assert c.choose(-12, 0.12, 86) is None
    assert c.choose(2, 0.01, 86) is None
    for decision in (S(slide=True, scoop=None), S(slide=None, scoop=True)):
        g = S(
            now=1.0,
            previous=66,
            player=S(key_history=None),
            local_kind="sustain",
            boundary=S(goal=np.zeros(350), interval=0.12),
        )
        c.begin(g)
        assert not project(c, g, 68, 86, 250, 1.0, decision)
        assert not hasattr(g, "fast_approach")


def test_detached_pulses_change_only_the_body_of_the_attack():
    _, base, c = load(recording())
    out = []
    for clock in (base, c):
        g = S(
            now=1.0,
            previous=-1,
            prior_pitch=65,
            player=S(key_history=(None, 65, 0.88)),
            local_kind="pulsed",
            boundary=S(goal=np.zeros(450), interval=0.12),
        )
        clock.begin(g)
        project(clock, g, 67, 86, 250, 1.0, S(slide=None, scoop=None))
        out.append(g.boundary.goal)
        assert not hasattr(g, "fast_approach")
    assert g.linked["detached_energy"] and "chain_level_db" in g.linked
    np.testing.assert_array_equal(out[0][:9], out[1][:9])
    assert np.max(abs(out[1] - out[0])) > 0.01
    assert np.max(abs(out[1])) <= 3.5
