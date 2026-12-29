"""Causal trajectory tests with controlled levels and no external assets."""

from types import SimpleNamespace as Obj
import numpy as np
from desktop.sequence70 import Sequence, template, balance_path, descriptor
from desktop.effort68 import observe
from ui.bridge_session import clean_session


def policy():
    t = np.arange(0, 1.21, 0.01)
    items = {
        k: observe(-20 + sign * 5 * np.sin(2 * t))
        for k, sign in enumerate((1, -1, 1, -1, 1, -1))
    }
    base = Obj(
        items=items,
        targets={i: np.tanh(z.level / 5) for i, z in items.items()},
        rows=list(items),
        timing=Obj(cues=np.zeros((6, 2))),
    )
    return Sequence(
        base,
        Obj(beta=None, rows=base.rows),
        [dict(t_on=1.28 * i) for i in items],
        np.sin(np.arange(1000) / 60),
    )


def gesture():
    return Obj(held_trace={}, boundary=Obj(goal=np.full(540, -20.0, dtype=np.float32)))


def test_colour_has_no_absolute_level_and_handles_gaps():
    v = np.arange(200) * 0.03
    assert np.allclose(balance_path(v, 0, 300), balance_path(v + 33, 0, 300))
    assert not balance_path(None, 0, 300).any()
    assert not balance_path(np.full(200, np.nan), 0, 300).any()
    v[52:67] = np.nan
    z = balance_path(v, 0, 300)
    assert np.all(np.isfinite(z)) and not z[150] and z[-1] > 0


def test_three_observations_required_and_tail_is_not_looped():
    a = np.arange(200, dtype=float)
    assert template([a, a]).size == 0
    assert len(template([a, a, a[:140]])) == 140
    assert np.allclose(template([a, a, a + 500]), template([a] * 3))


def test_continuation_conditions_only_on_played_part():
    p = policy()
    assert p.links == 5
    q = Obj(step=0, pace=0)
    p.apply(q, gesture(), 1.0)
    p.settle(0.12)
    assert p.last is None and p.recent == []
    g = gesture()
    p.apply(q, g, 1.0)
    r = g.sequence_report["row"]
    p.settle(0.72)
    assert np.allclose(p.last, descriptor(p.body[r].motion, 0.72))
    g = gesture()
    p.apply(q, g, 1.0)
    assert g.sequence_report["linked"] and g.sequence_report["predecessor"] == r
    p.reset()
    assert p.last is None and p.pending is None


def test_unchained_condition_drops_predecessor():
    p = policy()
    p.transitions = False
    q = Obj(step=1, pace=0.1)
    p.apply(q, gesture(), 1)
    p.settle(0.94)
    g = gesture()
    p.apply(q, g, 1)
    assert not g.sequence_report["linked"]


def test_limits_start_stop_and_no_pitch_control():
    p = policy()
    q = Obj(step=1, pace=0.1)
    g = gesture()
    g.pitch = np.arange(540, dtype=float)
    g.boundary.goal[90:170] = -28
    g.boundary.goal[180:220] = -13
    before = g.boundary.goal.copy()
    p.apply(q, g, 1.0)
    correction = g.boundary.goal - before
    assert np.allclose(correction[:32], 0)
    assert np.allclose(correction[305:], 0)
    assert correction.max() <= 3.151 and correction.min() >= -4.501
    assert np.array_equal(g.pitch, np.arange(540))
    assert np.all(np.isfinite(g.action_drive))
    assert g.sequence_report["colour_peak"] > 0


def test_exclusions_and_off_state():
    p = policy()
    for key, value in [("fall_db_s", 12), ("held_trace", None)]:
        g = gesture()
        setattr(g, key, value)
        p.apply(Obj(step=0, pace=0), g, 1)
        assert not hasattr(g, "sequence_report") and np.all(g.boundary.goal == -20)
    assert clean_session(dict(sequence_motion=True))["sequence_motion"] is True
    assert "sequence_motion" not in clean_session(dict(sequence_motion="true"))
