"""Contract for the optional new-melody model, with no private assets."""

import copy
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from desktop.behavior_model import SCALE, BehaviorModel, colour_plan, context
from desktop.live_behavior import LiveBehavior
from neural.neural_take import ConditionedNN
from ui.bridge_session import clean_session


def make(count=22, transpose=0, level=0, broken=False):
    meta = []
    levels = []
    tr = np.zeros((count, 4, 48), dtype=np.float32)
    for i in range(count):
        accent = -19.0 + level + (i % 2) * 4
        note = 60 + (i % 3) * 2 + transpose
        meta.append(
            dict(
                src="one",
                note_idx=i * 2 if broken else i,
                dur=0.4,
                t_on=0.4 * i,
                level_db=accent,
                capture_version=1,
                art=0,
                midi=note,
            )
        )
        curve = np.full(80, accent)
        curve[:8] -= (5.0 + 14 * (i % 2)) * np.linspace(1, 0, 8)
        levels.extend(curve)
        tr[i, 0] = np.sin(np.arange(48) / 3) * (i % 3 + 2)
    bank = ConditionedNN([[m["midi"], 0.4, 0, 0, 0, 0, 0] for m in meta], tr, meta=meta)
    bank.reference = NS(notes=meta, levels=np.array(levels), level_hop=0.005, level_start=0.0)
    return LiveBehavior(bank, "sustain", "unseen-test")


def sequence(p, pitches, shift=0):
    result = []
    for i, k in enumerate(pitches):
        a = p.model.next(p, k + shift, 89, i * 0.32, i > 0)
        p.action = a
        p.position = p.phrase.order.index(a.row)
        p._advance(k + shift, i * 0.32)
        result.append([a.row, *a.values])
    return np.array(result)


def test_relative_source_and_keyboard():
    notes = [49, 51, 49, 52, 58, 56, 58, 51]
    a = sequence(make(), notes)
    b = sequence(make(transpose=12, level=6), notes, 7)
    np.testing.assert_allclose(a, b, atol=1e-6)


def test_history_is_private_and_restart_is_deterministic():
    p = make()
    a = sequence(p, [63, 64, 69])
    snap = p.action
    roll = copy.copy(p)
    roll.reset()
    b = sequence(roll, [63, 64, 69, 67, 65])
    assert p.action is snap
    np.testing.assert_array_equal(a, b[:3])
    p.reset()
    assert p.action is None
    np.testing.assert_array_equal(a, sequence(p, [63, 64, 69]))


def test_next_note_depends_on_context_without_lookahead():
    a = sequence(make(), [64, 64, 64, 64, 64, 64])
    b = sequence(make(), [64, 75, 68, 75, 64, 72])
    np.testing.assert_array_equal(a[0], b[0])
    assert not np.allclose(a[1:, 1:], b[1:, 1:])


def test_transition_learning_and_lag_mask():
    m = make().model
    first = m.targets[0]
    second = m.targets[1]
    assert first[0] > second[0]
    cue = context(2, 0.4, 0)
    hi = m.predict(cue, first)[1]
    lo = m.predict(cue, second)[1]
    assert hi[0] < lo[0]
    np.testing.assert_allclose(hi[[1, 2, 3, 5, 6]], lo[[1, 2, 3, 5, 6]])
    assert np.isfinite(m.residual).all()
    assert len(SCALE) == 7


def test_fallback_and_boolean_session():
    assert make(count=5).model is None
    assert make(broken=True).model is None
    assert make(count=6).model is not None
    assert BehaviorModel.learn(NS(phrase=None)) is None
    assert "learned_behavior" not in clean_session({"learned_behavior": "true"})
    assert clean_session({"learned_behavior": True})["learned_behavior"]


@pytest.mark.parametrize("cue", [-0.14, 0.14])
def test_colour_control_is_causal_and_does_not_open_noise(cue):
    p = torch.linspace(-0.3, 0.35, 120).repeat(3, 1)
    copy_before = p.clone()
    g = NS(learned_colour=cue)
    a = colour_plan(p, g)
    assert torch.isfinite(a).all() and torch.all(a[1] <= p[1])
    assert torch.max(a[0]) <= 0.45 and torch.min(a[0]) >= -0.45
    torch.testing.assert_close(a[:, :32], colour_plan(p[:, :32], g))
    torch.testing.assert_close(p, copy_before)
