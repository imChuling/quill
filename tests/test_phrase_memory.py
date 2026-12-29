"""Check phrase memory with a synthetic recurrent network."""
import copy
from types import SimpleNamespace

import numpy as np
import torch

from desktop.behavior_model import colour_plan
from desktop.phrase_memory import HIDDEN, INPUT, PhraseMemory, read_weights, step
from tests.test_behavior_model import make
from ui.bridge_session import clean_session


def test_numpy_cell_matches_torch(phrase_weights):
    gru = torch.nn.GRU(INPUT, HIDDEN)
    with torch.no_grad():
        for p, k in zip(gru.parameters(), ["ih", "hh", "bi", "bh"]):
            p.copy_(torch.from_numpy(phrase_weights[k]))
    seq = np.random.default_rng(3).normal(size=(40, INPUT)).astype("f")
    expected = gru(torch.from_numpy(seq))[0].detach().numpy()
    h = None
    for x, target in zip(seq, expected):
        z, h = step(phrase_weights, x, h)
        np.testing.assert_allclose(h, target, atol=1e-6)
        np.testing.assert_allclose(z, phrase_weights["out"] @ target + phrase_weights["bias"], atol=1e-6)


def play(p, notes):
    result = []
    for i, pitch in enumerate(notes):
        p.action = p.model.next(p, pitch, 92, i*.33, i > 0, phrase=p.memory)
        p.position = p.phrase.order.index(p.action.row)
        p._advance(pitch, i*.33)
        result.append([p.action.row, *p.action.values])
    return np.array(result)


def test_no_future_pitch_or_register_and_restart(phrase_weights):
    notes = [60, 63, 62, 69, 67, 62]
    p = make()
    assert isinstance(p.memory, PhraseMemory)
    a = play(p, notes)
    h = p.action.memory.copy()
    roll = copy.copy(p)
    roll.reset()
    b = play(roll, notes+[61, 69, 66])
    np.testing.assert_array_equal(a, b[:len(notes)])
    np.testing.assert_array_equal(h, p.action.memory)
    p.reset()
    assert p.action is None
    np.testing.assert_allclose(a, play(p, [x+7 for x in notes]), atol=1e-6)
    np.testing.assert_allclose(a, play(make(transpose=12, level=4), notes), atol=1e-6)


def test_hidden_history_changes_response_with_identical_last_note(phrase_weights):
    p = make()
    play(p, [60, 67, 62, 65])
    m = p.model
    x = m.cues[3]
    y = m.targets[2]
    a, _ = p.memory.response(m, x, y, p.action.memory)
    b, _ = p.memory.response(m, x, y, None)
    assert abs(a-b).max() > .001
    assert abs(a).max() <= 1.8


def test_missing_or_malformed_prior_preserves_previous_model(phrase_weights, tmp_path):
    path = tmp_path / "phrase_gru.npz"
    assert read_weights(path) is not None
    assert make(5).memory is None
    assert make(broken=True).memory is None
    for value in [np.ones(3), np.full(7, np.nan, dtype="f"), np.full(7, {}, dtype=object)]:
        np.savez(path, **dict(phrase_weights, bias=value))
        assert read_weights(path) is None
    path.write_bytes(b'bad')
    p = make()
    assert p.memory is None and p.model is not None
    assert read_weights(path.with_suffix(".missing")) is None


def test_only_attenuate_diffuse_tilt():
    plan = torch.zeros(3, 120)
    plan[0, 80] = .4
    plan[1] = .32
    g = SimpleNamespace(learned_colour=0.)
    old = colour_plan(plan, g)
    g.has_memory = True
    new = colour_plan(plan, g)
    assert new[0, 80] < old[0, 80]
    assert (new[0] <= old[0]).all()
    assert torch.equal(new[1:], old[1:])
    assert torch.equal(new[:, :70], old[:, :70])


def test_opt_in_and_type_check():
    assert not clean_session({}).get("phrase_memory")
    assert not clean_session({"phrase_memory": "yes"}).get("phrase_memory")
    assert clean_session({"phrase_memory": True})["phrase_memory"] is True
