"""Causality, independence and 0.21 fallback without research recordings."""
import copy
import json

import numpy as np
import pytest

from desktop.player_response import SHAPES, PlayerResponse, cues, describe, read_map
from tests.test_behavior_model import make
from ui.bridge_session import clean_session


@pytest.fixture
def profile(tmp_path, phrase_weights):
    data = {key: np.zeros(shape).tolist() for key, shape in SHAPES.items()}
    data.update(version=1, trust=[.4]*7)
    data["gain"] = (.3*np.tile(np.eye(11), (7, 1, 1))).tolist()
    path = tmp_path / "player_response.json"
    path.write_text(json.dumps(data))
    return path


def play(p, keys, enabled=True, shift=0):
    seq = []
    for i, pitch in enumerate(keys):
        t = .32*i
        act = p.model.next(p, pitch+shift, 92, t, i>0, phrase=p.memory,
                           response=p.response if enabled else None)
        p.action = act
        p.position = p.phrase.order.index(act.row)
        p._advance(pitch+shift, t)
        seq.append([act.row, *act.values])
    return np.array(seq)


def test_no_lookahead_and_private_state(profile):
    keys = [62, 64, 60, 65, 65, 62, 69, 60]
    p = make()
    assert isinstance(p.response, PlayerResponse)
    a = play(p, keys)
    state = p.action
    other = copy.copy(p)
    other.reset()
    b = play(other, keys+[63, 61])
    np.testing.assert_array_equal(a, b[:len(a)])
    assert p.action is state and state.personal
    p.reset()
    np.testing.assert_array_equal(a, play(p, keys, shift=12))
    np.testing.assert_allclose(a, play(make(level=5, transpose=7), keys), atol=1e-6)


def test_no_links_across_missing_rows(profile):
    model = make().model
    x = model.cues.copy()
    before = model.before.copy()
    before[4] = -1
    a = cues(x, before)
    x[3] = x[-1] = 10.
    np.testing.assert_array_equal(a[4], cues(x, before)[4])
    np.testing.assert_array_equal(a[4, 5:], np.zeros(3))
    assert describe(model).shape == (7, 11)


def test_loaded_response_has_auditable_effect_and_missing_map_is_legacy(profile):
    keys = [62, 64, 60, 65, 65, 62, 69, 60]
    old = play(make(), keys, enabled=False)
    new = play(make(), keys)
    assert not np.allclose(old, new)
    profile.write_text('{"version": 2}')
    p = make()
    assert p.response is None and p.memory is not None
    np.testing.assert_array_equal(old, play(p, keys))
    assert not p.action.personal


def test_invalid_map_or_short_take(profile):
    assert make(4).response is None
    assert make(broken=True).response is None
    data = json.loads(profile.read_text())
    for value in ([], None, {"bad": 2}, [1.1]*7, [float("nan")]*7):
        profile.write_text(json.dumps(dict(data, trust=value)))
        assert read_map(profile) is None
    profile.write_text("!" * 48001)
    assert read_map(profile) is None


def test_legacy_session():
    assert "player_response" not in clean_session({})
    assert "player_response" not in clean_session({"player_response": 1})
    assert clean_session({"player_response": True})["player_response"] is True

