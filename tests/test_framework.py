import hashlib

import numpy as np
import pytest

from desktop.performance_options import KEY_FLAGS, SESSION_CONTROLS, performance_options
from quill import Behavior, ResearchSession, Timbre
from quill._engine import _keys
from ui.bridge import QuillBridge
from ui.bridge_session import clean_session


def test_legacy_options():
    bridge = QuillBridge()
    assert len(KEY_FLAGS) == len(set(KEY_FLAGS)) == 35
    assert len(SESSION_CONTROLS) == 37
    assert all(getattr(bridge, "_" + key) is False for key in KEY_FLAGS)
    assert bridge._technique_mode == "off"
    raw = dict.fromkeys(KEY_FLAGS, True)
    raw.update(technique_mode="label_factor61", trained_sound=True)
    assert performance_options(clean_session(raw)) == raw
    assert performance_options({"sequence88": 1, "trajectory86": False, "extra": True}) == {
        "trajectory86": False
    }


def test_keys_apply_all_controls_once(tmp_path):
    from unittest.mock import Mock

    bridge = Mock(spec=QuillBridge)
    bridge.load_session.return_value = dict.fromkeys(KEY_FLAGS, True) | {
        "technique_mode": "label_factor61"
    }
    _keys(bridge, Timbre(tmp_path, "A", "", "ddsp:A"), Behavior(tmp_path, "B", ""))
    bridge.load_trained_timbre.assert_called_once_with("ddsp:A")
    bridge.set_live_behavior.assert_called_once_with("B", wait=True)
    bridge.set_receiver_response.assert_called_once_with(True, True)
    bridge.set_technique_mode.assert_called_once_with("label_factor61")
    for key in set(KEY_FLAGS) - {"receiver_response", "habits"}:
        setter = "timbre_protection" if key == "protect_timbre" else key
        getattr(bridge, "set_" + setter).assert_called_once_with(True)


def test_detached_gestures_and_stale_reference(tmp_path):
    folder = tmp_path / "user_styles"
    folder.mkdir()
    path = folder / "solo.npz"
    np.savez(
        path,
        features=np.zeros((2, 6)),
        confidence=np.ones((2, 4)),
        trajectories=np.zeros((2, 4, 48)),
        traj_keys=["pitch", "energy", "brightness", "noise"],
    )
    asset = Behavior(tmp_path, "solo", hashlib.sha256(path.read_bytes()).hexdigest())
    asset.read().trajectories[:] = 100
    assert not asset.read().trajectories.any()
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        asset.read()


def test_reject_invalid_selection_before_starting_worker(tmp_path):
    s = ResearchSession(tmp_path)
    a = Timbre(tmp_path, "A", "")
    b = Behavior(tmp_path, "B", "")
    with pytest.raises(RuntimeError, match="with ResearchSession"):
        s.pairs()
    with pytest.raises(TypeError):
        s.render("x.mid", "y.wav", timbre=b, behavior=a)
    with pytest.raises(ValueError, match="library"):
        s.render("x.mid", "y.wav", timbre=a, behavior=Behavior(tmp_path / "other", "B", ""))
    with pytest.raises(ValueError, match="DDSP"):
        s.render("x.mid", "y.wav", timbre=a, behavior=b, engine="keys")
