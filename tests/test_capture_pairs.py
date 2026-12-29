"""One take, two assets. Use deterministic jobs so we can reverse their completion order."""

import threading
import time

import numpy as np
import pytest
import soundfile as sf

from neural import neural_take
from snapshot import load_snapshot
from ui import bridge


@pytest.fixture
def player(tmp_path, monkeypatch):
    monkeypatch.setattr(bridge, "USER_TONES", tmp_path / "tones")
    monkeypatch.setattr(neural_take, "USER_STYLES_DIR", tmp_path / "styles")
    neural_take.USER_STYLES_DIR.mkdir()
    return bridge.QuillBridge()


def capture(player, level):
    snap = load_snapshot(player._default_path)
    snap["meta"]["marker"] = level
    player._capture_source = (snap, 6, np.full(2048, level), 44100)


def wait(player, result):
    assert result["ok"], result
    for _ in range(300):
        status = player.behavior_status(result["behavior"]["id"])
        if status["state"] == "done":
            return status["result"]
        time.sleep(0.01)
    pytest.fail("Extraction did not finish")


def extract(path, *, min_notes=1):
    assert min_notes == 1
    y, sr = sf.read(path)
    assert sr == 44100
    np.savez(neural_take.USER_STYLES_DIR / (path.stem + ".npz"), features=[[y[0]], [y[1]]])
    return {"ok": True, "name": path.stem, "n_notes": 2}


def test_save_two_takes_out_of_order(player):
    release = threading.Event()

    def delayed(path, *, min_notes):
        if path.stem == "A":
            assert release.wait(5)
        return extract(path, min_notes=min_notes)

    player.import_style_from_wav = delayed
    capture(player, 0.25)
    assert player.load_tone("__default__")["ok"]
    a = player.save_timbre("A")
    try:
        assert not player.delete_tone("A")["ok"]
        assert not player.rename_tone("A", "changed")["ok"]
        capture(player, 0.5)
        b = player.save_timbre("A")
        assert wait(player, b)["name"] == "A-2"
    finally:
        release.set()
    assert wait(player, a)["name"] == "A"
    assert player.behavior_status()["name"] == "A-2"
    for tone, level in [("A", 0.25), ("A-2", 0.5)]:
        snap = load_snapshot(bridge.USER_TONES / (tone + ".npz"))
        assert snap["meta"]["marker"] == level
        with np.load(neural_take.USER_STYLES_DIR / (tone + ".npz")) as bank:
            assert bank["features"][0, 0] == level


def test_rename_and_delete_leave_behavior_intact(player):
    player.import_style_from_wav = extract
    capture(player, 0.5)
    result = wait(player, player.save_timbre("violin"))
    assert result["name"] == "violin-2"
    style = neural_take.USER_STYLES_DIR / "violin-2.npz"
    content = style.read_bytes()
    assert player.rename_tone("violin-2", "Tone B")["ok"]
    assert player.list_tones()[-1]["behavior"] == "violin-2"
    assert player.delete_tone("Tone B")["ok"]
    assert style.read_bytes() == content


def test_behavior_replaced_or_removed(player):
    player.import_style_from_wav = extract
    capture(player, 0.25)
    assert wait(player, player.save_timbre("C"))["ok"]
    path = neural_take.USER_STYLES_DIR / "C.npz"
    path.unlink()
    assert player.list_tones()[-1]["behavior"] == ""
    np.savez(path, features=[[1], [2]])
    assert player.list_tones()[-1]["behavior"] == ""
    assert player.load_tone("C")["ok"]


def test_tone_only_has_no_false_link(player):
    assert not player.save_timbre("silence")["ok"]
    capture(player, 0.25)
    player.import_style_from_wav = lambda path, **kw: {"ok": False, "msg": "no usable pitch"}
    assert not wait(player, player.save_timbre("D"))["ok"]
    assert player.load_tone("D")["ok"]
    assert player.list_tones()[-1]["behavior"] == ""
