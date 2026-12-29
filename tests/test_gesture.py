"""Desktop gesture tests with synthetic capture measurements only."""
from types import SimpleNamespace

import numpy as np
import pytest

from desktop.performance import capture_gesture, recorded_art, response
from desktop.trained_keys import NoteAudio, _Playing
from tests.test_follow_take import capture, play


def make(player, time=0., previous=-1):
    ctl = play(player, time, joined=previous >= 0)
    return capture_gesture(player, 1., previous, time, ctl)


def test_calibration_accounts_for_sensitivity():
    ref = np.full(1000, .05)
    weak, steep = [response(ref, ref*x) for x in (1.25, 7.)]
    g = make(capture())
    assert np.ptp(g.drive(63, steep)) < np.ptp(g.drive(63, weak))
    assert np.isfinite(g.drive(0, response(ref*0, ref*0))).all()


def test_same_gesture_across_model_gains_and_silent_input():
    p = capture()
    sr = 16000
    wave = np.sin(2*np.pi*440*np.arange(6400)/sr)
    g = make(p)
    quiet, strong = [g.shape(wave*gain, sr, 250) for gain in (.04,.23)]
    assert abs(20*np.log10(np.std(quiet)/np.std(strong))) < 1.1
    assert not g.shape(wave*0,sr,250).any()
    g2 = make(p, .4, 69)
    assert g2.db[50] - g.db[50] == pytest.approx(6)
    g3 = make(p, .8, 69)
    assert min(g3.db[:10]) < min(g2.db[:10]) - 8


def test_history_is_causal_and_resettable():
    p = capture()
    f = np.arange(200.) + 440
    g = make(p)
    assert g.prefix("one", 69, f, -f, 250)[2] == 0
    next_key = make(p, .23, 69)
    hz,loud,count = next_key.prefix("one", 70, f+20, -f, 250)
    end = round(.23*250)
    assert count == 20
    np.testing.assert_equal(hz[:count], f[end-count:end])
    np.testing.assert_equal(loud[:count], -f[end-count:end])
    changed = make(p, .47, 70)
    assert changed.prefix("other", 69, f, -f, 250)[2] == 0
    p.reset()
    assert p.key_history is None


def test_large_leap_respects_follow_and_original_slides():
    b = SimpleNamespace(_live_player=capture(), _follow_take=True, _expressive_keys=True, _live_ready=True)
    assert recorded_art(b, "slide") == "legato"
    b._live_player.bank.meta[0]["art"] = 2
    assert recorded_art(b, "slide") == "slide"
    b._live_player.bank.meta[0]["art"] = 0
    b._follow_take = False
    assert recorded_art(b, "slide") == "slide"


def test_release_begins_at_note_off_and_spans_callback_blocks():
    note = NoteAudio((np.ones(128), 64), .5)
    note.tail = make(capture()).tail(16000, note.release)
    assert note.tail[0] == 1 and note.tail[-1] == 0 and np.all(np.diff(note.tail)<=0)
    v = _Playing(SimpleNamespace(note=65, value=note))
    buf = np.zeros(1500)
    ticks = np.arange(250.)
    assert v.mix(buf[:250],ticks,1)
    assert np.all(buf[:250] == 1)
    v.release_key(16000)
    for start in range(250,1500,250):
        active = v.mix(buf[start:start+250], ticks, 1)
    assert not active
    np.testing.assert_allclose(buf[250:250+len(note.tail)],note.tail)
    assert not buf[250+len(note.tail):].any()
