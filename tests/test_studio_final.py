"""Exercise Studio at the audio boundary, without model weights or a device."""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from desktop.trained_keys import _buffer, render_keys
from tests.test_bridge_live import _drain
from tests.test_key_stability import instrument
from ui import bridge
from ui.studio_ddsp import sustain_window
from ui.studio_instant import GestureRender, configure_pick, gesture, live_curve


def gain(y, ref):
    return 20 * np.log10(np.linalg.norm(y) / np.linalg.norm(ref))


def test_pick_survives_behavior_level_correction():
    player = instrument()

    def play(pick):
        player.set_output(dict(pick=pick))
        notes = [dict(midi=62, start=0., len=.8, art="pluck", vel=80)]
        return render_keys(player, notes, player._live_behavior)[0]

    dry = play(.5)
    for pos, db in [(0., -6.), (1., 6.)]:
        y = play(pos)
        assert gain(y[:441], dry[:441]) == pytest.approx(db, abs=.85)
        # The WAV stage levels the whole file, including the new transient.
        tail = gain(y[3000:], dry[3000:])
        assert abs(tail) < .1
        np.testing.assert_allclose(y[3000:], dry[3000:] * 10 ** (tail / 20), atol=2e-6)
    np.testing.assert_array_equal(play(.5), dry)


@pytest.mark.parametrize("speed", [4.3, 5.1, 7.3, 8.6])
def test_hold_repeats_complete_cycles_after_partial_release(speed):
    fps, sr = 250, 44100
    t = np.arange(450) / fps
    pitch = 440 * np.exp2(20 * np.sin(2 * np.pi * speed * t) / 1200)
    pitch[-36:] = 440
    window = sustain_window(pitch, fps)
    assert window is not None
    assert sustain_window(np.full_like(t, 440.), fps) is None
    hz = np.interp(np.arange(round(len(t) * sr / fps)) / sr, t, pitch)
    sound = np.sin(2 * np.pi * hz.cumsum() / sr)
    data, index = _buffer(sound, sr, True, window=window)
    span = (len(data) - index) / sr
    assert round(span * speed) / span == pytest.approx(speed, rel=.025)
    assert abs(data[-1] - data[index]) < .08


@pytest.mark.parametrize("spelling", ["spectral", "trained"])
def test_short_strum_all_keys_sound_and_end(monkeypatch, spelling):
    b = instrument() if spelling == "trained" else bridge.QuillBridge()
    b.set_voice_mode("poly")
    b.set_output(dict(spread=1.))
    b.set_param("strum", 1.)
    now = [1.]
    timers = []

    def schedule(delay, callback):
        timer = Mock(fire=callback)
        timers.append(timer)
        return timer

    monkeypatch.setattr(bridge, "threading", SimpleNamespace(Timer=schedule))
    monkeypatch.setattr(bridge, "time", SimpleNamespace(perf_counter=lambda: now[0]))
    _drain(b)
    keys = [55, 62, 67, 71]
    for m in keys:
        b.note_on(m, 90)
        now[0] += .004
    now[0] = 1.12
    for m in keys:
        b.note_off(m)
    assert timers
    for timer in reversed(timers):
        timer.fire()
    events = _drain(b)
    assert [e.note for e in events if e.kind in ("on", "ctl")] == keys
    assert sorted(e.note for e in events if e.kind == "off") == keys
    assert not b._pending_strums


def test_instant_attack_gain_changes_only_the_onset():
    engine = bridge.QuillBridge().engine
    notes = [(0., "on", 60, 80), (.45, "off", 60)]
    engine.eval_mode = True
    ref = engine.render_offline(notes, .7)
    configure_pick(engine, 1.)
    y = engine.render_offline(notes, .7)
    assert gain(y[:441], ref[:441]) == pytest.approx(6., abs=.7)
    np.testing.assert_array_equal(y[3000:], ref[3000:])


def test_instant_gesture_controls_use_the_same_frames_live_and_offline():
    hz = 440 * np.exp2(22 * np.sin(np.arange(500) * 2 * np.pi * 5 / 250) / 1200)
    original = hz.copy()
    ctl = (hz, np.ones_like(hz), 250.)
    assert live_curve(ctl, 69, {}) is ctl
    receiver = SimpleNamespace(sr=44100, render_control=lambda f0, loud: f0)
    for params in (dict(vibrate=1.), dict(vibdepth=.1)):
        live = live_curve(ctl, 69, params)[0]
        y = GestureRender(receiver, gesture(params)).render_control(*ctl[:2])
        np.testing.assert_array_equal(live, y)
        np.testing.assert_array_equal(hz, original)
        assert np.max(np.abs(live - original)) > 2
