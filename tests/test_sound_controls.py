"""Desktop controls tested without private weights or a CoreAudio device."""
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from desktop.key_pipeline import NoteAudio
from ui.bridge import QuillBridge
from ui.bridge_session import clean_session
from ui.performance_take import Recording
from ui.playback import Playback
from ui.sound_controls import NEUTRAL, Monitor, tone_output


def note(freq=440):
    t = np.arange(44100) / 44100
    return NoteAudio.from_samples(.1 * np.cos(t * 2 * np.pi * freq))


def render(values, pedal=False, roll=False):
    b = QuillBridge()
    b.set_output(values)
    eng = b.engine.roll_mixer() if roll else b.engine
    events = [(0., 'ctl', 60, 81, note(), -1), (.45, 'off', 60)]
    if pedal:
        events += [(.4, 'pedal', -1, 0, 1.), (.65, 'pedal', -1, 0, 0.)]
    y = eng.render_offline(events, .9)
    assert np.max(np.abs(y)) > 0 and not eng.error_flag
    return y


def energy(x):
    return np.sqrt(np.mean(x.astype(float)**2))


@pytest.mark.parametrize("values", [{"soften": .8}, {"body": .15}, {"body": .2, "settle": .35},
                                    {"trim": .8}, {"tilt": .85}, {"tilt": .1}])
def test_per_key_shape_survives_roll_without_changing_neutral(values):
    base = render({})
    adjusted = render(values)
    assert not np.array_equal(base, adjusted)
    np.testing.assert_array_equal(adjusted, render(values, roll=True))
    np.testing.assert_array_equal(base, render(vars(NEUTRAL)))
    np.testing.assert_array_equal(base, render({}, roll=True))


def test_soft_attack_settle_and_release_have_separate_boundaries():
    dry = render({})
    soft = render({"soften": 1})
    assert energy(soft[:1600]) < energy(dry[:1600]) / 4
    np.testing.assert_array_equal(soft[8000:], dry[8000:])
    assert energy(render({"body": .2, "settle": .8})[5000:9000]) > energy(render({"body": .2})[5000:9000])
    dry = render({}, pedal=True)
    trim = render({"trim": 1}, pedal=True)
    np.testing.assert_array_equal(dry[:28500], trim[:28500])
    assert energy(dry[30000:32000]) > .001 and not trim[30000:].any()


def test_new_attack_never_ducks_an_existing_voice():
    b = QuillBridge()
    b.set_output({"soften": 1})
    # The second voice starts exactly at a block boundary.
    a = b.engine.render_offline([(0., "ctl", 60, 88, note())], .7)
    y = b.engine.render_offline([(0., "ctl", 60, 88, note()), (16384/44100, "ctl", 67, 82, note(660))], .7)
    np.testing.assert_array_equal(a[:16385], y[:16385])
    assert np.any(a[17000:] != y[17000:])


def test_monitor_never_enters_performance_or_roll():
    b = QuillBridge()
    b.set_output({"monitor": 0, "trim": .3})
    eng = b.engine
    assert eng.roll_mixer().monitor_gain == 1.
    eng.recording = Recording(eng.sr, seconds=1)
    y = eng.render_offline([(0., 'ctl', 60, 90, note())], .45)
    assert not y.any()
    raw = eng.recording.samples[:len(y)]
    np.testing.assert_array_equal(raw, render({"trim": .3})[:len(y)])


def test_monitor_change_during_playback_is_smooth_and_cancellable(monkeypatch):
    class End(Exception):
        pass
    lifecycle = []
    def open_stream(**kwargs):
        def start():
            lifecycle.append("started")
            data = np.empty((512, 1), np.float32)
            kwargs['callback'](data, 512, None, None)
            assert np.all(data == 1)
            monitor.monitor_gain = 0.
            with pytest.raises(End):
                kwargs['callback'](data, 512, None, None)
            assert np.all(np.diff(data[:, 0]) <= 0)
            assert .98 < data[0, 0] < 1 and data[-1, 0] == 0
        return SimpleNamespace(start=start, close=lambda: lifecycle.append("closed"))
    monkeypatch.setitem(sys.modules, 'sounddevice', SimpleNamespace(
        OutputStream=open_stream, stop=lambda: None, CallbackStop=End))
    monitor = SimpleNamespace(monitor_gain=1., _stream=object())
    p = Playback()
    src = np.ones(1024, np.float32)
    assert p.play(p.request(), src, 44100, monitor=monitor)
    p.stop()
    assert lifecycle == ['started', 'closed']
    assert (src == 1.).all()


def test_shape_is_local_and_sanitized():
    a, b = QuillBridge(), QuillBridge()
    a.set_output({"monitor": -1., "trim": 3., "body": float('nan')})
    assert a.engine.monitor_gain == 0. and a.engine.shape.trim == 1. and a.engine.shape.body == 1.
    assert b.engine.monitor_gain == 1 and b.engine.shape.bypass
    a.set_output({})
    assert a.engine.shape.bypass and a.engine.monitor_gain == 1
    s = clean_session({"output": {"tilt": .6, "monitor": .4, "unrelated": True},
                       "piano": {"original_id": "1"*32, "recorded_id": "invalid"}})
    assert s["output"] == {"tilt": .6, "monitor": .4}
    assert "recorded_id" not in s["piano"] and s["piano"]["original_id"] == "1"*32


def test_shelf_response_and_bypass():
    x = note(6000).data[0]
    assert tone_output(x, 44100, .5) is x
    assert energy(tone_output(x, 44100, 1)) > 1.5 * energy(x)
    assert energy(tone_output(x, 44100, 0)) < .7 * energy(x)
    m = Monitor(44100)
    y = x.copy()
    m.apply(y, 1)
    np.testing.assert_array_equal(x, y)
