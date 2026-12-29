"""Recording tests run without devices, private checkpoints or audio files."""
import sys
import threading
from types import SimpleNamespace

import mido
import numpy as np
import pytest
import soundfile as sf

from desktop.exchange import export_new
from runtime.midi_in import MidiInput
from ui import bridge, performance_take
from ui.bridge_session import clean_session


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "webview", SimpleNamespace())
    from ui import app_web

    api = app_web.Api.__new__(app_web.Api)
    api.bridge = bridge.QuillBridge()
    api.bridge.SESSION_PATH = tmp_path / "session.json"
    api.bridge.engine._queue = api.bridge._q
    api._capture_gate = threading.Lock()
    api._closing = api._exporting = False
    return api


def blocks(eng, count):
    audio = np.empty((count, eng.blocksize, 1), np.float32)
    for block in audio:
        eng._audio_callback(block, len(block), None, None)
    assert not eng.error_flag
    return audio.ravel()


def test_exact_play_and_export_with_raw_controllers(app, tmp_path, monkeypatch):
    b = app.bridge
    eng = b.engine
    eng._stream_samples = 0
    inp = MidiInput()
    inp.queue = bridge._MidiRouter(b)

    def send(kind, **kwargs):
        inp._on_message(mido.Message(kind, **kwargs))
        inp.queue.flush()
        assert not inp.error_flag and not inp.queue.error_flag

    app.begin_performance()
    blocks(eng, 3)
    send("note_on", note=60, velocity=85)
    stream = [blocks(eng, 22)]
    send("control_change", control=64, value=127)
    send("control_change", control=1, value=47)
    send("pitchwheel", pitch=1590)
    send("note_on", note=62, velocity=93)
    stream.append(blocks(eng, 14))
    send("note_off", note=60)
    send("note_off", note=62)
    send("control_change", control=64, value=0)
    stream.append(blocks(eng, 34))
    result = app.finish_performance()
    audio = np.concatenate(stream)
    assert len(result['notes']) == 2 and np.max(abs(audio)) > .001
    assert app.performance_exists(result['id'])
    played = []
    monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace(play=lambda y, sr, **kw: played.append(y)))
    from ui.playback import Playback
    monkeypatch.setattr("ui.playback.playback", Playback())
    assert app.play_performance(result["id"], 10)["ok"]
    np.testing.assert_array_equal(played[0], audio)
    opts = {"recorded_id": result["id"]}
    for fmt, ext in [("wav_neural:violin", "wav"), ("midi", "mid")]:
        path = tmp_path / ("song." + ext)
        assert export_new(b, result["notes"], 75, fmt, path, opts)["ok"]
        assert not export_new(b, result["notes"], 75, fmt, path, opts)["ok"]
    wav, sr = sf.read(tmp_path / "song.wav")
    assert sr == eng.sr
    np.testing.assert_allclose(wav, audio, atol=1/32768, rtol=0)
    msgs = [m for m in mido.MidiFile(tmp_path / 'song.mid') if not m.is_meta]
    assert [m.type for m in msgs] == ['note_on','control_change','control_change','pitchwheel',
                                       'note_on','note_off','note_off','control_change']
    assert msgs[3].pitch == 1590 and msgs[2].value == 47 and msgs[7].value == 0
    assert msgs[5].note == 60 and msgs[4].note == 62
    path = performance_take.take_path(b, result['id'])
    path.rename(path.with_suffix('.missing'))
    assert not app.performance_exists(result["id"])
    assert not export_new(b, result["notes"], 75, "wav", tmp_path / "lost.wav", opts)["ok"]
    assert not (tmp_path / "lost.wav").exists()


def test_click_does_not_enter_take_or_change_bus(app):
    eng = app.bridge.engine
    eng._stream_samples = 0
    app.begin_performance()
    eng.recording.sounding = True
    eng.set_click(120)
    heard = blocks(eng, 10)
    assert abs(heard).max() > 0
    assert eng.recording.end == len(heard)
    assert not eng.recording.samples[:len(heard)].any()
    assert not app.finish_performance()['notes']


def test_no_stream_or_overflow_falls_back_to_roll(app):
    for limit in (0, 1):
        app.begin_performance()
        app.bridge.note_on(60, 90)
        if limit:
            rec = app.bridge.engine.recording
            rec.samples = np.zeros(1, np.float32)
            rec.sounding = True
            rec.append(np.ones(20))
        app.bridge.note_off(60)
        result = app.finish_performance()
        assert result["notes"] and "id" not in result and result["warning"]


def test_close_guard_waits_for_all_pending_jobs(app):
    app.bridge._capture_jobs = {"a": {"state":"done"}, "b": {"state":"extracting"}}
    assert not app._begin_close() and not app._closing
    app.bridge._capture_jobs["b"]["state"] = "done"
    assert app._begin_close()
    assert not app.save_timbre("late")["ok"]


def test_session_token(app):
    for invalid in ("../take", "0"*31, "g"*32, None):
        with pytest.raises(ValueError):
            app.performance_exists(invalid)
        assert "recorded_id" not in clean_session({"piano":{"recorded_id":invalid}})["piano"]
    data = {"recorded_id":"b"*32, "use_original":True, "snap_recording":False}
    app.bridge.save_session({"piano":data})
    restored = app.bridge.load_session()["piano"]
    assert all(restored[k] == v for k,v in data.items())


def test_key_timing_preserves_intervals_under_solo_handoff():
    notes = [{"midi": 60, "vel": 82, "start": 0, "len": .45, "art": "pluck"},
             {"midi": 63, "vel": 90, "start": .45, "len": .2, "art": "legato"}]
    events = [(1., "on", 60, 82), (1.45, "on", 63, 90),
              (1.49, "off", 60, 0), (1.65, "off", 63, 0)]
    recovered = performance_take.with_key_timing(notes, events)
    assert recovered[0]["len"] == .49 and recovered[1] == notes[1]
    assert performance_take.with_key_timing(notes, events[:1]) == notes
    assert notes[0]["len"] == .45


def test_close_notification_does_not_block_webkit(app):
    from ui.app_web import _guard_close

    class Closing:
        def __iadd__(self, fn):
            self.request = fn
            return self

    closing = Closing()
    ready = threading.Event()
    ready.set()
    flushed = threading.Event()
    notified = threading.Event()
    callbacks = []
    callers = []

    def evaluate(script, callback=None):
        if callback is not None:
            callbacks.append(callback)
            flushed.set()
        else:
            callers.append((threading.get_ident(), script))
            notified.set()

    app.main_window = SimpleNamespace(
        events=SimpleNamespace(loaded=ready, closing=closing), evaluate_js=evaluate,
    )
    app.bridge._capture_jobs = {"a": {"state": "extracting"}}
    _guard_close(app)
    assert closing.request() is False and flushed.wait(2)
    callbacks.pop()(True)
    assert notified.wait(2)
    assert callers[0][0] != threading.get_ident()
    assert "Still saving" in callers[0][1] and not app._closing
