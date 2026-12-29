"""Desktop DDSP integration. No MIDI or sound device needed."""

import numpy as np
import pytest
import soundfile as sf

from desktop.trained_keys import NoteAudio
from neural.neural_take import available_instruments
from ui.bridge import QuillBridge
from ui.bridge_session import clean_session


@pytest.fixture
def trained():
    if "violin" not in available_instruments():
        pytest.skip("Requires the local violin research assets")
    b = QuillBridge()
    b.set_expressive_keys(True)
    assert b.load_trained_timbre("violin")["ok"]
    assert b.set_live_behavior("violin", wait=True)["ok"]
    return b


def test_loaded_model_and_original_roll(trained):
    from neural.neural_take import INSTRUMENTS

    b = trained
    assert b._trained.take.voice("violin")._ckpt == INSTRUMENTS["violin"]["ckpt"]
    notes = [dict(start=0, len=.44, midi=65, vel=90, art="vibrato")]
    y, sr = b._render_neural(notes, "violin")
    assert sr == 16000 and np.std(y) > .001
    assert not b.load_trained_timbre("unknown")["ok"]
    assert b._trained.key == "violin"
    assert b.load_tone("__default__")["ok"]
    assert b._trained is None


def test_keys_note_off_loop_and_recording(trained):
    b = trained
    b.record_start()
    events = []
    for t, method, args in [(0,b.note_on,(67,93)), (.4,b.note_on,(69,87)), (.42,b.note_off,(67,)),
                            (3.1,b.note_off,(69,))]:
        method(*args)
        ev = b._q.get_nowait()
        if ev.kind != "off":
            assert isinstance(ev.value, NoteAudio)
            ev.value.future.result(timeout=10)
            assert ev.value.complete
        events.append((t,*ev))
    assert len(b.record_stop()) == 2
    y = b.engine.render_offline(events, 3.6)
    sr = b.engine.sr
    assert not b.engine.error_flag and not b.engine.trained
    assert np.isfinite(y).all() and abs(y).max() < 1
    assert np.std(y[2*sr:3*sr])>.001 and np.max(abs(y[-sr//5:]))==0


def test_monitor_export_uses_fresh_cursor(trained, tmp_path):
    b = trained
    score = [dict(midi=67, vel=100, start=.2, len=.3, art="pluck"),
             dict(midi=69, vel=90, start=.5, len=.35, art="legato")]
    opts = dict(performance="keys",behavior="violin")
    path = tmp_path / "keys.wav"
    r = b.export_take(score, fmt="wav_neural:violin", path=path, neural_opts=opts)
    assert r["ok"], r
    y, sr = sf.read(path)
    assert sr == b.engine.sr and np.max(abs(y[:sr//6])) < .0001 and np.std(y)>.001
    assert b._live_player.row is None
    with pytest.raises(ValueError):
        b._render_neural(score, "violin", dict(opts,behavior="other"))


def test_model_selection_is_boolean_only():
    assert clean_session({"trained_sound": False})["trained_sound"] is False
    assert "trained_sound" not in clean_session({"trained_sound": "false"})
