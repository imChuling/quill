"""Api (pywebview js_api) → main-window pushes: which events reach the page and in what shape.

pywebview itself is not needed; a stub module stands in for `webview` so the Api class can be
built with fake bridge and window objects.
"""

import sys
import threading
import types
from pathlib import Path
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ui"))

if "webview" not in sys.modules:
    _stub = types.ModuleType("webview")
    _stub.OPEN_DIALOG = 10
    sys.modules["webview"] = _stub

from ui.app_web import Api  # noqa: E402


class _Win:
    def __init__(self):
        self.js = []

    def evaluate_js(self, s):
        self.js.append(s)


class _Bridge:
    def load_tone(self, name):
        return {"ok": True, "name": name, "disp": "Saved Tone", "f0": 220.0}

    def capture_stop(self):
        return {"ok": True, "name": "_last_capture", "disp": "Capture", "f0": 196.0}

    def capture_from_file(self, path):
        raise OSError(f"Error opening {path!r}: Format not recognised.")

    def bake_status(self):
        return {"state": "done", "name": "mybake"}


def _api():
    a = Api.__new__(Api)
    a._capture_gate = threading.Lock()
    a._closing = a._exporting = False
    a.bridge, a.main_window, a.capture_window = _Bridge(), _Win(), None
    return a


def test_desktop_playback_and_export_use_same_render_settings(monkeypatch, tmp_path):
    import numpy as np

    from neural.neural_take import UI_RENDER_DEFAULTS
    from ui.bridge import QuillBridge

    a = _api()
    a.bridge = QuillBridge()
    voice = Mock()
    voice.render.return_value = np.full(64, 0.2, dtype=np.float32), 16000
    monkeypatch.setattr(a.bridge, "_neural", lambda: voice)
    monkeypatch.setitem(sys.modules, "sounddevice", types.SimpleNamespace(play=Mock()))
    monkeypatch.setattr(sys.modules["webview"], "SAVE_DIALOG", 20, raising=False)
    path = tmp_path / "take.wav"
    a.main_window = Mock()
    a.main_window.create_file_dialog.return_value = str(path)
    notes = [{"midi": 60, "start": 0.0, "len": 0.5, "art": "slide"}]

    assert a.play_notes_neural(notes, 120, "glass", "violin")["ok"]
    playback = voice.render.call_args
    assert a.export_take(notes, 120, "wav_neural:glass", {"behavior": "violin"})["ok"]
    assert path.exists() and voice.render.call_args == playback
    assert all(playback.kwargs[k] == v for k, v in UI_RENDER_DEFAULTS.items())
    assert a.play_notes_neural(notes, timing=0.0, continuity=0.0)["ok"]
    assert voice.render.call_args.kwargs["timing"] == voice.render.call_args.kwargs["continuity"] == 0.0


def test_load_tone_does_not_announce_a_capture():
    """Picking a saved tone syncs the name but must not fire quillCaptured, which would flip
    the page's pair to the unsaved capture and point the roll at _last_capture.npz."""
    a = _api()
    a.load_tone("saved")
    js = "\n".join(a.main_window.js)
    assert "quillToneName" in js and "quillCaptured" not in js


def test_capture_stop_announces_the_capture():
    a = _api()
    a.capture_stop()
    assert any("quillCaptured" in s for s in a.main_window.js)


def test_file_capture_failure_is_a_result_not_an_exception():
    """A dropped non-audio file must come back as {ok: False, msg} so both pages can show it;
    an exception would reject the JS promise and leave the window on "Analysing…"."""
    a = _api()
    for call in (a.capture_path, a.capture_stem):
        r = call("/nope/file.mid")
        assert r["ok"] is False and "Format not recognised" in r["msg"]
    assert not a.main_window.js


def test_bake_done_refreshes_both_timbre_lists():
    a = _api()
    a._bake_announced = False
    a.bake_status()
    js = "\n".join(a.main_window.js)
    assert "quillRefreshTones" in js and "quillRefreshInstruments" in js


def test_split_a_song_says_what_is_missing_before_asking_for_a_file(monkeypatch):
    import importlib.util

    a = _api()
    a.main_window = Mock()
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    r = a.pick_song()
    assert not r["ok"] and "Demucs" in r["msg"]
    a.main_window.create_file_dialog.assert_not_called()


def test_older_autosave_cannot_overwrite_close_snapshot():
    import threading

    api = _api()
    api._session_lock = threading.Lock()
    api._saved_revision = 0
    api.bridge.save_session = Mock(return_value={"ok": True})
    assert api.save_session({"tempo": 100}, 2)["ok"]
    assert api.save_session({"tempo": 80}, 1)["superseded"]
    api.bridge.save_session.assert_called_once_with({"tempo": 100})
    assert api.save_session({"tempo": 110})["ok"]


def test_late_behavior_request_cannot_replace_a_newer_choice():
    import threading

    api = _api()
    api._behavior_lock = threading.Lock()
    api._behavior_revision = 0
    calls = []

    def select(name):
        calls.append(name)
        return {"ok": True, "ready": True}

    api.bridge.set_live_behavior = select
    assert api.set_live_behavior("second", 2)["ok"]
    assert not api.set_live_behavior("first", 1)["ok"]
    assert api.set_live_behavior(None, 3)["ok"]
    assert not api.set_live_behavior("second", 2)["ok"]
    assert api.set_live_behavior("legacy")["ok"]
    assert calls == ["second", None, "legacy"]


def test_failed_warmup_notifies_the_requested_behavior():
    import threading

    api = _api()
    api._behavior_lock = threading.Lock()
    api._behavior_revision = 0
    api.bridge.set_live_behavior = lambda name: {"ok": True, "ready": False}
    api.bridge.live_behavior_status = lambda: {"name": None, "ready": False, "error": "missing"}
    notified = threading.Event()
    messages = []

    def notify(message):
        messages.append(message)
        notified.set()

    api._refresh_main = notify
    api.set_live_behavior("broken", 4)
    assert notified.wait(2)
    assert 'quillLiveBehavior("broken",false,"missing"' in messages[0]
    assert messages[0].endswith(",4)")


def test_restore_air_respects_zero_and_skips_a_superseded_tone():
    import threading

    api = _api()
    changes = []
    api.bridge._state_lock = threading.Lock()
    api.bridge._page_selection = 2
    api.bridge.set_param = lambda key, value: changes.append((key, value))
    api.bridge.load_tone = lambda *args: {"ok": True, "noise": .24}
    api.load_tone("old", 1, .6)
    api.load_tone("new", 2, 0)
    assert changes == [("noise", 0)]
    assert "quillSetKnob" not in "".join(api.main_window.js)
    api.load_tone("manual", 3)
    assert "quillSetKnob" in api.main_window.js[-1]


def test_export_refuses_another_dialog_and_close_until_cancelled(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    monkeypatch.setattr(sys.modules["webview"], "SAVE_DIALOG", 20, raising=False)
    page = _api()
    started, cancel = threading.Event(), threading.Event()
    notes = [{"midi": 60}]

    def dialog(*args, **kwargs):
        started.set()
        assert cancel.wait(5)
        return None

    page.main_window.create_file_dialog = Mock(side_effect=dialog)
    with ThreadPoolExecutor(1) as pool:
        job = pool.submit(page.export_take, notes)
        try:
            assert started.wait(2)
            assert not page._begin_close()
            assert not page.export_take(notes, fmt="midi")["ok"]
            assert page.main_window.create_file_dialog.call_count == 1
        finally:
            cancel.set()
        assert job.result()["msg"] == "cancelled"
    assert page.export_take(notes)["msg"] == "cancelled"
    assert page._begin_close()
    assert not page.export_take(notes)["ok"]
    assert page.main_window.create_file_dialog.call_count == 2
