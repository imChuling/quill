"""Play and Stop in the desktop app: a stopped render stays silent, and the output is used by one thread at a time."""

import sys
import threading
import time
import types

import numpy as np
import pytest

from ui.bridge import QuillBridge
from ui.playback import Playback


class Output:
    """Stands in for sounddevice and records what reaches the device."""

    def __init__(self):
        self.log, self.inside, self.most = [], 0, 0

    def _call(self, entry):
        self.inside += 1
        self.most = max(self.most, self.inside)
        time.sleep(0.001)
        self.log.append(entry)
        self.inside -= 1

    def play(self, audio, sr, device=None):
        self._call(("play", len(audio)))

    def stop(self):
        self._call(("stop", 0))


@pytest.fixture
def out(monkeypatch):
    fake = Output()
    monkeypatch.setitem(sys.modules, "sounddevice", fake)
    return fake


@pytest.fixture
def bridge(monkeypatch, out):
    monkeypatch.setattr("ui.playback.playback", Playback())
    return QuillBridge()


def slow_render(bridge, monkeypatch):
    """Renders block until released. The buffer length tells the phrases apart."""
    started, release = threading.Event(), threading.Event()

    def render(notes, instrument, opts):
        if len(notes) == 1:
            started.set()
            assert release.wait(5)
        return np.zeros(len(notes) * 100, np.float32), 16000

    monkeypatch.setattr(bridge, "_render_neural", render)
    return started, release


def played(out):
    return [n for kind, n in out.log if kind == "play"]


def test_stop_during_render_keeps_it_silent(bridge, monkeypatch, out):
    started, release = slow_render(bridge, monkeypatch)
    result = {}
    t = threading.Thread(target=lambda: result.update(bridge.play_notes_neural([1], take=10)))
    t.start()
    assert started.wait(5)
    bridge.stop_playback(11)
    release.set()
    t.join(5)
    assert result["stopped"] and not result["ok"] and played(out) == []
    assert bridge.play_notes_neural([1, 2], take=12)["ok"] and played(out) == [200]


def test_second_play_replaces_a_slow_first_one(bridge, monkeypatch, out):
    started, release = slow_render(bridge, monkeypatch)
    t = threading.Thread(target=bridge.play_notes_neural, args=([1],))
    t.start()
    assert started.wait(5)
    assert bridge.play_notes_neural([1, 2])["ok"]
    release.set()
    t.join(5)
    assert played(out) == [200]


def test_late_stop_belongs_to_the_play_before_it(out):
    p = Playback()
    assert p.play(p.request(20), np.zeros(3), 16000)
    p.stop(19)
    assert out.log == [("play", 3)]
    p.stop(21)
    assert out.log[-1] == ("stop", 0)


def test_late_stop_still_ends_the_older_sound(out):
    p = Playback()
    assert p.play(p.request(10), np.zeros(3), 16000)
    take = p.request(12)
    p.stop(11)
    assert out.log[-1] == ("stop", 0)
    assert p.play(take, np.zeros(4), 16000)


def test_page_stop_reaches_a_preview_started_in_python(out):
    p = Playback()
    p.play(p.request(), np.zeros(3), 16000)
    time.sleep(0.003)
    p.stop(int(time.time() * 1000))
    assert out.log[-1] == ("stop", 0)


def test_overlapping_calls_use_the_output_one_at_a_time(out):
    p = Playback()
    calls = [p.stop] * 48 + [lambda: p.play(p.request(), np.zeros(2), 16000)] * 8
    threads = [threading.Thread(target=c) for c in calls]
    for t in threads:
        t.start()
    for t in threads:
        t.join(5)
    assert sum(kind == "stop" for kind, _ in out.log) == 48 and out.most == 1


def test_audio_status_needs_a_running_callback(monkeypatch):
    monkeypatch.setitem(
        sys.modules, "sounddevice", types.SimpleNamespace(query_devices=lambda i: {"name": f"Device {i}"})
    )
    b = QuillBridge()
    assert b.audio_status() == {"on": False, "name": None}
    b.engine._stream = types.SimpleNamespace(active=True, device=3)
    b.engine._stream_samples = 512
    assert b.audio_status() == {"on": True, "name": "Device 3"}
    assert b.audio_status() == {"on": False, "name": "Device 3"}  # no new audio since the last poll
    b.engine._stream_samples = 1024
    assert b.audio_status()["on"]
    b.engine._stream.active = False
    b.engine._stream_samples = 2048
    assert not b.audio_status()["on"]
    b.engine._stream = None


def test_delayed_live_plan_cannot_restart_after_stop(bridge, monkeypatch):
    started, release = threading.Event(), threading.Event()
    original = bridge._gi.notes_to_events

    def delayed(notes):
        started.set()
        assert release.wait(5)
        return original(notes)

    monkeypatch.setattr(bridge._gi, "notes_to_events", delayed)
    notes = [{"midi": 60, "start": 0, "len": 0.4, "vel": 99, "art": "pluck"}]
    t = threading.Thread(target=bridge.play_notes, args=(notes, 120, True, 4, 10))
    t.start()
    assert started.wait(5)
    bridge.stop_playback(11)
    release.set()
    t.join(5)
    assert not t.is_alive() and bridge.engine._sched == []
    assert not bridge.play_notes(notes, take=9)


def test_late_stop_preserves_newer_live_plan_and_click(bridge, monkeypatch):
    calls = []
    monkeypatch.setattr(bridge.engine, "set_click", lambda bpm, **kw: calls.append(bpm))
    notes = [{"midi": 60, "start": 0, "len": 0.4, "vel": 99, "art": "pluck"}]
    assert bridge.play_notes(notes, 98, True, 4, 30)
    bridge.stop_playback(29)
    assert not bridge.set_roll_click(None, 4, 28)
    assert len(bridge.engine._sched) == 2 and calls == [98]
    bridge.stop_playback(31)
    assert bridge.engine._sched == [] and calls == [98, None]


def test_slow_instant_selection_cannot_replace_another_timbre(bridge, monkeypatch):
    entered, resume = threading.Event(), threading.Event()
    apply = bridge._apply_snapshot
    results = []

    def delayed(snap, name, disp, ticket):
        if not entered.is_set():
            entered.set()
            assert resume.wait(5)
        return apply(snap, name, disp, ticket)

    monkeypatch.setattr(bridge, "_apply_snapshot", delayed)
    t = threading.Thread(target=lambda: results.append(bridge.load_tone("__default__", 2)))
    t.start()
    assert entered.wait(5)
    assert bridge.load_tone("__default__", 3)["ok"]
    selected = bridge._last_snap
    bridge.params["noise"] = 0.31
    resume.set()
    t.join(5)
    assert not results[0]["ok"]
    assert not bridge.load_tone("__default__", 1)["ok"]
    assert not bridge.load_trained_timbre("violin", selection=2)["ok"]
    assert bridge._last_snap is selected and bridge.params["noise"] == 0.31
