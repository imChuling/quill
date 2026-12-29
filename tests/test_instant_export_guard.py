"""Check the file path used by the roll with an Instant timbre and a behavior."""

import threading

import numpy as np
import pytest
import soundfile as sf

from desktop.exchange import export_new
from ui.bridge_export import BridgeExportMixin, _spectral_controls
from ui.bridge_neural import BridgeNeuralMixin


class _Instrument(BridgeExportMixin, BridgeNeuralMixin):
    def __init__(self):
        self.value = .25
        self.started = threading.Event()
        self.resume = threading.Event()

    def change(self, value):
        self.value = value

    def _render_neural_once(self, notes, instrument, opts=None):
        # Simulate a voice reading a process-wide level at each block.
        first = np.full(256, self.value)
        self.started.set()
        assert self.resume.wait(timeout=5)
        return np.r_[first, np.full(256, self.value)], 44100


def test_instant_export_defers_updates_until_the_next_file(tmp_path):
    player = _Instrument()

    def render(name):
        return export_new(player, [{"midi": 60}], 120, "wav_neural:tone:glass",
                          tmp_path / name, {"behavior": "bow"})

    job = threading.Thread(target=render, args=("first.wav",))
    job.start()
    try:
        assert player.started.wait(timeout=5)
        _spectral_controls.update(player.change, .375)
        _spectral_controls.update(player.change, .5)
    finally:
        player.resume.set()
        job.join(timeout=5)
    assert not job.is_alive()
    assert np.all(sf.read(tmp_path / "first.wav")[0] == .25)
    assert render("second.wav")["ok"]
    assert np.all(sf.read(tmp_path / "second.wav")[0] == .5)


def test_failed_instant_render_releases_pending_writes(monkeypatch):
    player = _Instrument()

    def fail(*args):
        _spectral_controls.update(player.change, .5)
        assert player.value == .25
        raise ValueError("render failed")

    monkeypatch.setattr(player, "_render_neural_once", fail)
    with pytest.raises(ValueError, match="render failed"):
        player._render_neural([{"midi": 60}], "tone:glass")
    assert player.value == .5


@pytest.mark.parametrize("first", ["wav", "wav_neural:tone:a"])
@pytest.mark.parametrize("second", ["wav", "wav_neural:tone:b"])
def test_spectral_exports_reject_overlap_across_players(first, second, monkeypatch, tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    from runtime.engine import Engine
    from ui.bridge import QuillBridge

    player, other = QuillBridge(), QuillBridge()
    started, resume = threading.Event(), threading.Event()
    notes = [dict(midi=60, start=0., len=.35, vel=80, art="pluck")]
    voice = _Instrument()

    def samples():
        before = voice.value
        if not started.is_set():
            started.set()
            assert resume.wait(10)
        return np.r_[np.full(256, before), np.full(256, voice.value)]

    monkeypatch.setattr(Engine, "render_offline", lambda *a: samples())
    monkeypatch.setattr(QuillBridge, "_render_neural_once", lambda *a: (samples(), 44100))
    with ThreadPoolExecutor(max_workers=2) as pool:
        job = pool.submit(export_new, player, notes, 100, first, tmp_path / "a.wav", {})
        try:
            assert started.wait(5)
            _spectral_controls.update(voice.change, .375)
            _spectral_controls.update(voice.change, .5)
            blocked = pool.submit(export_new, other, notes, 100, second, tmp_path / "b.wav", {})
            result = blocked.result(timeout=2)
            assert not result["ok"] and "render" in result["msg"].lower()
            assert not (tmp_path / "b.wav").exists()
            assert voice.value == .25
        finally:
            resume.set()
        assert job.result(timeout=5)["ok"]
    assert voice.value == .5
    assert export_new(other, notes, 100, second, tmp_path / "b.wav", {})["ok"]


def test_offline_playback_cannot_enter_an_active_spectral_export():
    player = _Instrument()
    player.resume.set()
    with _spectral_controls.render():
        result = player.play_notes_neural([{"midi":60}], 120, "tone:glass")
        assert not result["ok"] and "render" in result["msg"].lower()
