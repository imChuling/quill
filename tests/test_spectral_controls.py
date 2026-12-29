"""Spectral exports share two global voice controls with live playback."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event

import numpy as np
import pytest

from runtime.engine import Engine
from synth import voice
from tests.test_bridge import NOTES
from ui.bridge import QuillBridge
from ui.bridge_export import _SpectralControls


def test_rejected_render_preserves_the_latest_deferred_value():
    controls = _SpectralControls()
    applied = []
    controls.update(applied.append, 0.2)
    with controls.render():
        controls.update(applied.append, 0.4)
        with pytest.raises(RuntimeError, match="render is in progress"), controls.render():
            pytest.fail("Nested render entered the active job")
        assert applied == [0.2]
        controls.update(applied.append, 0.6)
        assert applied == [0.2]
    assert applied == [0.2, 0.6]
    with controls.render():
        assert applied == [0.2, 0.6]
        controls.update(applied.append, 0.8)
    assert applied == [0.2, 0.6, 0.8]


@pytest.mark.parametrize("abort", [False, True])
def test_spectral_updates_during_export(monkeypatch, tmp_path, abort):
    bridge = QuillBridge()
    entered, resume = Event(), Event()
    brightness, articulation = [], []
    monkeypatch.setattr(voice, "set_tone_tilt", brightness.append)
    monkeypatch.setattr(voice, "set_articulation_intensity", articulation.append)

    def render(engine, events, duration):
        entered.set()
        assert resume.wait(10)
        if abort:
            raise RuntimeError("interrupted")
        return np.zeros(engine.sr, dtype=np.float32)

    monkeypatch.setattr(Engine, "render_offline", render)
    with ThreadPoolExecutor(max_workers=1) as pool:
        job = pool.submit(bridge.export_take, NOTES, path=tmp_path / "export.wav")
        try:
            assert entered.wait(10)
            bridge.set_param("brightness", 0.25)
            bridge.set_param("artint", 0.75)
            bridge.set_param("brightness", 1.0)
            assert not brightness and not articulation
        finally:
            resume.set()
        result = job.result(timeout=10)
    assert result["ok"] is (not abort), result
    if abort:
        assert result["msg"] == "interrupted"
    assert brightness == [6.0]
    assert articulation == [1.5]
    bridge.set_param("brightness", 0.5)
    assert brightness == [6.0, 0.0]


def test_instant_wav_snapshots_the_live_envelope_and_vibrato(monkeypatch, tmp_path):
    bridge = QuillBridge()
    bridge.set_adsr(.12, .18, .67, .41)
    bridge.set_param("vibrate", .35)
    bridge.set_param("vibdepth", .56)
    expected = dict(bridge.engine.adsr), bridge.engine.vib_rate_hz, bridge.engine.vib_max_cents
    observed = []

    def render(engine, events, duration):
        assert engine is not bridge.engine
        assert engine.adsr is not bridge.engine.adsr
        bridge.set_adsr(.44, .22, .2, .1)
        bridge.set_param("vibrate", .91)
        bridge.set_param("vibdepth", .17)
        observed.append((engine.adsr, engine.vib_rate_hz, engine.vib_max_cents))
        return np.zeros(engine.sr, dtype=np.float32)

    monkeypatch.setattr(Engine, "render_offline", render)
    result = bridge.export_take(NOTES, path=tmp_path / "first.wav")
    assert result["ok"], result
    assert observed == [expected]
    assert observed[0][0] != bridge.engine.adsr
