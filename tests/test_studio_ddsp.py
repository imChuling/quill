"""Public Studio tests with known control signals and deterministic voices."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from runtime.gesture import GestureInterpreter
from ui.bridge_session import clean_session
from ui.sound_controls import NEUTRAL, settings
from ui.studio_ddsp import VoiceInsert, pitch_curve, stagger

FPS = 250


def test_neutral_is_identity_and_old_sessions_have_no_expression_insert():
    hz = np.full(512, 440.0)
    assert pitch_curve(hz, 69, FPS, NEUTRAL) is hz
    assert not settings({"body": 0.8}).decoder_active
    assert settings({}).bypass
    raw = {"output": dict(depth=1, rate=0.2, slide=0.3, pick=0.1, air=0.9, touch=0.4, spread=0.2)}
    assert clean_session(raw)["output"] == raw["output"]


def test_measured_cycles_keep_their_center_and_duration():
    t = np.arange(5 * FPS) / FPS
    cents = 22 * np.cos(2 * np.pi * 5 * t)
    hz = 440 * np.exp2(cents / 1200)
    original = hz.copy()

    def check(**changes):
        y = pitch_curve(hz, 69, FPS, settings(changes))
        assert len(y) == len(hz) and np.isfinite(y).all()
        np.testing.assert_array_equal(hz, original)
        return 1200 * np.log2(y[125:-125] / 440)

    half = check(depth=0.25)
    assert np.ptp(half) == pytest.approx(22.0, abs=0.15)
    assert abs(half.mean()) < 0.1
    for rate in (0.0, 0.8, 1.0):
        x = check(rate=rate)
        freq = np.argmax(abs(np.fft.rfft(x * np.hanning(len(x)), 10000))) * FPS / 10000
        assert freq == pytest.approx(5 * 2 ** (rate - 0.5), abs=0.035)
        assert abs(x.mean()) < 1.0
        assert np.max(abs(np.diff(x))) < 5.0


def test_manual_vibrato_requires_explicit_depth_on_straight_notes():
    hz = np.full(600, 440.0, np.float32)
    assert pitch_curve(hz, 69, FPS, settings(dict(rate=1))) is hz
    x = pitch_curve(hz, 69, FPS, settings(dict(depth=1)))
    assert np.ptp(x[:30]) == 0 and np.ptp(x[90:]) > 10
    assert not np.array_equal(x, pitch_curve(hz, 69, FPS, settings(dict(depth=1, rate=0.1))))


def test_slide_changes_arrival_without_changing_sustain():
    cents = np.r_[np.linspace(-400.0, 0.0, 41), np.zeros(460)]
    hz = 440 * np.exp2(cents / 1200)
    for v in (0.0, 1.0):
        y = pitch_curve(hz, 69, FPS, settings(dict(slide=v)), 65, True)
        assert y[0] == hz[0]
        assert np.argmax(y > 432) == pytest.approx(36 * 2 ** (2 * v - 1), abs=2)
        np.testing.assert_array_equal(y[100:], hz[100:])
    flat = np.full(500, 440.0)
    slow = settings(dict(slide=1.0))
    assert pitch_curve(flat, 69, FPS, slow) is flat
    assert pitch_curve(flat, 69, FPS, slow, 65)[0] == pytest.approx(hz[0])


class Decoder:
    harm = SimpleNamespace(sr=16000)

    def __call__(self, f0, loud, noise_gain):
        return f0 + noise_gain * loud


def test_air_changes_only_the_noise_path_and_pick_only_the_attack():
    voice = Decoder()
    x = torch.ones(1, 4800)
    dry = x.clone()
    for v in (0.0, 0.5, 1.0):
        shape = settings(dict(air=v, pick=1.0))
        model = VoiceInsert(voice, shape, (0.04,))
        y = model(x, x, noise_gain=0.6)
        gain = 1 + 0.6 * 10 ** (0.9 * (v - 0.5))
        torch.testing.assert_close(y[:, :640], x[:, :640] * gain)
        assert float(y[0, 640]) == pytest.approx(gain * 10**0.3)
        torch.testing.assert_close(y[:, 1680:], x[:, 1680:] * gain)
        assert torch.equal(x, dry)


def test_strum_spacing_is_private_and_consumed_once():
    gi = GestureInterpreter()
    original = gi.strum_spread
    notes = [dict(start=0.1, art="strum", midi=m) for m in (60, 64, 67)]
    out = stagger(notes, gi, 0.5)
    assert [n["start"] for n in out] == pytest.approx([0.1, 0.139, 0.178])
    assert all(n["art"] == "pluck" for n in out)
    assert all(n["start"] == 0.1 and n["art"] == "strum" for n in notes)
    assert gi.strum_spread == original


def test_rolled_manual_keys_return_to_neutral():
    from desktop.trained_keys import render_keys
    from tests.test_key_stability import NOTES, instrument

    b = instrument()
    b._live_ready = False
    b._live_player = None
    b._live_behavior = None
    b.set_output({})
    ref = render_keys(b, NOTES, None)[0]
    for name in ("rate", "depth", "slide", "touch"):
        params = {name: 1.0}
        if name == "rate":
            params["depth"] = 0.8
        b.set_output(params)
        audio = render_keys(b, NOTES, None)[0]
        assert np.isfinite(audio).all() and not np.array_equal(ref, audio)
    b.set_output({})
    np.testing.assert_array_equal(ref, render_keys(b, NOTES, None)[0])
