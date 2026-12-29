"""Capture/keyboard regressions independent of local assets and hardware."""

import json

import numpy as np
import pytest
import soundfile as sf

from desktop.capture_behavior import segment
from desktop.live_behavior import LiveBehavior
from neural.expression import Reference
from neural.neural_take import ConditionedNN
from tools import extract_style


SR = 44100


def tone(hz):
    return (0.4 * np.sin(np.cumsum(hz) * (2 * np.pi / SR))).astype(np.float32)


@pytest.mark.parametrize("depth", [0, 20, 35, 45, 60, 100])
def test_continuous_note_does_not_retrigger_each_cycle(depth):
    t = np.arange(2 * SR) / SR
    f = 330 * np.exp2(depth * np.sin(2 * np.pi * 6 * t) / 1200)
    notes = segment(tone(f), SR, f[::256], t[::256])
    assert len(notes) == 1
    assert notes[0][1] - notes[0][0] > 1.95


def test_repeated_key_step_and_silence():
    t = np.arange(2 * SR) / SR
    f = np.where(t < 1.0, 330.0, 330 * 2 ** (1 / 12))
    y = tone(f)
    gap = (t > 0.42) & (t < 0.55)
    f[gap] = np.nan
    y[gap] = 0
    notes = segment(y, SR, f[::256], t[::256])
    assert len(notes) == 3
    assert notes[0][1] < notes[1][0]
    np.testing.assert_allclose([n[2] for n in notes], [64, 64, 65], atol=0.04)
    assert segment(np.zeros_like(y), SR, np.full_like(t[::256], np.nan), t[::256]) == []


@pytest.mark.parametrize("depth", [0, 40])
def test_one_note_transfer_preserves_source_clock_and_midi_center(tmp_path, monkeypatch, depth):
    t = np.arange(2 * SR) / SR
    motion = depth * np.sin(2 * np.pi * 5.5 * t)
    hz = 330 * np.exp2(motion / 1200)
    wav = tmp_path / "held.wav"
    sf.write(wav, tone(hz), SR)
    monkeypatch.setattr(extract_style, "track_f0", lambda *_: (hz[::256], t[::256]))
    path = tmp_path / "held.npz"
    extract_style.extract(wav, path, verbose=False, capture=True)
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["meta"]))
        assert len(meta) == 1 and meta[0]["art"] == int(depth > 0)
        bank = ConditionedNN(data["features"], data["trajectories"], meta=meta)
        bank.reference = Reference.load(data, meta)
    player = LiveBehavior(bank, "sustain", "held")
    for midi in (60, 71):
        ctrl = player.controls(midi, 97, "pluck", -1, 1, 1.0, 1, sequential=False)
        f, amp, fps, tilt, noise, loop, shape = ctrl
        assert len(f) == len(amp) == len(tilt) == len(noise)
        assert shape[0] == 97 and np.isfinite(f).all()
        cents = 1200 * np.log2(f / (440 * 2 ** ((midi - 69) / 12)))
        if depth:
            # A fixed hold should retain both phase and rate across a full second.
            assert len(f) > fps
            idx = np.arange(20, int(fps))
            want = depth * np.sin(2 * np.pi * 5.5 * idx / fps)
            assert np.corrcoef(want, cents[idx])[0, 1] > 0.98
            assert loop is not None and np.ptp(loop) > 45
        else:
            assert np.max(abs(cents)) < 1
            np.testing.assert_array_equal(loop, [0])
