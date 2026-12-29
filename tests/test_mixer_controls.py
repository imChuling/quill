"""Probe the trained playback lane with ramps and constant samples."""

from types import SimpleNamespace

import numpy as np
import pytest

from desktop.key_pipeline import NoteAudio
from desktop.trained_keys import DesktopEngine
from runtime.engine import Event


def mix(samples, events):
    engine = DesktopEngine(SimpleNamespace(sr=44100, K=1))
    note = NoteAudio.from_samples(samples)
    engine._sched = [(0, Event("ctl", 60, 96, note)), *events]
    out = np.empty(len(samples), np.float32)
    for start in range(0, len(out), engine.blocksize):
        block = out[start:start + engine.blocksize]
        engine.process_block(block, len(block), start)
    assert not engine.error_flag
    return out


def test_pitch_bend_changes_playback_rate_and_returns_to_unity():
    ramp = np.arange(512, dtype=np.float32) / 1024
    out = mix(ramp, [(23, Event("bend", -1, 0, 2)), (311, Event("bend", -1, 0, 0))])
    # A linear ramp reveals the read position, including fractional samples.
    indices = np.arange(400)
    expected = indices + np.clip(indices - 23, 0, 311 - 23) * (2 ** (2 / 12) - 1)
    np.testing.assert_allclose(out[:400], np.tanh(expected / 1024), atol=1e-7)


@pytest.mark.parametrize("pedal", [False, True])
def test_release_starts_at_key_up_or_pedal_up(pedal):
    events = [(103, Event("off", 60, 0, 0))]
    if pedal:
        events = [(21, Event("pedal", -1, 0, 1)), *events, (531, Event("pedal", -1, 0, 0))]
    out = mix(np.full(8192, 0.25), events)
    start = 531 if pedal else 103
    length = int(0.14 * 44100)
    np.testing.assert_allclose(out[:start], np.tanh(0.25), atol=1e-7)
    assert np.all(np.diff(out[start:start + length]) < 0)
    np.testing.assert_allclose(out[start + length // 2], np.tanh(0.25 / 4), atol=1e-7)
    assert np.count_nonzero(out[start + length:]) == 0
