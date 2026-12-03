"""Loudness leveling shared by every finished render (neural/loudness.py)."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from neural.loudness import PEAK_CEILING, TARGET_LUFS, integrated_lufs, level  # noqa: E402


def _sine(sr, hz=1000.0, seconds=3.0, amp=1.0):
    return amp * np.sin(2 * np.pi * hz * np.arange(int(sr * seconds)) / sr)


@pytest.mark.parametrize("sr", [16000, 44100, 48000])
def test_meter_matches_the_bs1770_reference(sr):
    # a full-scale 1 kHz sine reads -3.01 LUFS at any sample rate
    assert integrated_lufs(_sine(sr), sr) == pytest.approx(-3.01, abs=0.15)
    assert integrated_lufs(_sine(sr, amp=0.1), sr) == pytest.approx(-23.01, abs=0.15)


def test_sustained_and_plucked_renders_end_at_the_same_loudness():
    sr = 16000
    sustained = _sine(sr, 440.0, amp=0.9)
    t = np.arange(sr * 3) / sr
    plucked = 0.9 * np.sin(2 * np.pi * 440.0 * t) * np.exp(-6.0 * (t % 0.5))  # six decaying notes
    before = integrated_lufs(sustained, sr) - integrated_lufs(plucked, sr)
    a, b = level(sustained, sr), level(plucked, sr)
    assert before > 5.0  # peak normalization leaves them far apart
    assert integrated_lufs(a, sr) == pytest.approx(TARGET_LUFS, abs=0.1)
    assert integrated_lufs(b, sr) == pytest.approx(TARGET_LUFS, abs=0.1)
    assert a.dtype == np.float32 and max(np.abs(a).max(), np.abs(b).max()) <= PEAK_CEILING + 1e-6


def test_peak_cap_wins_over_the_target_and_edge_cases_are_safe():
    sr = 16000
    click = np.zeros(sr * 2)
    click[::4000] = 1.0  # all peak, almost no energy: the target would need a gain far above the ceiling
    out = level(click, sr)
    assert np.abs(out).max() == pytest.approx(PEAK_CEILING, abs=1e-6)
    assert integrated_lufs(out, sr) < TARGET_LUFS
    assert not level(np.zeros(sr), sr).any()  # silence stays silent
    short = level(_sine(sr, seconds=0.1, amp=0.2), sr)  # too short to measure: peak normalization
    assert np.abs(short).max() == pytest.approx(PEAK_CEILING, abs=1e-3)
