"""Physical-time vibrato at the shared retrieval-to-render boundary."""

import numpy as np
import pytest
from scipy.signal import find_peaks

from neural.neural_take import ConditionedNN
from neural.perform import FPS, control_from_behavior
from neural.vibrato_retime import retime_cycles


def bank():
    feature = np.array([[69, 1, 1, 1, 1, 1, 1]], np.float32)
    traj = np.zeros((1, 4, 48), np.float32)
    t = np.linspace(0, 1, 48)
    traj[0, 0] = (10 + 15 * t) * np.sin(2 * np.pi * 6 * t)
    return ConditionedNN(feature, traj)


@pytest.mark.parametrize("target", [0.55, 1.0, 1.8])
def test_retrieved_vibrato_in_seconds(target):
    nn = bank()
    score = [dict(midi=69, dur=target, art=1)]
    args = dict(grid_lock=True, envelope="sustain")
    original = control_from_behavior(score, nn, **args)[0].flatten().numpy()
    rendered = (
        control_from_behavior(score, nn, preserve_vibrato_rate=True, **args)[0].flatten().numpy()
    )
    assert len(rendered) == round(target * FPS)
    if target == 1:
        np.testing.assert_array_equal(rendered, original)
    cents = 1200 * np.log2(rendered / 440)
    peaks, _ = find_peaks(cents, prominence=5)
    assert len(peaks) >= 3
    assert abs(FPS / np.median(np.diff(peaks)) - 6) < 0.9
    assert np.std(cents[len(cents) // 2 :]) > np.std(cents[: len(cents) // 2])


@pytest.mark.parametrize(
    "pitch,dur",
    [
        (np.zeros(48), 1),
        (np.linspace(-60, 90, 48), 1),
        (20 * np.sin(np.linspace(0, 3 * np.pi, 48)), 0.3),
        (20 * np.sin(np.linspace(0, 12 * np.pi, 48)), np.nan),
    ],
)
def test_uncertain_contours_use_exact_interpolation(pitch, dur):
    linear = np.interp(np.linspace(0, 47, 375), np.arange(48), pitch)
    np.testing.assert_array_equal(retime_cycles(pitch, dur, FPS, linear), linear)


def test_legacy_predictor_and_non_vibrato_notes_match_reference():
    nn = bank()

    class Legacy:
        def predict(self, feat):
            return nn.trajectories[0]

    for source, label in [(nn, 0), (nn, 2), (Legacy(), 1)]:
        score = [dict(midi=69, dur=1.6, art=label)]
        original = control_from_behavior(score, source, extra_dims=True)
        updated = control_from_behavior(score, source, extra_dims=True, preserve_vibrato_rate=True)
        for a, b in zip(original, updated):
            np.testing.assert_array_equal(a, b)


def test_separate_vibrato_runs_retain_rate_and_silent_gap():
    t = np.linspace(0, 1.7, 48)
    pitch = np.where((t < 0.72) | (t > 1), 24 * np.sin(2 * np.pi * 6 * t), 0)
    grid = np.linspace(0, t[-1], 850)
    linear = np.interp(grid, t, pitch)
    out = retime_cycles(pitch, t[-1], FPS, linear)
    for a, b in ((0, 0.71), (1.02, 1.69)):
        peaks, _ = find_peaks(out[(grid >= a) & (grid <= b)], prominence=10)
        assert len(peaks) >= 6
        assert abs(FPS / np.median(np.diff(peaks)) - 6) < 1
    gap = (grid >= 0.75) & (grid <= 0.96)
    np.testing.assert_array_equal(out[gap], linear[gap])


def test_piano_roll_edit_retrieves_again():
    from neural.neural_take import INSTRUMENTS

    if not all(INSTRUMENTS[i][k].exists() for i in ("trumpet", "violin") for k in ("traj", "ckpt")):
        pytest.skip("requires violin and trumpet banks and checkpoints")
    from tools.eval_vibrato_retime import piano_roll_edit

    first, edited = piano_roll_edit()
    assert (first["source_track"], first["source_note"]) != (
        edited["source_track"],
        edited["source_note"],
    )
    for record in (first, edited):
        assert abs(record["audio_rate_hz"] - record["source_rate_hz"]) < 1.0


@pytest.mark.parametrize("flat_tail", [False, True])
def test_live_handoff_requires_ongoing_vibrato(flat_tail):
    from neural.vibrato_retime import prepare_live_loop

    t = np.arange(250) / FPS
    cents = 20 * np.sin(2 * np.pi * 6 * t) if flat_tail else np.zeros(250)
    cents[t > 0.72] = 0
    f0 = 440 * np.exp2(cents / 1200)
    unchanged, cycle = prepare_live_loop(f0, 440, FPS)
    assert cycle is None
    np.testing.assert_array_equal(unchanged, f0)
