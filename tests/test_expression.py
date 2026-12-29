"""Expression regressions using a synthetic, local behavior library."""

import json

import numpy as np
import pytest
import torch

from neural import neural_take as nt
from neural.expression import get_reference, motion_features, reference_controls, select_rows
from ui.bridge_session import _clean_piano


class Tone:
    sr = 16000

    def render_control(self, f0, loud, **kwargs):
        # Deterministic envelope probe in place of the spectral decoder.
        return np.repeat(10 ** (loud * 0.4), self.sr // 250)


@pytest.fixture
def take(tmp_path, monkeypatch):
    monkeypatch.setattr(nt, "USER_STYLES_DIR", tmp_path)
    features = [
        [m, 0.25, float(i == 0), float(i == 2), float(i == 0), float(i == 2), 0]
        for i, m in enumerate([69, 71, 72])
    ]
    meta = [
        dict(t_on=i * 0.25, dur=0.25, src="sample", note_idx=i, midi=m, art=0, level_db=db)
        for i, (m, db) in enumerate(zip([69, 71, 72], [-18, -26, -18]))
    ]
    base = dict(features=features, trajectories=np.zeros((3, 4, 48)))
    np.savez(tmp_path / "old.npz", **base)
    np.savez(
        tmp_path / "sample.npz",
        **base,
        meta=json.dumps(meta),
        reference_hz=np.repeat([440, 493.88, 523.25], 50),
        reference_hop=0.005,
        reference_db=np.repeat([-18, -26, -18], 50),
        reference_level_hop=0.005,
        reference_level_start=0.0,
    )
    return nt.NeuralTake("cpu", ui_timbres=True)


def test_reference_pitch_timing_and_dynamics(take):
    ref = get_reference(take._custom_nn("sample"))
    score = ref.score()
    phrase = take._phrases(score, expressive=True, reference=ref)[0]
    f0, loud, *_ = reference_controls(ref, phrase, 1)
    assert f0[0, 25, 0] == pytest.approx(440)
    assert loud[0, 95, 0] == pytest.approx(-1)
    phrase[0]["midi"] += 12
    assert reference_controls(ref, phrase, 1)[0][0, 25, 0] == pytest.approx(880)
    audio, sr = take.render(score, Tone(), "sample", performance="reference", dynamics="source")
    assert audio[sr // 8] > 2 * audio[3 * sr // 8]
    with pytest.raises(ValueError, match="needs 3 notes"):
        take.render(score[:-1], Tone(), "sample", performance="reference")
    with pytest.raises(ValueError, match="Reimport"):
        take.render(score, Tone(), "old", performance="reference")


def test_search_and_straight_notes_do_not_change_shared_bank(take):
    bank = take._custom_nn("sample")
    notes = bank.reference.score()
    notes[1]["art"] = "straight"
    bank.last_idx = 2
    assert select_rows(bank, take._phrases(notes, expressive=True)[0]) == [0, 1, 2]
    audio, _ = take.render(
        notes, Tone(), "sample", performance="phrase", preserve_vibrato_rate=True
    )
    assert np.isfinite(audio).all() and bank.last_idx == 2


def test_old_library_velocity_order_and_classic_baseline(take):
    score = get_reference(take._custom_nn("sample")).score()

    def result(mode, velocities):
        notes = [dict(n, vel=v) for n, v in zip(score, velocities)]
        return take.render(notes, Tone(), "old", performance=mode, dynamics="midi")[0]

    a, b = [120, 50, 90], [50, 120, 90]
    assert np.array_equal(result("classic", a), result("classic", b))
    x, y = result("phrase", a), result("phrase", b)
    assert x[2000] > y[2000] and x[6000] < y[6000]


def test_rests_and_short_notes(take):
    notes = [dict(start=0.1, len=0.18, midi=69), dict(start=0.35, len=0.25, midi=71)]
    y, sr = take.render(notes, Tone(), "old", performance="phrase")
    assert not y[: int(sr * 0.1)].any()
    assert y[int(sr * 0.32)] < 0.1 * y[int(sr * 0.22)]
    for duration in (0.016, 0.032, 0.036):
        y, _ = take.render([dict(notes[0], len=duration)], Tone(), "old", performance="phrase")
        assert np.isfinite(y).all()
    with pytest.raises(ValueError, match="16 ms"):
        take.render([dict(notes[0], len=0.006)], Tone(), "old", performance="phrase")


def test_non_destructive_style_name(take, tmp_path):
    folder = tmp_path / "input"
    folder.mkdir()
    path = folder / "violin.npz"
    path.write_bytes(b"a")
    first = take.import_style(path, unique=True)
    path.write_bytes(b"b")
    second = take.import_style(path, unique=True)
    assert first != second and "violin" not in (first, second)
    assert (tmp_path / (first + ".npz")).read_bytes() == b"a"


def test_performance_session_defaults():
    opts = dict(performance="reference", dynamics="source")
    clean = _clean_piano(opts)
    assert all(clean[k] == v for k, v in opts.items())
    assert "performance" not in _clean_piano({"performance": "invalid"})


def test_motion_features_no_artificial_onset():
    x = torch.ones(1, 12, 1)
    out = motion_features(x, x, -x)
    assert out.shape == (1, 12, 3)
    assert torch.count_nonzero(out[:, :, 2]) == 0
