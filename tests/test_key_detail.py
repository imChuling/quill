"""Standalone controller and calibration checks, without private recordings."""

from types import SimpleNamespace

import numpy as np
import pytest

from desktop.key_detail import pitch_contour, sustain


def controls():
    return (np.full(240, 440.0), np.ones(240), 250, np.zeros(240), np.ones(240), None, (110, 1, 0))


@pytest.mark.parametrize("note", [48, 69, 81])
def test_follow_relative_pitch_preserves_key_and_bounds(note):
    raw = 52 * np.sin(np.arange(270) * 2 * np.pi * 6 / 250)
    player = SimpleNamespace(row=2, motion={2: None}, fine_pitch={2: raw})
    ctl = controls()
    assert pitch_contour(player, note, 2, 1.0, ctl) is ctl
    nominal = 440 * 2 ** ((note - 69) / 12)
    for label in [0, 1]:
        x = pitch_contour(player, note, label, 1.0, ctl)
        c = 1200 * np.log2(x[0] / nominal)
        assert np.isfinite(c).all() and abs(c[0]) < 1e-5
        assert np.max(abs(c)) <= 35.001 and np.max(abs(x[5])) <= 35
        assert (np.std(c) > 12) == bool(label)
        assert x[6] == ctl[6]


def test_no_pitch_data_or_no_period_does_not_invent_motion():
    player = SimpleNamespace(row=0, motion={}, fine_pitch={})
    ctl = controls()
    assert pitch_contour(player, 69, 1, 1.0, ctl) is ctl
    g = SimpleNamespace(db=np.zeros(100), colour=np.zeros(100))
    sustain(g, np.zeros(100), 40, 250, 1)
    assert len(g.db) == 100
    sustain(g, np.sin(np.arange(100) * 2 * np.pi / 40), 40, 250, 1)
    assert len(g.db) == len(g.colour) == 450
    assert 0 < np.ptp(g.db) < 5.001 and np.allclose(g.db[100:140], g.db[140:180])


def test_calibration_requires_two_groups_and_falls_back(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from desktop import spectral_detail as detail

    path = tmp_path / "take.npz"
    np.savez(path, meta="[]", reference_hz=np.ones(2), reference_hop=0.004)

    class Probe:
        n_harm = 3

        def __call__(self, f, l):
            return None, torch.cat([torch.ones_like(f), 1 + l, 1 - l], dim=-1), None

    def check(values):
        data = [(300 + i * 20, np.array([1, 1 + d, 1 - d])) for i, d in enumerate(values)]
        monkeypatch.setattr(detail, "partials", lambda *a: data)
        return detail.calibrate(Probe(), None, 44100, path)

    assert check([0.46] * 3)["drive"] == 0.16
    assert check([0.46, 0.16] * 5)["drive"] == 0.16
    assert check([0.46] * 10)["drive"] == 0.46
