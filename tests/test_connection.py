"""Connection articulation: dip depth measurement and the rendered notch."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.connection import boundary_dips  # noqa: E402
from neural.perform import FPS, apply_connection, control_from_behavior  # noqa: E402

SR = 16000


def _two_notes(dip_db, note_s=0.5, notch_s=0.04):
    """Two equally loud sine notes with a gain notch of known depth at the note change."""
    n = int(note_s * SR)
    t = np.arange(2 * n) / SR
    y = np.where(t < note_s, np.sin(2 * np.pi * 440 * t), np.sin(2 * np.pi * 494 * t))
    w = int(notch_s * SR)
    g = np.zeros(2 * n)
    g[n - w : n + w] = -dip_db * 0.5 * (1 + np.cos(np.pi * np.arange(-w, w) / w))
    return y * 10 ** (g / 20), [(0.0, note_s), (note_s, 2 * note_s)]


@pytest.mark.parametrize("dip_db", [0.0, 6.0, 12.0, 24.0])
def test_boundary_dip_recovers_known_depth(dip_db):
    y, spans = _two_notes(dip_db)
    got = boundary_dips(y, SR, spans)[0]
    # The 20 ms level window smooths a narrow notch: allow up to 25% too shallow, never too deep
    assert dip_db * 0.75 - 0.5 <= got <= dip_db + 0.5


def test_boundary_dip_scale_invariant():
    y, spans = _two_notes(12.0)
    assert boundary_dips(y, SR, spans)[0] == pytest.approx(boundary_dips(0.01 * y, SR, spans)[0], abs=0.05)


def test_apply_connection_sets_depth_at_boundary_only():
    loud = np.full(300, 0.4)
    out = apply_connection(loud, [100, 200], [1.5, np.nan])
    assert out[100] == pytest.approx(0.4 - 1.5)
    assert np.array_equal(out[:90], loud[:90]) and np.array_equal(out[108:], loud[108:])  # second boundary is NaN: unchanged
    assert np.array_equal(loud, np.full(300, 0.4))  # input not modified


def test_connection_needs_grid_lock_and_changes_only_loudness():
    class Stub:
        use_art = False

        def predict(self, feat, **kw):
            return np.zeros((4, 48), np.float32)

    score = [{"midi": 60 + 2 * i, "dur": 0.4, "art": 0} for i in range(4)]
    with pytest.raises(ValueError):
        control_from_behavior(score, Stub(), pitch_glide=False, envelope="sustain", connection=[1, 1, 1])
    f0a, la = control_from_behavior(score, Stub(), pitch_glide=False, envelope="sustain", grid_lock=True)
    f0b, lb = control_from_behavior(
        score, Stub(), pitch_glide=False, envelope="sustain", grid_lock=True, connection=[0.0, 3.0, np.nan]
    )
    assert np.array_equal(f0a.numpy(), f0b.numpy())
    la, lb = la.numpy()[0, :, 0], lb.numpy()[0, :, 0]
    b = (np.arange(1, 4) * 0.4 * FPS).astype(int)
    assert lb[b[1]] < lb[b[0]] - 2.0  # the depth-3 boundary is clearly lower than the depth-0 boundary
    assert np.array_equal(la[b[2] - 20 :], lb[b[2] - 20 :])  # NaN boundary keeps the rule-based dip
