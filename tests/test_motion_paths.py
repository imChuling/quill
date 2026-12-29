"""Safety, uninterrupted time, causal re-selection and transfer to a new key."""

from types import SimpleNamespace as Obj
import numpy as np
import pytest
from desktop.held_actions import HeldActions, Query, Credit
from desktop.motion_paths import paths, unpack, Paths, recovery
from desktop.hybrid_capture import full_pitch, relative_pitch
from ui.bridge_session import clean_session


def data(f=5.3):
    t = np.arange(1000) / 250
    x = (19 + 5 * np.sin(2 * np.pi * t)) * np.sin(2 * np.pi * (f * t + 0.06 * t * t))
    return t, x, 10 * np.round(x / 10), -19 + 0.07 * x


@pytest.mark.parametrize("rate", [2.4, 4.8, 6.2, 7.1])
def test_pitch_invariant_runs_keep_level_and_rate(rate):
    t, x, y, z = data(rate)
    a = paths(x, y, z)
    b = paths(x + 100, y - 1100, z + 10)
    assert a and len(a) == len(b)
    assert np.allclose(a[0].cents, b[0].cents)
    assert a[0].db.any() and abs(a[0].rate - rate) < 0.5
    assert np.ptp(np.diff(a[0].half)) > 0
    assert not paths(x, y, np.zeros_like(z))[0].db.any()


def test_dropout_does_not_compact_or_stitch():
    t, x, y, z = data()
    x[350:530] = np.nan
    r = paths(x, y, z)
    assert len(r) == 2 and r[0].start + len(r[0].cents) < 350 and r[1].start > 530
    assert not paths(x, -y, z)
    for drift in (
        t * 50,
        200 * np.exp(-t / 0.1),
        np.floor(t * 4) * 100,
        np.zeros_like(t),
    ):
        assert not paths(drift, drift, z)


def test_capture_extends_clock_preserves_prefix():
    t = np.arange(44100 * 4) / 44100
    f = 440 * np.exp2((t > 1.72) * 22 * np.sin(2 * np.pi * 5.5 * t) / 1200)
    x = np.sin(2 * np.pi * np.cumsum(f) / 44100)
    row = dict(t_on=0.0, dur=3.86, midi=69.0)
    old = relative_pitch(x, 44100, row)
    raw = full_pitch(x, 44100, [row, dict(row, dur=0.14)])
    assert len(old) == 375 and np.array_equal(relative_pitch(x, 44100, row), old)
    y = unpack(raw["motion67"], raw["motion67_offsets"], 2)
    assert len(y[0]) == 965 and not np.isfinite(y[1]).any()
    r = paths(y[0], 1200 * np.log2(f[::176][:965] / 440), np.zeros(965))
    assert r and r[0].start > 1.5 * 250 and len(r[0].cents) > 380
    assert not unpack(y[0], np.array([0, 999, 965]), 2)


def test_compatible_session():
    assert clean_session({"motion_paths": True})["motion_paths"]
    assert "motion_paths" not in clean_session({"motion_paths": 1})


def test_exposure_delay_and_different_key():
    t, x, y, z = data()
    ref = Obj(
        hz=440 * np.exp2(y / 1200),
        pitch_hop=0.004,
        levels=z,
        level_start=0,
        level_hop=0.004,
    )
    m = dict(note_idx=0, t_on=0, dur=3.9, level_db=-19)
    h = HeldActions.__new__(HeldActions)
    h.rows = np.array([0])
    h.cues = np.zeros((1, 3))
    h.lengths = np.array([3.9])
    p = Obj(
        held_actions=h,
        bank=Obj(reference=ref, meta=[m]),
        fine_pitch={},
        long_pitch={0: x},
        action_credit=Credit(1, 0.5, 4, 0, 0, -1),
    )
    model = Paths(p)

    def play(k, debt):
        q = Query(0, 0, 0, 0.42, debt, 0, -1)
        g = Obj(
            boundary=Obj(goal=np.full(1000, -19.0)),
            held_trace={},
            previous=-1,
            decision=Obj(slide=None),
        )
        f0 = 440 * 2 ** ((k - 69) / 12)
        orig = np.full(1000, f0)
        hz = model.apply(q, p, g, (orig, None, 250), k, 1, 1)[0]
        assert np.all(orig == f0) and np.isfinite(hz).all()
        assert hz[0] == hz[-1] == f0 and abs(g.action_drive).max() <= 1
        return 1200 * np.log2(hz / f0), g.path_report["spans"][0][0]

    a, fast = play(62, 0)
    b, _ = play(70, 0)
    assert np.allclose(a, b) and 10 < abs(a).max() <= 43.1
    assert play(62, -1)[1] > fast + 0.3
    assert p.action_credit.settle(0.12) == -1
    assert recovery(ref, m, m) is not None
