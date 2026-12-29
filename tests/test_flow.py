from types import SimpleNamespace as S

import numpy as np
import pytest

from desktop.flow import Flow, observe, FPS


def sample(level=lambda t: -6 * np.exp(-(((t - 0.94) / 0.27) ** 2)), gap=False, gain=-17):
    t = np.arange(0, 3, 0.005)
    hz = np.full_like(t, 440.0)
    if gap:
        hz[(t > 1) & (t < 1.11)] = 0
    ref = S(levels=gain + level(t), level_hop=0.005, level_start=0.0, hz=hz, pitch_hop=0.005)
    return observe(ref, 5, dict(t_on=0.0, midi=69), 2.6)


def test_signed_support_and_gain():
    a = sample()
    b = sample(gain=-36)
    assert a.row == 5
    assert a.drive[: int(FPS)].min() < -0.78 and a.drive[int(FPS) :].max() > 0.78
    assert np.max(abs(np.diff(a.drive))) < 0.06
    np.testing.assert_allclose(a.db, b.db, atol=1e-8)
    assert abs(a.db[-1]) < 0.1 and a.drive[-1] == 0


@pytest.mark.parametrize(
    "shape",
    [
        lambda t: 0 * t,
        lambda t: 5 * np.cos(2 * np.pi * 3.8 * t),
        lambda t: -19 * ((t > 0.7) & (t < 0.99)),
        lambda t: 4 * np.sin(2 * np.pi * 6 * t),
        lambda t: t * np.nan,
    ],
)
def test_ambiguous(shape):
    assert sample(shape) is None


def test_unvoiced():
    assert sample(gap=True) is None


def gesture(n=1600, kind="sustain"):
    return S(boundary=S(goal=np.zeros(n)), local_kind=kind, force_curve=np.zeros(n))


def test_key_prefix_ablation_and_tail():
    f = Flow((sample(),), np.zeros(1))
    a, b, c = gesture(), gesture(530), gesture()
    f.apply(a, 2, 90, 1, True)
    f.apply(b, 2, 90, 1, True)
    f.apply(c, 2, 90, 1, False)
    assert a.flow["row"] == 5
    np.testing.assert_allclose(a.force_curve[:530], b.force_curve)
    np.testing.assert_allclose(a.boundary.goal[:530], b.boundary.goal)
    np.testing.assert_allclose(a.boundary.goal, c.boundary.goal)
    assert not c.force_curve.any()
    assert np.max(abs(np.diff(a.boundary.goal))) < 0.11
    assert np.ptp(a.boundary.goal[int(3 * FPS) :]) == 0
    assert np.ptp(a.force_curve[int(3 * FPS) :]) == 0
    assert 0.15 < a.force_curve.max() <= 0.38
    assert -0.38 <= a.force_curve.min() < -0.15
    assert not a.boundary.goal[:32].any()


@pytest.mark.parametrize("kind,strength", [("sustain", 0), ("impact", 1), ("pulsed", 1)])
def test_legacy_dry_and_impact(kind, strength):
    g = gesture(kind=kind)
    Flow((sample(),), np.zeros(1)).apply(g, 1, 110, strength, True)
    assert not hasattr(g, "flow")
    assert not g.boundary.goal.any() and not g.force_curve.any()
