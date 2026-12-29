from types import SimpleNamespace as S
from dataclasses import replace
import numpy as np
import pytest
from desktop import gesture_shape as g
from desktop.technique_policy import Decision


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize(
    "kind,t,v",
    [
        ("direct", [-0.01, 0.01], [1, 0]),
        ("glide", [-0.04, 0.15], [1, 0]),
        ("ornament", [-0.02, 0.01, 0.09, 0.12], [1, 0.4, 0.4, 0]),
    ],
)
def test_shape(sign, kind, t, v):
    cents = sign * 500 * np.interp(g.TIME, t, v)
    shape = g.classify(cents, sign * 500)
    assert shape.kind == kind
    y = shape.curve(g.GRID)
    assert y[0] == 1 and y[-1] == 0 and np.all(np.diff(y) <= 1e-10)
    if kind == "ornament":
        assert abs(shape.middle - 0.4) < 0.02 and 0.07 < shape.wait < 0.1


def test_refusal():
    for bad in (
        np.zeros_like(g.TIME),
        np.full_like(g.TIME, np.nan),
        np.ones(2),
        np.full_like(g.TIME, 400),
    ):
        assert g.classify(bad, 400) is None
    assert g.held(S()) is None
    assert g.Gates.fit(S(bank=S())) is None


def test_gate():
    rows = tuple(range(5))
    x = np.array([[4, 0]] * 3 + [[-4, 0]] * 2)
    ys = np.eye(3)[[2, 2, 2, 0, 0]]
    shape = g.Path("ornament", 0.14, 0.5, 0.08, 0.03)
    model = g.Gates(rows, x, ys, ys.mean(0), dict.fromkeys(rows, shape))
    p = S(last_on=0, last_off=None, vocabulary=S(slides=rows))
    d = Decision((), None, None, 5, 0, 0, 2, 0, False)
    assert model.choose(p, d, 60, 56, 0.42) == d
    assert model.choose(p, d, -1, 64, 0.42) == d
    assert model.choose(p, d, 60, 64, 0.10) == d
    p.last_off = 0.33
    assert model.choose(p, d, 60, 64, 0.42) == d
    p.last_off = None
    out = model.choose(p, d, 60, 64, 0.42)
    assert out.join == 5 and out.slide is not None
    assert model.choose(p, replace(d, slide=0), 60, 62, 0.42).slide is None
    a = S(previous=60, linked={"test": 1}, tech_slide=True)

    def make(n):
        ctl = (np.full(n, 440.0), np.ones(n), 250)
        assert g.finish(p, a, ctl, 64, out, 0) is ctl
        y = g.finish(p, a, ctl, 64, out, 1)
        assert y[1] is ctl[1] and not hasattr(a, "tech_slide") and a.linked["test"] == 1
        assert y[0][15] == pytest.approx(440 * 2 ** (-7 / 12))
        assert np.all(y[0][50:] == 440.0)
        return y[0]

    np.testing.assert_array_equal(make(80), make(300)[:80])


def test_periodic():
    t = g.GRID
    zero = t * 0
    profile = (np.array([8, 11, 17]), 5)
    x = 20 * np.sin(2 * np.pi * 6 * t)
    y, scale = g.calibrate(x, zero, 1, t, profile)
    assert np.all((scale >= 0.52) & (scale <= 1.16)) and scale[0] < scale[-1]
    assert np.all(y * x >= 0)
    assert g.calibrate(zero, zero, 1, t, profile)[1] is None
    assert np.max(abs(g.motion_scale(x + 90 * t + 20) - g.motion_scale(x))) < 1e-8
    bank = S(
        meta=[dict(t_on=i * 1.4, dur=1.28, midi=69) for i in range(3)],
        reference=S(hz=440 * np.exp2(np.tile(np.r_[x, np.zeros(50)], 3) / 1200), pitch_hop=0.004),
    )
    assert g.held(bank)[1] == 3
    bank.meta.pop()
    assert g.held(bank) is None
