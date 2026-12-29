from types import SimpleNamespace as NS
import numpy as np
import pytest
from desktop.factor import attribution, reliability, measure, apply, Factor, OUT


def test_interpretation():
    rows = {i: (-4, 0.45, 62 + i * 2, 0.065) for i in range(6)}
    values = attribution(rows)
    assert min(v[1] for v in values.values()) > 0.7
    assert max(v[1] for v in attribution({i: (-4, 0.45, 62, 0.065) for i in rows}).values()) < 0.7
    assert (
        max(v[1] for v in attribution({i: (-4, 0.3, 62 + 2 * i, 0.13) for i in rows}).values())
        < 0.7
    )
    assert attribution({}) == {}
    assert values == attribution({i: (s, t, m + 12, h) for i, (s, t, m, h) in rows.items()})
    np.testing.assert_allclose(np.array(list(values.values())).sum(1), 1)


def test_contour_is_relative():
    ref = NS(levels=np.full(200, -25.0), level_start=0.0, level_hop=0.005)
    ref.levels[80:85] -= 11.0
    a = measure(ref, 0.4)
    ref.levels += 6.0
    np.testing.assert_allclose(a, measure(ref, 0.4))
    assert measure(ref, 0.0) is None and measure(None, 0.4) is None
    ref.levels[80] = np.nan
    assert measure(ref, 0.4) is None


def test_reliable_when_context_predicts():
    x = np.zeros((30, 4))
    x[:, 0] = np.tile([-4.0, 4.0], 15)
    use = np.ones(len(x))
    assert reliability(x, use, x[:, 0:1]) > 0.7
    assert not reliability(x, use, np.ones((30, 1)))
    assert not reliability(x, use * 0, x[:, 0:1])


@pytest.mark.parametrize(
    "manual,strength,scoop", [(True, 1, None), (False, 0, None), (False, 1, 12), (False, 1, None)]
)
def test_handoff(manual, strength, scoop):
    v = np.r_[8.0, np.full(len(OUT), -14.0)]
    p = NS(
        factor=Factor(None, {3: (0.6, 0.3, 0.1)}, np.ones(9), None, v, 0.0),
        factor_weights=np.ones(9),
    )
    g = NS(
        boundary=NS(goal=np.zeros(300)),
        previous=65,
        linked=dict(source_row=3, withheld="score-risk"),
    )
    c = (np.full(300, 440.0), np.ones(300), 250)
    d = NS(manual=manual, scoop=scoop, slide=None)
    out = apply(p, g, c, 69, d, strength)
    assert np.all(c[0] == 440.0)
    assert out[1] is c[1] and np.all(out[0][46:] == 440.0)
    if manual or strength == 0 or scoop:
        assert out is c and not g.boundary.goal.any()
    else:
        assert -4.4 < g.boundary.goal.min() < -1 and np.all(g.boundary.goal[46:] == 0.0)
        assert -11 < (1200 * np.log2(out[0] / 440)).min() < -2
