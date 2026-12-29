import numpy as np
import pytest
from types import SimpleNamespace as NS
from desktop.technique_policy import Conditional, Policy, cue
from ui.bridge_session import clean_session


def samples():
    x = np.array([cue(i, 0.42) for i in [-5, 5] * 14])
    y = np.column_stack([np.tile([1, 0], 14)] * 3)
    return x, y, np.ones(len(x))


def test_equal_counts_learn_opposite_placement():
    x, y, d = samples()
    a, b = Conditional(x, y, d), Conditional(x, 1 - y, d)
    np.testing.assert_allclose(a.rate, b.rate)
    assert np.all(a.predict(cue(-5, 0.42))[0] > 0.68)
    assert np.all(b.predict(cue(-5, 0.42))[0] < 0.32)
    assert np.all(b.predict(cue(5, 0.42))[0] > 0.68)


def test_probability_support():
    x, y, d = samples()
    m = Conditional(x, y, d * 0.19)
    assert m.predict(x[0])[0][0] == 0
    assert np.allclose(m.rate, [0, 0.5, 0.5])
    assert np.allclose(Conditional(x, y * 0, d).predict(x[0])[0], 0)


def policy():
    x, y, d = samples()
    rows = np.arange(len(x))
    ids = rows[::2]
    t = NS(
        waves={i: NS(cycle=np.array([-14.0, 14.0])) for i in ids},
        slides={i: NS(duration=0.15) for i in ids},
        joins={i: (3, 0.02) for i in ids},
    )
    return Policy(x, y, d, rows, t)


def test_keyboard_constraints_and_strength():
    m = policy()
    q = cue(-5, 0.42)
    r = m.decide(q, True, -5, 0.42, None)
    assert r.slide is not None and r.wave is not None and r.join is not None
    assert r.dip == pytest.approx(3.0)
    assert r.travel == pytest.approx(0.15)
    assert 0 < r.delay < 0.32
    assert m.decide(q, True, -5, 0.42, 0.0).wave is None
    assert m.decide(q, False, -5, 0.42, None).slide is None
    assert m.decide(q, False, -5, 0.42, None).join is None
    assert m.decide(q, True, -5, 0.09, None).slide is None
    assert m.decide(q, True, -12, 0.42, None).slide is None
    manual = m.decide(cue(5, 0.42), True, 5, 0.42, 0.95)
    assert manual.wave is not None and manual.depth > r.depth and manual.delay == 0
    assert m.decide(q, True, -5, 0.42, 0.3) == r


def test_interpret_is_optional():
    assert (
        clean_session(dict(technique_mode="interpret"))["technique_mode"] == "interpret"
    )
    assert "technique_mode" not in clean_session({})
