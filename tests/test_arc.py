from types import SimpleNamespace as S
import numpy as np
from desktop.arc import Arc, MODE, advance
from desktop.transfer import Transfer, context


def make():
    keys = np.array([60, 62, 65, 67, 65, 63, 61, 59, 61, 63, 66, 65, 65, 67])
    xs = np.array([context(i, 0.44, None) for i in np.diff(keys)])
    rows = np.arange(1, len(keys))
    ys = np.diff(keys)[:, None] * [2.0, 0.1, 0.4, 55.0, 0.6, 1.0, 2.0]
    t = Transfer(rows, xs, ys, np.full(len(rows), 0.81))
    t.arc = Arc.fit(
        t, S(rows=np.arange(len(keys)), time=np.arange(len(keys)) * 0.44, pitch=keys)
    )
    return t


def play(t, keys, mode=MODE):
    p = S(last_on=None, last_off=None, last_pitch=None)
    out = []
    for i, key in enumerate(keys):
        j = t.choose(p, mode, key, 86, i * 0.44)
        out.append([j, t.arc.level, t.arc.change, *t.weights])
        p.last_pitch = key
        p.last_on = i * 0.44
        assert np.isclose(t.weights.sum(), 1) and np.min(t.weights) > 0
    return np.array(out)


def test_prefix_causality_and_transposition():
    t = make()
    keys = np.array([60, 62, 65, 69, 65, 62, 62, 61])
    y = play(t, keys)
    np.testing.assert_allclose(play(t, keys - 7), y)
    np.testing.assert_allclose(play(t, keys[:6]), y[:6])
    z = play(t, [67, 66, 64, *keys[3:]])
    assert np.linalg.norm(y[5, 3:] - z[5, 3:]) > 1e-5
    assert np.max(abs(y[:, 1])) > 0


def test_rest_and_mode_change_reset_pressure():
    t = make()
    a = play(t, [62, 63, 64, 67])
    p = S(last_on=1.32, last_pitch=67, last_off=1.57)
    assert t.choose(p, MODE, 73, 86, 3.1) == a[0, 0]
    assert t.arc.state is None and t.arc.carry == 0
    t.choose(p, "label_transfer", 61, 86, 1.75)
    t.choose(p, MODE, 66, 86, 2.2)
    assert t.arc.state is None and t.arc.carry == 0


def test_residual_bounds_and_silence():
    t = make()
    t.arc.carry, t.arc.level, t.arc.change = 2.1, -2.1, -0.85
    g = S(
        force_curve=np.linspace(-1.0, 1.0, 650),
        flow_weight=np.ones(650),
        boundary=S(goal=np.zeros(650)),
        linked=dict(end=1.0),
    )
    start = g.force_curve.copy()
    g.flow_weight[:25] = 0
    t.arc.apply(g)
    assert np.max(abs(g.force_curve)) <= 1.0
    assert np.max(abs(g.boundary.goal)) <= 1.8
    for region in (slice(None, 25), slice(320, None)):
        np.testing.assert_array_equal(start[region], g.force_curve[region])
        assert not g.boundary.goal[region].any()


def test_long_history_is_bounded_and_decays():
    state = None
    for _ in range(500):
        state, h = advance(state, 2, 0.06)
    assert np.max(abs(h)) <= 1
    for _ in range(30):
        state, h = advance(state, 0, 0.92)
    assert abs(h[0]) < 1e-4


def test_no_spurious_successor_across_holes():
    t = make()
    t.rows = np.array([i * 2 for i in t.rows])
    a = Arc.fit(
        t, S(rows=np.arange(30), pitch=np.arange(30), time=np.arange(30) * 0.46)
    )
    assert (a.previous == -1).all()
    w = a.predict(t, t.x[0], a.history[0], 86, np.ones(7))
    np.testing.assert_array_equal(w, a.predict(t, t.x[0], a.history[0], 86))
