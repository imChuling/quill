from types import SimpleNamespace as S

import numpy as np

from desktop.context_action import Context, Example, apply, cue, observations


def take(which="up", offset=0, gain=0):
    keys = np.tile([65, 67, 69, 66, 64, 64, 66, 68, 66, 65, 64, 67, 65], 6)
    direction = np.sign(np.diff(keys, prepend=keys[0]))
    effect = dict(
        up=direction, down=-direction, turn=-direction * np.roll(direction, 1), flat=direction * 0
    )[which]
    levels = np.repeat(-22.0 + 3.0 * effect + gain, 50)
    return S(
        meta=[dict(t_on=i * 0.25, midi=int(k + offset), dur=0.245) for i, k in enumerate(keys)],
        reference=S(levels=levels, level_hop=0.005, level_start=0.0),
    )


def learn(*a, **kw):
    return Context.learn(observations(take(*a, **kw)))


def test_context_separates_direction_and_reversal():
    up, down, turn = map(learn, ["up", "down", "turn"])
    for step in [-2, 2]:
        assert step * up.predict(step, 0.25, None)[0] > 2
        assert step * down.predict(step, 0.25, None)[0] < -2
        assert (
            turn.predict(step, 0.25, (-step, 0.25))[0]
            > turn.predict(step, 0.25, (step, 0.25))[0] + 1.5
        )


def test_gain_register_and_uninformative_sources():
    a, b = learn(), learn(offset=9, gain=-8)
    np.testing.assert_allclose(a.weights, b.weights, atol=1e-9)
    assert learn("flat").predict(2, 0.23, None) is None
    assert Context.learn(observations(take())[:9]) is None
    assert observations(S()) == []
    s = take()
    s.reference.levels[6] = np.nan
    assert observations(s) == []
    assert a.predict(2, 1.0, None) is None
    assert a.predict(13, 0.23, None) is None


def test_register_alone_not_taught_as_context():
    rows = [
        Example(i, 60 + 2 * (i % 2), cue((-1) ** i, 0.22, None), np.full(6, (-1) ** i * 3.0))
        for i in range(56)
    ]
    assert Context.learn(rows).strength < 0.05


def simulate(keys):
    player = S(context_model=learn("turn"), key_history=None)
    trace = []
    for i, k in enumerate(keys):
        g = S(now=i * 0.25, boundary=S(goal=np.zeros(350)), local_kind="sustain")
        apply(player, g, k, 250, 1.0)
        trace.append(g.boundary.goal.copy())
        player.key_history = (None, k, g.now)
    return player, np.stack(trace)


def test_prefix_no_retrigger_and_bounded_changes():
    keys = [65, 67, 69, 66, 68, 70]
    p, a = simulate(keys)
    _, b = simulate([k + 7 for k in keys + [64, 67]])
    np.testing.assert_array_equal(a, b[: len(a)])
    assert np.abs(a).max() <= 3.8 and np.abs(a).max() > 0.4
    assert not a[:, :5].any() and not a[:, 67:].any()
    for kind, t in [("sustain", 4.0), ("impact", 1.5)]:
        g = S(now=t, boundary=S(goal=np.zeros(350)), local_kind=kind)
        apply(p, g, 65, 250, 1.0)
        assert p.context_history is None and not g.boundary.goal.any()


def test_abstains_on_deep_release_and_single_direction():
    a = learn()
    a.support[2] = 1
    assert a.predict(2, 0.23, None) is None
    g = S(now=0.25, boundary=S(goal=np.full(350, -38.0)), local_kind="pulsed")
    apply(S(context_model=a, key_history=(None, 69, 0)), g, 67, 250, 1.0)
    assert np.all(g.boundary.goal == -38.0)
