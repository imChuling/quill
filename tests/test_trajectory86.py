"""Known trajectories and adversarial cases for the optional 0.86 layer."""

from types import SimpleNamespace as N
import numpy as np
import pytest
from desktop.trajectory86 import FPS, cycles, paths, Trajectory, connect, window


def example():
    t = np.arange(2 * FPS) / FPS
    return (20 + 4 * t) * np.sin(2 * np.pi * (5 * t + 0.37 * t * t)) + 3 * t


def test_chirp():
    chain = cycles(7, example())
    assert len(chain) >= 8
    assert 4.7 < FPS / len(chain[0].values) < 5.6
    assert 5.8 < FPS / len(chain[-1].values) < 6.7
    assert 17 < chain[0].depth < 22 and chain[-1].depth > 23
    a, b, n = paths({7: chain})[7]
    assert len(a) >= 6.4 * FPS and n == len(chain)
    assert np.array_equal(
        a[: sum(len(c.values) for c in chain)],
        np.concatenate([c.values for c in chain]),
    )
    for c in chain:
        assert abs(c.values.mean()) < 1e-7 and c.values[0] == 0
    assert abs(np.diff(a)).max() < 6
    assert set(b) <= set(b[:n])


@pytest.mark.parametrize(
    "x",
    [
        [],
        np.zeros(500),
        np.full(500, np.nan),
        np.arange(500.0),
        example()[:60],
        example() * 0.05,
    ],
)
def test_reject(x):
    assert not cycles(0, x)


def test_dropout():
    x = example()
    x[209:298] = np.nan
    c = cycles(5, x)
    assert c and (c[-1].start + len(c[-1].values) < 209 or c[0].start >= 298)


def bank(positive=2, duplicates=0):
    glide = N(duration=0.12, row=1, span=np.linspace(1, 0, 30), detail=np.zeros(30))
    edge = N(row=1, glide=glide, depth=3.0, rise=0.04, step=positive)
    obs = [
        N(edge=True, row=i + 1, x=[abs(k), np.sign(k), 0, 1])
        for i, k in enumerate([positive] + [2] * duplicates + [-positive] * 10)
    ]
    return Trajectory(
        N(
            profile83=N(waves=[1], slides={1: edge}, joins={1: edge}),
            long_pitch={1: example()},
            decision82=N(items=obs),
        )
    )


def event():
    return N(
        local_kind="sustain",
        previous=67,
        tech81={"join": [1, 3, 0.04]},
        profile83={},
        decision82=dict(joined=True, step=2, elapsed=0.42, past=2),
    )


def test_context():
    d = event().decision82
    assert bank().choose(d, None)
    assert not bank(-2).choose(d, 1)
    assert not bank(2, 3).choose(d, None) and bank(2, 3).choose(d, 1)
    assert not bank(2, 20).choose(d, 1)
    for changes in [dict(joined=False), dict(step=0), dict(step=7), dict(elapsed=1.99)]:
        assert not bank().choose({**d, **changes}, 1)


def test_continuity():
    plan = bank()
    p = N(last_on=2.0)
    g = event()
    g.tech_vibrato = [1]
    c = (np.full(int(FPS) * 7, 440.0), None, FPS, None, None, None)
    y = plan.apply(p, g, c, 69, 1)[0]
    assert set(g.trajectory86) == {"wave", "slide", "legato"}
    assert abs(1200 * np.log2(y[0] / 440) + 200) < 0.01
    assert (
        np.all(c[0] == 440)
        and y[-1] == 440
        and abs(y[int(FPS) : int(2 * FPS)] - 440).max() > 3
    )
    p.last_on += 0.42
    h = event()
    plan.apply(p, h, c, 69, 1)
    assert "slide" not in h.trajectory86
    h = event()
    h.profile83["break_row"] = 1
    assert plan.apply(p, h, c, 69, 1) is c and not h.trajectory86
    h.local_kind = "free"
    assert plan.apply(p, h, c, 69, 1) is c


def test_energy_guard():
    n = 44100
    assert window(n) is window(n)
    for a in [0.0, 0.1, 0.9]:
        y = np.full(n, 0.3)
        y[:3600] = a
        connect(y, n, [1, 2.0, 0.03, 1])
        assert np.all(y[4410:] == 0.3)
        assert y[0] == a
        if a == 0.1:
            assert a < y[900] < 0.14
        else:
            assert y[900] == a
