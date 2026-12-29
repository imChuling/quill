"""Label-free controls and compatibility checks for the optional 0.87 path."""

from types import SimpleNamespace as N
import numpy as np
import pytest
from desktop.evidence87 import Evidence, measured, boundary
from desktop.crossings87 import crossings, corroborate
from desktop.decision82 import features


def sample(ornament=False):
    sr = 32000
    t = np.arange(sr * 2) / sr - 1
    u = np.clip(0.5 + t / 0.15, 0, 1)
    if ornament:
        u = (t > -0.055) * 0.5 + (t > 0.055) * 0.5
    hz = 330 * 2 ** (3 * u / 12)
    audio = np.sin(np.cumsum(hz * 2 * np.pi / sr))
    return crossings(audio, sr, [{}, {"t_on": 1.0}], hz[::160], 0.005)


def test_real_pitch_and_plateau():
    z = sample()
    assert z.shape == (2, 101) and np.isnan(z[0]).all()
    assert 0.066 <= corroborate(z[1]) <= 0.13
    assert corroborate(sample(True)[1]) == 0
    assert corroborate(z[0]) is None


def test_join_is_independent_of_pitch_slide():
    t = np.arange(400) * 0.005
    r = N(
        level_start=0,
        level_hop=0.005,
        pitch_hop=0.005,
        levels=np.full(400, -18.0),
        hz=330 * 2 ** (0.25 * (t >= 1.0)),
    )
    assert boundary(r, 1.0, 3, 0.48, 0.7, 1).glide is None
    r.hz = 330 * 2 ** (0.25 * np.clip((t - 0.89) / 0.22, 0, 1))
    assert boundary(r, 1.0, 3, 0.48, 0.7, 1).glide is not None
    r.levels[197:204] = -50
    assert boundary(r, 1.0, 3, 0.48, 0.7, 1) is False
    assert boundary(r, 1.0, 3, 0.08, 0.7, 1) is None


@pytest.mark.parametrize("rate", [3.7, 5.7, 7.2])
def test_period(rate):
    t = np.arange(540) / 250
    chain = measured(2, 34 * np.sin(t * 2 * np.pi * rate) + 4 * t)
    assert len(chain) >= 5
    assert abs(250 / np.mean([len(c.values) for c in chain]) - rate) < 0.15
    assert all(29 < c.depth < 38 and max(abs(c.values)) <= 48.01 for c in chain)


def take(reverse):
    # Same number of positives and negatives with swapped music contexts.
    t = np.arange(280) / 250
    rows = [
        N(row=k, x=features(2 if k < 5 else -2, 0.4, 2), duration=1.0, edge=False)
        for k in range(10)
    ]
    raw = {
        k: np.sin(2 * np.pi * 6 * t) * 20 if (k < 5) != reverse else 0 * t
        for k in range(10)
    }
    return Evidence(
        N(
            profile83=N(joins={}, waves={}, breaks={}),
            decision82=N(items=rows),
            bank=N(reference=None),
            long_pitch=raw,
        )
    )


def test_context_not_frequency():
    d = dict(joined=False, step=2, elapsed=0.4, past=2)
    a, b = take(False), take(True)
    assert len(a.chains) == len(b.chains) == 5
    assert a.hold(a.weights(d)) and not b.hold(b.weights(d))
    assert not a.transition(d, a.weights(d))
    assert a.plan(N(decision82=d, held_restrike=True), None, None, None, "on") == (
        None,
        None,
        None,
    )
    d["step"] = -2
    assert b.hold(b.weights(d)) and not a.hold(a.weights(d))


def test_empty():
    for x in ([], np.zeros(500), np.full(300, np.nan)):
        assert not measured(0, x)
    assert crossings(np.zeros(0), 32000, [], [], 0.005).shape == (0, 101)
