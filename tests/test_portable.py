import json
from types import SimpleNamespace

import numpy as np
import pytest

from desktop.behavior_model import context
from desktop.portable import (
    BoundaryPlan,
    Transfer,
    design,
    features,
    plan,
    read_prior,
    shared,
)
from ui.bridge_session import clean_session


def data():
    x = np.stack([features(context(i, 0.3, 0)) for i in [-3, 3] * 14])
    depth = np.tile([3.0, 21.0], 14)
    return x, depth


def test_counterfactual_placement_with_identical_histograms():
    x, d = data()
    a, b = (Transfer.estimate(x, y) for y in (d, d[::-1]))
    np.testing.assert_array_equal(a.baseline, b.baseline)
    left, right = a.forecast(x[:2])
    assert right[0] > left[0] + 0.5 and right[1] > left[1] + 10.0
    np.testing.assert_allclose(b.forecast(x[:2]), [right, left])
    # A shared direction cannot spuriously absorb the two recording offsets.
    np.testing.assert_allclose(shared([(x, d), (x, d[::-1] + 2.0)]), 0, atol=1e-10)


def test_independent_of_performed_gap_and_future_context():
    c = np.stack(
        [context(i, t, 0) for i, t in [(2, 0.25), (-5, 0.3), (0, 0.18), (4, 0.7)]]
    )
    before = np.array([-1, 0, 1, 2])
    x = design(c, before)
    c[:, 4] = np.arange(4)
    np.testing.assert_array_equal(x, design(c, before))
    c[-1] = context(-8, 1.2, 0.1)
    np.testing.assert_array_equal(x[:-1], design(c, before)[:-1])


def test_unusable_data_and_private_prior(tmp_path):
    x, d = data()
    assert Transfer.estimate(x[:5], d[:5]) is None
    d[0] = np.nan
    assert Transfer.estimate(x, d) is None
    f = tmp_path / "prior"
    assert read_prior(f) is None
    for s in ["{", "null", '{"schema":"boundary64-1","weights":[[2,1]]}', "1" * 9000]:
        f.write_text(s)
        assert read_prior(f) is None
    w = np.zeros((13, 2))
    f.write_text(json.dumps(dict(schema="boundary64-1", weights=w.tolist())))
    np.testing.assert_array_equal(read_prior(f), w)


def test_transposition_resets_and_bypass():
    def play(base, env="sustain", age=0.3, strength=1):
        p = SimpleNamespace(
            portable=Transfer.estimate(*data()),
            envelope=env,
            last_pitch=base,
            last_on=0.0,
        )
        return plan(p, base + 3, base, age, strength)

    assert play(47) == play(79)
    assert play(60, age=3) is None and play(60, age=0.01) is None
    assert play(60, env="pluck") is None and play(60, strength=0) is None


@pytest.mark.parametrize("sr", [16000, 44100, 48000])
def test_bounded_trim_and_silence(sr):
    n = round(sr * 0.16)
    a = BoundaryPlan(0.9, 22.0, 1.0)
    y = np.full(n, 0.12)
    g = a.realize(y, sr, 0.018)
    assert -9 <= g < -2 and min(y) > 0
    assert y[0] == 0.12 and (y[round(sr * 0.11) :] == 0.12).all()
    z = np.zeros(n)
    assert a.realize(z, sr, 0.018) == 0 and not z.any()
    z[:] = 0.88
    z[: round(0.05 * sr)] = 0.04
    assert BoundaryPlan(0.1, 1.0, 1.0).realize(z, sr, 0.018) == 0
    assert a.realize(z[:20], sr, 0.018) == 0


def test_strict_session_flag():
    for opt in [False, True]:
        assert clean_session({"portable_behavior": opt})["portable_behavior"] is opt
    for data in [{}, {"portable_behavior": 1}, {"portable_behavior": "true"}]:
        assert "portable_behavior" not in clean_session(data)


def test_restrike_has_continuous_attenuation_without_boost():
    gains = []
    for depth in (1.0, 14.0, 24.0):
        part = np.full(8000, 0.15)
        part[:1500] = 0.06
        y = part.copy()
        g = BoundaryPlan(0.8, depth, 1.0).realize(y, 44100, 0.02, restrike=True)
        assert (abs(y) <= abs(part)).all()
        np.testing.assert_array_equal(y[5500:], part[5500:])
        gains.append(g)
    assert -15 < gains[2] < gains[1] < gains[0] == 0.0
