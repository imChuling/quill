"""Properties of the two independent 0.92 extensions."""

from types import SimpleNamespace

import numpy as np
import torch

from desktop.grain92 import Grain, effort, fit, residual, split_balance, texture
from desktop.motion89 import AGES, Plan


def learn(silent=False):
    t = np.arange(0, 1.2, 0.008)
    x = np.column_stack([np.sin(t * 22), np.cos(t * 30)])
    a = np.zeros((len(t), 8))
    if not silent:
        a[:, 2] = np.sin(t * 81)
        a[:, 3] = -a[:, 2]
    rows = [residual(t, k, x, a, np.ones_like(a), np.full(8, -18.0)) for k in range(66, 71)]
    return fit(rows)


def test_motion_stable_across_passes_and_keys():
    g = Grain(learn())

    def render(n, key=69, cents=0, strike=False):
        r = SimpleNamespace(joint=True, impact=strike)
        g.bind(r, key, 90)
        gain = torch.zeros((1, n, 12))
        texture(r, gain, torch.full((1, n, 1), float(cents)), 250)
        return gain[0].numpy()

    x = render(950)
    np.testing.assert_allclose(x[:215], render(215), atol=1e-6)
    assert not x[:40].any() and not x[:, 8:].any()
    assert x[:, 2].std() > 0.1 and abs(x).max() <= 3.11
    np.testing.assert_allclose(x[:, 2], -x[:, 3], atol=1e-5)
    assert not render(210, 37).any()
    assert not render(210, cents=90).any()
    assert not render(210, strike=True).any()


def test_uncertain_receivers():
    assert fit([]) is None
    assert not Grain(learn(True)).table[:, 1:].any()
    for meta in (None, {}, {"version": 1, "table": [[np.nan]]}, {"version": 2, "balance": 0}):
        assert Grain(meta).table is Grain(meta).balance is None
    t = np.arange(0.0, 1.0, 0.02)
    assert residual(t, 66, None, None, np.ones((len(t), 8)), None) is None


def test_glass_mode_order():
    sr = 8000
    t = np.arange(sr * 4) / sr
    a = np.sin(2 * np.pi * 397 * t)
    b = np.sin(2 * np.pi * 403 * t)
    pair = dict(hz=400, gap=6)
    assert split_balance(a + 0.6 * b, sr, pair)["balance"] < -0.18
    assert split_balance(b + 0.6 * a, sr, pair)["balance"] > 0.18
    assert split_balance(a, sr, pair) is None


def test_pitchless_action_works_from_level_alone():
    sr = 16000
    t = np.arange(sr * 2) / sr
    base = np.sin(2 * np.pi * 400 * t)

    def run(target):
        x = base.copy()
        effort(x, sr, Plan(3, False, target, 0.7, None), None, False)
        return x

    assert np.allclose(run(None), base)
    swell = np.clip(AGES - 0.20, 0, 0.7) * 6
    up, down = run(swell), run(-swell)
    assert np.std(up[sr : sr + 2000]) > 1.4 * np.std(down[sr : sr + 2000])
    assert np.allclose(up[-100:], base[-100:])
    assert np.allclose(up[: sr // 20], down[: sr // 20], atol=1e-5)
