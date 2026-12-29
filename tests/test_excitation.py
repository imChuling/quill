"""Desktop-only gesture transfer invariants. No models or audio devices required."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from desktop.excitation import Excitation, curves, dynamics, FPS


def gesture():
    a = np.zeros((4, 48))
    a[1] = np.linspace(-1, 1, 48)
    a[2] = 0.4 * np.sin(np.linspace(0, 6, 48))
    a[3] = 0.2 * np.cos(np.linspace(0, 6, 48))
    return a


@pytest.mark.parametrize(
    "duration,amount", [(0.03, 1), (1, 0), (float("nan"), 1), (0.5, -1)]
)
def test_invalid_or_disabled(duration, amount):
    assert curves(gesture(), duration, amount, 140) is None


def test_only_relative_motion():
    a = gesture()
    b = a + np.array([620, 13, 5, -2])[:, None]
    b[0] = np.arange(48) * 20
    torch.testing.assert_close(curves(a, 0.5, 1, 125), curves(b, 0.5, 1, 125))
    b[2, 2] = np.inf
    assert curves(b, 0.5, 1, 125) is None


def render(fn, n=180, velocity=96, offset=8):
    amp = torch.ones(1, n, 1)
    h = torch.tensor([0.6, 0.3, 0.1, 0.0]).repeat(1, n, 1)
    noise = torch.ones(1, n, 17)
    plan = curves(gesture(), 0.52, 1, 200)
    with fn.key(plan, offset, velocity):
        x = fn(None, None, (amp, h, noise))
    assert fn(None, None, (amp, h, noise))[0] is amp
    return x


def test_level_support_and_prefix():
    fn = Excitation(4, 17)
    x, h, n = render(fn)
    raw = torch.tensor([0.6, 0.3, 0.1, 0.0])
    assert (h[:, :8] == raw).all() and (h[:, -10:] == raw).all()
    assert (h[:, :, 3] == 0).all()
    assert 0 < n.min() < 1 and n.max() == 1
    assert (n[:, :, 0] == 1).all()
    ratio = h[0, :, 2] / h[0, :, 0]
    assert ratio.max() > 0.2 and ratio.min() < 0.14
    level = x[:, :, 0] * h.norm(dim=-1) / h.sum(-1)
    torch.testing.assert_close(
        level, torch.full_like(level, float(raw.norm())), atol=1e-6, rtol=1e-6
    )


def test_velocity_and_causal_splice():
    fn = Excitation(4, 17)
    for a, b in zip(render(fn, 48), render(fn, 180)):
        torch.testing.assert_close(a, b[:, :48])
    soft = render(fn, velocity=44)[1]
    loud = render(fn, velocity=122)[1]
    assert (soft[:, 8:, 2] <= loud[:, 8:, 2]).all()


def test_overlapping_voices_and_error_reset():
    fn = Excitation(4, 17)
    with pytest.raises(RuntimeError):
        with fn.key(None, 0, 0):
            raise RuntimeError
    assert fn.state.get() is None
    levels = [42, 122, 106, 55]
    with ThreadPoolExecutor(2) as workers:
        results = list(workers.map(lambda v: render(fn, velocity=v)[1], levels))
    for v, h in zip(levels, results):
        torch.testing.assert_close(h, render(fn, velocity=v)[1])


def test_dynamics_preserves_entry_and_end():
    t = np.arange(180) / FPS
    r = SimpleNamespace(
        levels=-24 + 6 * np.sin(t * 22), level_start=0.0, level_hop=1 / FPS
    )
    bank = SimpleNamespace(meta=[dict(t_on=0.0, dur=0.45, level_db=-24)], reference=r)
    b = SimpleNamespace(goal=np.zeros(len(t)), strength=1.0, interval=0.36, joined=True)
    g = SimpleNamespace(player=SimpleNamespace(bank=bank, row=0), boundary=b)
    dynamics(g, FPS)
    assert not b.goal[t < 0.084].any() and not b.goal[t > 0.45].any()
    assert 0.2 < np.max(abs(b.goal)) <= 3.2
