"""Pitch response must stay local to the personal, guarded DDSP voice."""

from contextvars import ContextVar
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from desktop.register import LIMIT, Register, estimate, learn


def measurements():
    f = np.array([80.0, 90.0, 100.0, 110.0, 120.0, 130.0])
    h = np.ones((len(f), LIMIT)) * 0.02
    h[:, 0] = np.linspace(0.2, 1, len(f))
    h[:, 1] = np.linspace(1, 0.2, len(f))
    ok = np.ones_like(h)
    ok[:, -3:] = 0
    return f, h * ok, ok


def test_no_invented_register():
    f, h, m = measurements()
    assert learn((f[:4], h[:4], m[:4])) is None
    assert learn((np.full_like(f, 100.0), h, m)) is None


def test_equivalent_takes():
    f, h, m = measurements()
    a = learn((f, h, m))
    b = learn((f[::-1], h[::-1] * 0.087, m[::-1]))
    assert a == b
    shape, trust = estimate(f, h, m)
    assert not trust[:, -3:].any()
    assert trust[-1, 0] < trust[30, 0] * 0.01
    assert np.isfinite(shape).all()


def test_uses_played_register_not_floor_and_keeps_noise():
    state = ContextVar("key", default=None)
    hook = Register(learn(measurements()), SimpleNamespace(state=state))
    f = torch.tensor([80.0, 130.0])[:, None, None].expand(2, 60, 1)
    a = torch.ones_like(f)
    h = torch.ones((2, 60, 48))
    h[..., 2] = 0
    n = torch.rand((2, 60, 12))
    dry = a, h, n
    args = (torch.full_like(f, 196.0),)
    assert hook(None, args, dry) is dry
    state.set((0, f))
    amp, q, noise = hook(None, args, dry)
    assert noise is n and (q[..., 2] == 0).all()
    assert q[0, -1, 0] < q[1, -1, 0]
    assert abs(q[0, 0, 0] - q[0, 0, 1]) < abs(q[0, -1, 0] - q[0, -1, 1])
    torch.testing.assert_close(h[..., LIMIT:], q[..., LIMIT:])
    rms = lambda x: x.norm(dim=-1, keepdim=True) / x.sum(-1, keepdim=True)
    torch.testing.assert_close(amp * rms(q), a * rms(h))
    # A short live buffer and its later sustain decode agree in the common prefix.
    state.set((0, f[:, :19]))
    result = hook(None, args, tuple(x[:, :19] for x in dry))
    for short, full in zip(result, (amp, q, n)):
        torch.testing.assert_close(short, full[:, :19])


@pytest.mark.parametrize(
    "key,value", [("level", -1), ("trust", 101), ("level", float("nan"))]
)
def test_bad_profile(key, value):
    profile = learn(measurements())
    profile[key][5][0] = value
    with pytest.raises(ValueError):
        Register(profile, None)
