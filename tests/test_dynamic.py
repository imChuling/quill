"""Guardrails for optional desktop calibration and playback."""

from types import SimpleNamespace
from contextvars import ContextVar
import json
import pytest
import torch
import numpy as np
from desktop.dynamic import Dynamics, PARTS, sample, learn


def profile():
    beta = np.zeros((6, PARTS))
    beta[:, 0] = [1, 1, 2, 1, 1, 1]
    return dict(
        version=1, beta=beta.tolist(), damping=[[-2] * 8, [-0.1] * 8], support=[45, 72]
    )


def example(size=80):
    receiver = SimpleNamespace(state=ContextVar("note", default=None))
    effect = Dynamics(profile(), receiver, 0.2)
    f = torch.full((1, size, 1), 220.0)
    l = torch.full_like(f, 0.2)
    a = torch.full_like(f, 0.8)
    h = torch.ones((1, size, 60))
    h[:, :, 2] = 0
    h[:, :, 24:] = 0
    n = torch.ones((1, size, 65))
    return effect, (f, l), (a, h, n)


def test_private_hook_follows_context_and_preserves_harmonic_power():
    layer, args, dry = example()
    assert layer(None, args, dry) is dry
    layer.state.set((0, args[0]))
    a, h, n = layer(None, args, dry)
    assert torch.all(n <= dry[2]) and torch.all(n >= 0)
    assert not h[:, :, 2].any() and not h[:, :, 24:].any()
    rms = lambda val: val.norm(dim=-1, keepdim=True) / val.sum(-1, keepdim=True)
    torch.testing.assert_close(a * rms(h), dry[0] * rms(dry[1]))
    assert h[0, 0, 0] > h[0, -1, 0]


def test_velocity_and_donor_change_partial_shape_without_changing_pitch():
    layer, args, dry = example()
    f, l = args
    original = f.clone()
    layer.state.set((8, f))
    layer.actions = ContextVar("gesture", default=None)
    plan = torch.zeros(3, 72)
    plan[2] = 1.0

    def output(velocity):
        layer.actions.set((plan, 8, velocity))
        return layer(None, args, dry)[1]

    low, high = output(42), output(116)
    assert (low[:, 8:, 0] < high[:, 8:, 0]).all()
    torch.testing.assert_close(low[:, :8], high[:, :8])
    plan[0] = 0.35
    assert (output(42)[:, 8:, 0] > low[:, 8:, 0]).all()
    torch.testing.assert_close(f, original)


def test_attack_and_sustain_share_prefix():
    effect, args, dry = example()
    effect.state.set((4, args[0]))
    effect.actions = ContextVar("gesture", default=(torch.ones(3, 76) * 0.2, 4, 80))
    full = effect(None, args, dry)
    short = lambda rows: tuple(t[:, :40] for t in rows)
    effect.state.set((4, args[0][:, :40]))
    for x, y in zip(short(full), effect(None, short(args), short(dry))):
        torch.testing.assert_close(x, y)


@pytest.mark.parametrize(
    "key,value", [("beta", np.nan), ("beta", 10), ("damping", 1.0), ("damping", -7.0)]
)
def test_damaged_or_boosting_profile_rejected(key, value):
    info = profile()
    info[key][0][0] = value
    with pytest.raises(ValueError):
        Dynamics(info, SimpleNamespace(state=ContextVar("test", default=None)), 0.2)


def test_no_register_or_short_recording_retains_previous_response(tmp_path):
    assert learn(None, "", {}, None, None, None) is None
    style = tmp_path / "short.npz"
    np.savez(
        style,
        meta=json.dumps([]),
        reference_hz=[],
        reference_hop=0.01,
        reference_db=[],
        reference_level_hop=0.01,
        reference_level_start=0.0,
    )
    assert sample(np.zeros(2400), 44100, style, 0.16) is None
