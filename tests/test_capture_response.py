from types import SimpleNamespace as NS
from contextvars import ContextVar
import numpy as np
import pytest
import torch
from desktop.capture_response import ACTIVE, Phrasing, Spectrum, fit, KEYS
from ui.bridge_session import clean_session


def example(shift=0):
    pitch = np.repeat([60, 65, 70, 60, 65, 70], 3)
    x = np.full((len(pitch), 18), -48.0)
    x[:, 0] = -3
    x[:, 1] = np.where(pitch == 65, 0.0, -20.0)
    return (
        np.arange(len(pitch)) // 3,
        pitch,
        np.tile([0.09, 0.15, 0.2], 6),
        np.zeros(len(pitch)),
        np.ones_like(x),
        x + shift,
    )


def test_no_pitch_history_and_scale_invariant():
    profile = fit(example())
    assert profile["pitches"] == 3
    assert np.allclose(profile["shape"], fit(example(-6))["shape"])
    assert profile["shape"][65 - KEYS[0]][1] > profile["shape"][60 - KEYS[0]][1]
    assert fit(None) is None
    assert fit(tuple(v[:10] for v in example())) is None
    assert set(profile) == {"shape", "trust", "version", "error", "pitches", "width"}


def test_projection_disabled_prefix_rms_and_mask():
    state = ContextVar("test", default=None)
    effect = Spectrum(fit(example()), NS(state=state))
    a = torch.ones(1, 40, 1)
    h = torch.ones(1, 40, 64) / 64
    h[:, :, 3] = 0
    out = (a, h, torch.ones(1, 40, 32))
    state.set((3, torch.full_like(a, 330.0)))
    assert effect(None, None, out) is out
    token = ACTIVE.set(True)
    try:
        amp, y, noise = effect(None, None, out)
        assert noise is out[2] and torch.equal(y[:, :3], h[:, :3])
        assert (y[:, :, 3] == 0).all() and (y[:, 30, 1] > h[:, 30, 1]).all()
        assert torch.allclose(
            amp * y.norm(dim=-1, keepdim=True) / y.sum(-1, True),
            a * h.norm(dim=-1, keepdim=True) / h.sum(-1, True),
        )
        state.set((3, torch.full((1, 20, 1), 330.0)))
        short = effect(None, None, tuple(v[:, :20] for v in out))
        assert torch.equal(short[1], y[:, :20])
    finally:
        ACTIVE.reset(token)


def test_malformed_profile():
    data = fit(example())
    data["trust"][10][10] = float("nan")
    with pytest.raises(ValueError):
        Spectrum(data, NS(state=None))


def bank(level=0):
    t = np.arange(600) * 0.01
    db = np.where(t % 1.5 < 1.3, level - 20 - 6 * (t % 1.5), level - 80)
    ref = NS(level_hop=0.01, level_start=0, levels=db)
    return NS(reference=ref, meta=[dict(t_on=1.5 * j, dur=1.3) for j in range(4)])


def test_relative_dynamics_and_fallback():
    a = Phrasing(bank())
    c = Phrasing(bank(-9))
    assert np.allclose(a.prior, c.prior, atol=0.001)
    g = NS(boundary=NS(goal=np.zeros(600)), local_kind="impact")
    a.apply(g, 1, 250, 1.0)
    assert not g.boundary.goal.any()
    g.local_kind = "sustain"
    a.apply(g, 1, 250, 1.0)
    assert not g.boundary.goal[:25].any()
    assert g.boundary.goal[220] < -1
    assert abs(g.boundary.goal[-1]) < 1.0e-8
    assert Phrasing(NS(reference=None)).prior is None


def test_control_session():
    for enabled in (True, False):
        assert clean_session({"capture_response": enabled})["capture_response"] is enabled
    for old in ({}, {"capture_response": "enabled"}):
        assert "capture_response" not in clean_session(old)
