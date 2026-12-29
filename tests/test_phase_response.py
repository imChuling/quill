from types import SimpleNamespace
import numpy as np
import torch
from desktop import phase_response as phase


def test_relative_trajectory():
    t = np.arange(100) / 100
    y = -7 * np.exp(-20 * t) + 3 * np.sin(t * 4)
    a = phase.drivers(t, y)
    np.testing.assert_allclose(a, phase.drivers(t, y - 40), atol=1e-12)
    np.testing.assert_allclose(a[18], 0, atol=1e-12)
    assert not np.allclose(a[:, 2:], phase.drivers(t, y[::-1])[:, 2:])


def test_validate_and_abstain():
    assert phase.examples(None) is phase.fit(None) is None
    for bad in (None, {}, [[1]], [[np.nan] * phase.PARTS] * 4, [[10] * phase.PARTS] * 4):
        assert phase.table(dict(slopes=bad, version=1)) is None
    g = SimpleNamespace()
    phase.prepare(g, np.ones((4, phase.PARTS)), 100)
    assert not hasattr(g, "phase_response")
    g.identity_drive = True
    g.boundary = SimpleNamespace(goal=np.full(100, np.nan))
    phase.prepare(g, np.ones((4, phase.PARTS)), 100)
    assert not hasattr(g, "phase_response")


def test_receiver_support_and_bounds():
    g = SimpleNamespace(
        identity_drive=True,
        previous=-1,
        linked={},
        boundary=SimpleNamespace(goal=np.linspace(-15.0, 0.0, 100)),
    )
    slopes = phase.table(dict(slopes=[[9.0] * phase.PARTS] * 4, version=1))
    phase.prepare(g, slopes, 100)
    assert g.linked["phase_response"] and g.phase_response.abs().max() <= 3.0
    dyn = torch.zeros(1, 50, phase.PARTS)
    body = dyn - 12
    support = torch.ones_like(dyn)
    support[:, :, 0] = 0
    body[:, :, 1] = -42.0
    assert phase.apply(dyn, body, support) is dyn
    token = phase.ACTIVE.set(g.phase_response)
    try:
        out = phase.apply(dyn, body, support)
        assert not out[:, :, :2].any() and out[:, :, 2:].any()
        assert not dyn.any()
        assert torch.equal(phase.apply(dyn[:, :10], body[:, :10], support[:, :10]), out[:, :10])
    finally:
        phase.ACTIVE.reset(token)
    assert phase.ACTIVE.get() is None


def test_note_holdout_with_synthetic_instrument():
    rng = np.random.default_rng(37)
    ids = np.repeat(np.arange(16), 20)
    x = rng.normal(0, 0.5, size=(len(ids), 4))
    y = x @ rng.normal(size=(4, phase.PARTS))
    profile = phase.fit((ids, x, y, np.ones_like(y) / 20))
    assert profile["notes"] == 16
    assert np.mean(abs(y - x @ phase.table(profile))) < 0.25 * np.mean(abs(y))
