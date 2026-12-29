"""Invariants for the second pitch view, level contours and receiver coloring."""

from types import SimpleNamespace as Obj

import numpy as np
import torch

from desktop.capture_response import ACTIVE, Spectrum
from desktop.held_actions import HeldActions, Query
from desktop.resonant_actions import color, corroborate, develop, extended, level_paths
from neural.perform import FPS
from ui.bridge_session import clean_session


def wave(d=1.1):
    t = np.arange(int(FPS * d)) / FPS
    x = 15 * np.sin(t * 2 * np.pi * 5.7) + 2 * np.sin(t * 2 * np.pi * 11.4)
    return t, x, np.rint(x / 10) * 10


def test_two_views_agree_after_a_slide_and_transposition():
    t, x, y = wave()
    x[:40] += np.linspace(180, 0, 40)
    a = corroborate(x, y)
    b = corroborate(x + 1200, y - 500)
    assert a is not None and a.start > 0.1
    assert abs(a.frequency - 5.7) < 0.4 and 10 < a.depth < 19
    assert np.allclose(a.period, b.period)


def test_reject_drift_scoop_dropouts_and_tracker_conflict():
    t, x, y = wave()
    for v in [
        110 * t,
        200 * np.exp(-t / 0.12),
        np.round(3 * t) * 100,
        np.zeros_like(t),
    ]:
        assert corroborate(v, v) is None
    assert corroborate(x, 16 * np.sin(t * 2 * np.pi * 4)) is None
    y[::52] = np.nan
    assert corroborate(x, y) is None
    assert corroborate(x[10:], y) is None


def source():
    t, x, y = wave()
    db = -18 + 4 * t + 0.05 * x
    ref = Obj(
        levels=db,
        level_hop=1 / FPS,
        level_start=0.0,
        pitch_hop=1 / FPS,
        hz=440 * np.exp2(y / 1200),
    )
    meta = [dict(t_on=0.0, dur=1.1)]
    old = HeldActions.__new__(HeldActions)
    old.rows = np.array([0])
    old.risk = np.ones(1, bool)
    old.positive = np.zeros(1, bool)
    old.rate = 0.0
    old.age = 0.5
    old.waves = {}
    old.lengths = np.array([1.1])
    old.cues = np.zeros((1, 3))
    p = Obj(
        held_actions=old, bank=Obj(meta=meta, reference=ref), row=0, fine_pitch={0: x}
    )
    return p


def test_candidate_is_separate_and_key_up_censors_its_onset():
    p = source()
    h = extended(p)
    assert (
        h.added_rows == {0}
        and not p.held_actions.waves
        and not p.held_actions.positive[0]
    )
    q = Query(0, 0, 0, 0.42, 0.0, 0.0, -1)

    def render(n):
        z = np.full(n, 440.0)
        _, candidate = h.sustain(q, h.weights(q), z, 69, 1.0)
        return z, candidate

    a, result = render(550)
    b, _ = render(300)
    assert np.array_equal(a[:300], b)
    assert np.all(a[: round(result[1] * FPS)] == 440.0)
    assert np.ptp(b) > 4
    assert render(50)[1] is None
    assert h.sustain(q, np.zeros(1), a, 69, 1.0)[1] is None


def test_level_has_no_absolute_recording_volume_or_receiver_state():
    p = source()
    a, u = level_paths(p, [0])[0]
    p.bank.reference.levels += 23
    b, v = level_paths(p, [0])[0]
    assert np.allclose(a, b) and np.allclose(u, v)
    assert not u[0] and not u[-1]
    h = extended(p)
    g = Obj(boundary=Obj(goal=np.zeros(620)), local_kind="impact")
    develop(h, p, g, np.full(620, 440.0), 69, 1.0, False)
    assert not hasattr(g, "action_drive")
    g.local_kind = "sustain"
    develop(h, p, g, np.full(620, 440.0), 69, 1.0, False)
    assert np.max(abs(g.action_drive)) <= 1.0
    assert np.max(g.boundary.goal) <= 1.45 and np.min(g.boundary.goal) >= -2.3
    assert np.all(g.boundary.goal[300:] == 0)


def test_receiver_gradients_interact_with_the_same_control():
    h = torch.full((1, 24, 18), 0.2)
    h[:, :, 2] = 0.0
    delta = np.linspace(0, 1.0, 16, dtype=np.float32)
    beta = torch.linspace(-5, 5, 18)
    a = color(h, torch.ones_like(h), delta, beta)
    b = color(h, torch.ones_like(h), delta, -beta)
    assert a[0, 15, 0] < b[0, 15, 0] and a[0, 15, -1] > b[0, 15, -1]
    assert torch.equal(a[:, :, 2], h[:, :, 2]) and torch.equal(a[:, 16:], h[:, 16:])
    assert torch.equal(h, color(h, torch.zeros_like(h), delta, beta))


def test_projected_spectrum_keeps_norm_prefix_and_noise():
    data = dict(version=1, shape=np.full((89, 18), 0.3), trust=np.ones((89, 18)))
    clarity = Obj(state=Obj(get=lambda: (2, torch.full((1, 30, 1), 440.0))))
    layer = Spectrum(data, clarity, Obj(beta=torch.linspace(-5, 5, 18)[None, :]))
    base = torch.full((1, 30, 22), 0.14)
    amp = torch.ones((1, 30, 1))
    noise = torch.ones((1, 30, 8))
    token = ACTIVE.set(np.ones(20, dtype=np.float32))
    try:
        gain, y, n = layer(None, None, (amp, base, noise))
    finally:
        ACTIVE.reset(token)
    assert n is noise and torch.equal(base[:, :2], y[:, :2])
    assert torch.allclose(y.norm(dim=-1), base.norm(dim=-1), atol=1e-6)
    assert torch.isfinite(gain).all()
    assert not torch.equal(y, base)
    assert layer(None, None, (amp, base, noise))[1] is base


def test_session_opt_in():
    assert clean_session({"resonant_actions": True})["resonant_actions"]
    assert "resonant_actions" not in clean_session({"resonant_actions": "False"})


def test_existing_motion_is_protected_even_without_a_label():
    from desktop.resonant_actions import occupied

    t = np.arange(360) / FPS
    y = 440 * np.exp2(14 * np.sin(2 * np.pi * 5.8 * t) / 1200.0)
    assert occupied(y)
    assert not occupied(440 * np.exp2(3 * np.sin(2 * np.pi * 5.8 * t) / 1200.0))
    assert not occupied(440 * np.exp2(38 * t / 1200.0))
    assert not occupied(y[:90])
