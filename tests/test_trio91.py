"""0.91 invariants for joint partial motion and the driven modal path."""

from types import SimpleNamespace as NS

import numpy as np
import torch

from desktop.body89 import Body
from desktop.detail90 import KEYS, KNOTS, PARTS, TIME, Receiver
from desktop.joint91 import Joint, compress, differences, moments
from desktop.support74 import State


def fake_fit(silent=False):
    t = np.arange(0, 1.6, 0.008)
    w = np.ones((len(t), 8))
    level = np.sin(2 * np.pi * 4.1 * t)
    tune = 20 * np.sin(2 * np.pi * 6.4 * t + 0.4)
    a = np.column_stack((level, tune))
    if silent:
        a[:] = 0
    y = np.zeros_like(w)
    d = differences(a / [2, 20], 3)
    y[:, 1] = d[:, 0] * 2
    y[:, 2] = -d[:, 0] * 2
    y[:, 4] = d[:, 1]
    return compress([moments(t, k, a, y, w, np.full(8, -13.0)) for k in [67, 68, 69, 70, 71]])


def test_causal_origin_and_prefix():
    a = np.random.default_rng(63).normal(size=(300, 2))
    for n in (1, 4, 29, 120):
        np.testing.assert_allclose(differences(a[:n], 6), differences(a, 6)[:n])
    np.testing.assert_allclose(differences(a + 34, 6), differences(a, 6), atol=1.0e-12)


def test_low_rank_and_sign():
    joint = Joint(fake_fit())
    table = joint.table[49, 2:].numpy()
    assert table[0, 1] > 0.1 and table[0, 2] < -0.1
    assert np.linalg.svd(table, compute_uv=False)[2] < 0.0001
    assert torch.count_nonzero(Joint(fake_fit(True)).table[:, 2:]) == 0
    assert torch.count_nonzero(joint.table[0, 1]) == 0
    assert compress([]) is None


def test_sparse_invalid_entries():
    assert Joint({"version": 99}).table is None
    assert Joint({"version": 1, "table": [3.0]}).table is None
    spec = fake_fit()
    spec["table"][4][1][2] = np.nan
    assert Joint(spec).table is None
    x = np.zeros((20, 8))
    assert moments(np.arange(20), 60, x[:, :2], x, x, x[0]) is None


def test_harmonic_budget_and_primed_attack():
    tab = np.zeros((len(KEYS), len(KNOTS) + 3, PARTS))
    tab[:, 3:] = -13
    obj = Receiver(dict(version=1, table=tab.tolist()))
    joint = Joint(fake_fit())
    motion = NS(row=0, linked=False, amount=0.7, strike=None)
    touch = NS(rows={0: (np.zeros(18), np.sin(TIME * 31.0))})
    a = obj.prepare(69, motion, touch, False)
    joint.prime(obj, 40, 250)
    joint.bind(a, 69)
    h = torch.full((1, 270, PARTS), 0.2)
    hz = torch.full((1, 270, 1), 440.0)
    y = a.shape(h, hz, 250)
    torch.testing.assert_close(a.shape(h[:, :40], hz[:, :40], 250), y[:, :40])
    assert torch.equal(y[:, :, 8:], h[:, :, 8:])
    assert y[0, 60:, 1].std() > 0.001 and torch.all(y <= h * 1.59)
    assert torch.corrcoef(y[0, 60:, 1:3].T)[0, 1] < -0.96
    assert torch.count_nonzero(a.shape(h * 0, hz, 250)) == 0


def test_pressure_pump_finite_non_mutating():
    joint = Joint(dict(version=1, modal=True))
    state = State(np.ones(120), np.zeros(120), 7, False, 3, 0.5)
    touch = NS(rows={3: (np.linspace(-10, 0, 18), np.sin(TIME * 41.0))})
    changed = joint.pump(state, touch)
    assert np.ptp(changed.mode) > 0.1
    assert np.all(state.mode == 1)
    assert np.min(changed.mode) >= 0.55 and np.max(changed.mode) <= 1.32
    assert joint.pump(state, None) is state


def test_doublet_onset_prefix_and_silence():
    body = Body(dict(version=1, pair=dict(hz=493, gap=5.5, ratio=0.70)))
    t = np.arange(32000) / 16000
    y = 0.15 * np.sin(2 * np.pi * 440 * t)
    for strike in (True, False):
        st = NS(mode=np.linspace(0.15, 0.72, 600))
        z = body.ring(y, 16000, 69, strike, st)
        np.testing.assert_allclose(body.ring(y[:2560], 16000, 69, strike, st), z[:2560], atol=1e-6)
        assert np.isfinite(z).all() and abs(z).max() < 0.26
        assert not body.ring(y * 0, 16000, 69, strike, st).any()
