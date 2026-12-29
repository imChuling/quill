"""Causal rendering, receiver isolation and negative controls for the 0.90 trio."""

from types import SimpleNamespace as NS

import numpy as np
import torch

from desktop.detail90 import KEYS, KNOTS, PARTS, TIME, Receiver, Touch
from desktop.fit90 import contacts, fit


def receiver():
    table = np.zeros((len(KEYS), len(KNOTS) + 3, PARTS))
    table[:, 0, :5] = 0.85
    table[:, 1, 2] = 2
    table[:, 2, 3] = -1.7
    table[:, 3:] = -15
    table[:, 3, 1] = -20
    return Receiver(dict(version=1, table=table.tolist()))


def touch(offset=0):
    t = np.arange(0, 1.5, 0.005)
    levels = offset - 32 + 2.4 * np.sin(t * 2 * np.pi * 5) - 10 * np.exp(-t / 0.023)
    return Touch(
        NS(
            meta=[dict(t_on=0, dur=1.2)],
            reference=NS(level_hop=0.005, level_start=0, levels=levels),
        ),
        False,
    )


def plan(amount=0.7):
    return NS(row=0, amount=amount, linked=False, strike=None)


def test_sustained_motion_is_relative_and_censored():
    a = touch().rows[0]
    b = touch(15).rows[0]
    for x, y in zip(a, b):
        np.testing.assert_allclose(x, y, atol=1.0e-7)
    assert np.all(a[1][TIME > 1.2] == 0)
    assert np.std(a[1][:100]) > 0.4
    assert not Touch(NS(), True).rows


def test_decoupled_partial_dynamics():
    r = receiver()
    a = r.prepare(69, plan(), touch(), False)
    b = r.prepare(69, plan(0), touch(), False)
    h = torch.ones((1, 400, PARTS))
    hz = torch.full((1, 400, 1), 440.0)
    x = a.shape(h, hz, 250)
    z = b.shape(h, hz, 250)
    assert (x - z).abs().max() > 0.01
    assert torch.equal(x[:, :, 5:], h[:, :, 5:])
    assert torch.equal(x[:, :40], a.shape(h[:, :40], hz[:, :40], 250))
    # Equal cents relative to each played key. An excursion outside the
    # local response domain should not drag the body along with a slide.
    c = r.prepare(81, plan(), touch(), False)
    torch.testing.assert_close(x, c.shape(h, hz * 2, 250))
    torch.testing.assert_close(x, a.shape(h, hz * 1.15, 250))
    assert (x - a.shape(h, hz * 1.01, 250)).abs().max() > 0.01
    assert torch.isfinite(x).all() and x.min() >= 0.63 and x.max() <= 1.59


def test_prefix_and_silent_attack():
    a = receiver().prepare(69, plan(), touch(), False)
    y = np.ones(32000, dtype=np.float32) * 0.1
    x = y[:2560].copy()
    a.onset(y, 16000)
    a.onset(x, 16000)
    np.testing.assert_array_equal(x, y[:2560])
    assert y[1] < 0.1 and np.all(y[2300:] == np.float32(0.1))
    x.fill(0)
    a.onset(x, 16000)
    assert not x.any()
    assert receiver().prepare(69, plan(), touch(), True).row is None


def test_missing_and_invalid_inputs():
    assert receiver().prepare(110, plan(), None, False) is None
    assert Receiver(dict(version=1, table=[[1.0]])).table is None
    assert Receiver(dict(version=1, table=[[float("nan")]])).table is None
    assert Receiver(dict(version=5)).bank is None
    assert not contacts(np.zeros(16000), 16000, dict(hz=360), dict(modes=[[2.67, 0.18, 5.0, 4]]))


def test_measured_modal_decay():
    sr = 16000
    t = np.arange(sr * 3) / sr
    x = np.zeros_like(t)
    for start in [0.2, 1.0, 1.8, 2.5]:
        dt = (t - start).clip(0)
        x += np.exp(-4 * dt) * np.sin(2 * np.pi * 400 * dt) + 0.32 * np.exp(-14 * dt) * np.sin(
            2 * np.pi * 1050 * dt
        )
    spec = contacts(x, sr, dict(hz=400), dict(modes=[[2.625, 0.18, 6.0, 4]]))
    assert spec["modes"][0][3] >= 3
    assert 11 < Receiver(spec).bank.modes[0][2] < 17


def test_capture_does_not_rebind_existing_fitter():
    from desktop.native_capture import worker

    assert "fit" not in worker.__code__.co_varnames


def test_dense_measurements(tmp_path):
    import json

    sr = 16000
    notes = [dict(t_on=i * 0.5, dur=0.5) for i in range(6)]
    stamp = np.arange(sr * 3) / sr
    x = np.sin(2 * np.pi * 440 * stamp) + (0.10 + 0.05 * np.sin(2 * np.pi * 4 * stamp)) * np.sin(
        2 * np.pi * 880 * stamp
    )
    style = tmp_path / "style.npz"
    np.savez(style, meta=json.dumps(notes), reference_hz=np.full(600, 440.0), reference_hop=0.005)
    info = fit(x, sr, style, {}, None)
    assert info["notes"] == 6
    assert Receiver(info).table[49, 0, 1] > 0.5
    assert Receiver(info).table[70, 0, 1] < 0.01


def test_driven_modes_keep_their_own_loss_and_isolate_transient():
    from desktop.modal73 import Bank

    old = Bank(dict(version=1, modes=[[2.65, 0.18, 5.0, 5]]))
    rec = Receiver(dict(version=1, modes=[[2.65, 0.31, 10.0, 5]], upper=[[6.15, 0.01, 28.0, 4]]))
    driven = NS(impact=False, row=0)
    struck = NS(impact=True, row=0)
    bank = rec.resonator(old, driven)
    assert bank.modes[0][2] == 10 and bank.modes[0][1] < 0.18
    assert rec.resonator(old, struck).modes[0][1] == 0.31
    assert old.modes == [(2.65, 0.18, 5.0)]
    x = np.full(5000, 0.1)
    y = x.copy()
    rec.contact(x, 16000, 69, driven, 0.68, touch())
    rec.contact(y, 16000, 69, struck, 1.0, None)
    assert 0 < np.std(x) < np.std(y) < 0.003
    assert np.all(y[2200:] == 0.1)
    above = np.full(5000, 0.1)
    rec.contact(above, 16000, 100, struck, 1.0, None)
    assert np.all(above == 0.1)
