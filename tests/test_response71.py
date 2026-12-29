"""Receiver-only calibration invariants, no private assets or MIDI ports."""

from types import SimpleNamespace as Obj
import numpy as np
import torch
from desktop.response71 import Contours, Target, robust, shape_level, calibrate
from test_sequence70 import policy
from ui.bridge_session import clean_session


def plan(sign=1, n=300):
    weight = np.ones(n, dtype=np.float32)
    weight[:41] = 0
    return Target(sign * weight * 5, sign * weight * 6, weight, weight), 1.0, True, True


def test_robust_support():
    x = np.ones(60)
    assert not robust([x, x], 60)[1].any()
    m, w = robust([x, x, x * 20], 60)
    assert np.allclose(m, 1) and w.min() > 0.95


def test_monotone_level_and_protected_prefix():
    x = np.zeros(350)
    for sign in (-1, 1):
        z = shape_level(x, plan(sign))
        assert not z[:41].any() and not z[300:].any()
        assert 0 < z[170] * sign <= 3.8
    assert np.all(shape_level(x - 40, plan()) <= -40)
    assert not x.any()


def test_no_source_invents_no_colour():
    q = policy()
    c = Contours(q, [dict(t_on=i * 2.0) for i in range(6)], None)
    g = Obj(sequence_report=dict(row=q.rows[0]))
    c.attach(g, 1)
    assert not g.response71[0].valid.any()
    for a in (Obj(sequence_report=None), Obj(sequence_report=dict(row=999))):
        c.attach(a, 1)
        assert not hasattr(a, "response71")


def test_no_partial_birth_no_uncertain_boost():
    x = torch.ones((1, 300, 18))
    beta = torch.zeros(18)
    assert torch.equal(calibrate(x, 0 * x, beta, plan()), x)
    assert calibrate(x[:, :40], x, beta, plan()).shape[1] == 40
    x[:, :, 2:] = 0
    assert torch.equal(calibrate(x, x, beta, plan()), x)


def test_supported_relative_colour_uses_receiver_sensitivity_and_is_scale_free():
    x = torch.ones((1, 300, 18))
    x[:, :, 3] = 0
    trust = torch.ones_like(x)
    beta = torch.tensor([-3.0, -3.0] + [3.0] * 16)
    y = calibrate(x, trust, beta, plan())
    assert torch.equal(y[:, :41], x[:, :41])
    assert torch.equal(y[:, :, 3], x[:, :, 3])
    assert torch.allclose(y * 4, calibrate(x * 4, trust, beta, plan()))
    z = calibrate(x, trust, -beta, plan())
    assert y[0, 120, 4] > z[0, 120, 4] > 1
    assert y[0, 120, 1] < 1
    assert torch.equal(x[:, :, 4], torch.ones_like(x[:, :, 4]))


def test_reset_and_session():
    assert clean_session({"response_control": True})["response_control"]
    assert "response_control" not in clean_session({"response_control": 1})
    assert "response_control" not in clean_session({})
