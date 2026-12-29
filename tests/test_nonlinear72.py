"""Local nonlinear transfer and compatibility without private models."""

import numpy as np
import torch
from test_response71 import plan

from desktop.nonlinear72 import Receiver, differential, level
from desktop.response71 import calibrate
from ui.bridge_session import clean_session


def fake():
    beta = np.zeros((89, 18, 6))
    beta[:, 2:, 1] = np.linspace(-7, 7, 89)[:, None]
    beta[:, 2:, 3] = 2
    return Receiver(
        {
            "continuous": dict(
                beta=beta, body=np.zeros((89, 18)), trust=np.ones((89, 18))
            )
        }
    )


def test_pitch_lookup_and_pooled_condition():
    r = fake()
    assert r.key(25, 88).within < 0 < r.key(100, 88).within
    assert r.key(100, 30).touch < 0 < r.key(100, 120).touch
    r.local = False
    assert r.key(25, 88) == r.key(100, 88)
    assert Receiver({}).key(52, 100).support == 0


def test_level_no_mutation_safe_silence():
    r = fake()
    x = np.zeros(400, np.float32)
    soft = level(x, plan(), r.key(95, 40))
    loud = level(x, plan(), r.key(95, 125))
    assert not x.any() and not soft[:41].any() and not soft[300:].any()
    assert np.isclose(loud[210], 3.65) and np.isclose(soft[210], 3.65)
    # Below the ceiling the two touches should produce distinct corrections.
    quiet = level(x, plan(0.45), r.key(95, 40))
    hard = level(x, plan(0.45), r.key(95, 125))
    assert 0 < hard[210] < quiet[210] < 3.65
    assert np.all(level(x - 40, plan(), r.key(50, 95)) <= -40)
    assert level(x, (*plan()[:2], False, True), r.key(72, 90)) is x


def test_no_spectral_energy_is_invented():
    n = 300
    x = torch.zeros(1, n, 18)
    x[:, :, 0] = 1
    r = fake().key(65, 92)
    assert torch.equal(x, calibrate(x, x, torch.zeros(18), plan(), r))
    x[:, :, 3] = 0.1
    assert torch.equal(x, calibrate(x, x * 0, torch.zeros(18), plan(), r))
    z = calibrate(x, x, torch.zeros(18), plan(), r)
    assert torch.equal(x[:, :41], z[:, :41])
    assert torch.all(z[:, :, 2] == 0)
    assert torch.isfinite(z).all() and z[0, -1, 3] > x[0, -1, 3]


def test_response_is_bounded_and_touch_dependent():
    t = plan()[0]
    z = np.zeros(300)
    a, b = [differential(t, fake().key(100, v), z, 0.9, z + 1, 300) for v in [40, 125]]
    assert np.max(abs(a - b)) > 0.05 and max(a.max(), b.max()) < 6.06
    assert np.all(differential(t, fake().key(100, 120), z, 1.0, z, 300) == 0)


def test_old_session_opt_in_only():
    assert "nonlinear_response" not in clean_session({})
    assert "nonlinear_response" not in clean_session({"nonlinear_response": "yes"})
    assert clean_session({"nonlinear_response": True})["nonlinear_response"]
