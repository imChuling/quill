import threading
from types import SimpleNamespace

import numpy as np
import pytest

from desktop.effort import bounded, decay, loss_curve, prepare
from ui.bridge import QuillBridge
from ui.bridge_session import clean_session

CAL = (np.zeros(10), np.linspace(6, 70, 10))


def test_soft_probe_and_limited_motion():
    ref = np.ones(10000)
    losses = np.arange(1, 11) * 4
    soft = np.repeat(10.0 ** (-losses / 20), 1000)
    np.testing.assert_allclose(loss_curve(ref, soft), losses, atol=0.001)
    drive = np.linspace(-10, 10, 100)
    for slope in (6.0, 30.0, 70.0):
        result = bounded(drive, 0.16, slope)
        assert np.max(abs(result - 0.16)) <= min(0.36, 3 / slope) + 1e-10
        assert np.all(np.diff(result) >= 0)


def test_epoch_does_not_change_with_receiver():
    age = np.arange(120) / 250
    energy = np.exp(-age / (0.7 * 0.48)) * (1 + 0.1 * np.cos(25 * age))
    low, high = [prepare(energy, 250, 65, CAL, True, np.full(10, n)) for n in (10.0, 50.0)]
    assert 14 <= low.fall < high.fall <= 32
    np.testing.assert_allclose(
        low.relative_db, 20 * np.log10(1 + 0.1 * np.cos(25 * age)), atol=1e-7
    )
    assert np.array_equal(low.relative_db, high.relative_db)
    assert prepare(energy, 250, 65, CAL, False).fall == 0


@pytest.mark.parametrize("bad", [[], [0, 0], [np.nan], [np.inf]])
def test_no_invented_signal(bad):
    assert prepare(bad, 250, 65, CAL, True) is None


def test_monotone_nonlooping_decay():
    y = decay(21, 44100)
    assert y[0] == 1 and y[-1] == 0 and (np.diff(y) <= 0).all() and not y.flags.writeable
    assert 20 * np.log10(y[44100]) == pytest.approx(-21, abs=0.01)


def test_prefix_and_noise_guard():
    env = prepare(np.linspace(0.1, 1, 200), 250, 62, CAL, False)
    a = np.sin(2 * np.pi * 330 * np.arange(44100) / 44100) * 0.1
    gain = env.shape(a, 44100)
    np.testing.assert_allclose(env.shape(a[:7056], 44100)[:4200], gain[:4200], atol=0.001)
    for quiet in (np.zeros_like(a), np.full_like(a, 0.00001)):
        assert np.max(abs(env.shape(quiet, 44100))) <= np.max(abs(quiet))


def test_explicit_opt_in_and_failure_atomicity():
    assert "protect_timbre" not in clean_session({"protect_timbre": 1})
    assert clean_session({"protect_timbre": False})["protect_timbre"] is False
    q = SimpleNamespace(_trained=None, _state_lock=threading.Lock(), _protect_timbre=False)
    assert QuillBridge.set_timbre_protection(q, True)["enabled"]
    assert not QuillBridge.set_timbre_protection(q, False)["enabled"]

    def fail():
        raise ValueError("calibration")

    q._trained = SimpleNamespace(calibrate_excitation=fail)
    assert not QuillBridge.set_timbre_protection(q, True)["ok"]
    assert q._protect_timbre is False
