"""Explicit non-interference checks at the sustained performance boundary."""

from types import SimpleNamespace as S

import numpy as np
import pytest

from desktop.identity import action, prepare, plan
from desktop.excitation import Excitation


def gesture(curve):
    return S(
        linked={"row": 5},
        local_kind="sustain",
        previous=62,
        neutral=0.32,
        boundary=S(goal=curve),
        colour=np.ones(len(curve)),
        force_curve=np.zeros(len(curve)),
    )


def test_receiver_calibration_and_no_bank_read():
    db = np.sin(np.arange(350) / 23) * 4
    a, b = gesture(db.copy()), gesture(db.copy())
    b.colour *= -1
    b.force_curve[:] = 1
    b.player = object()
    for g in (a, b):
        prepare(g, 65, (None, [11.0] * 10), 250)
        np.testing.assert_array_equal(g.boundary.goal, db)
    np.testing.assert_array_equal(a.identity_drive, b.identity_drive)
    np.testing.assert_array_equal(a.force_curve, b.force_curve)
    assert a.linked["identity"]
    c = gesture(db)
    prepare(c, 65, (None, [50.0] * 10), 250)
    assert np.ptp(c.identity_drive) < np.ptp(a.identity_drive)
    np.testing.assert_array_equal(c.force_curve, a.force_curve)


@pytest.mark.parametrize("joined", [True, False])
def test_motion_is_relative(joined):
    level = np.linspace(-21, 9, 365)
    anchor, force = action(level, 250, joined)
    shifted, other = action(level + 7, 250, joined)
    assert shifted - anchor == pytest.approx(7.0)
    np.testing.assert_allclose(force, other, atol=1e-10)
    assert force[0] == 0 and 0 < force[-1] <= 1
    if joined:
        assert not np.count_nonzero(force[:13])


@pytest.mark.parametrize("kind", ["impact", "pulsed", None])
def test_leave_other_excitations_intact(kind):
    g = gesture(np.zeros(100))
    g.local_kind = kind
    prepare(g, 60, None, 250)
    assert not hasattr(g, "identity_drive")


def test_invalid_or_unlinked():
    for db in (np.zeros(7), np.full(200, np.nan)):
        assert action(db, 250, False) is None
    g = gesture(np.zeros(500))
    g.linked = {}
    prepare(g, 60, None, 250)
    assert not hasattr(g, "identity_drive")


def test_excitation_preserves_native_partials_and_does_not_open_noise():
    import torch

    hook = Excitation(12, 8)
    hook.paired_touch = True
    z = plan(50)
    assert not z.any()
    h = torch.linspace(0.01, 1, 54 * 12).reshape(1, 54, 12)
    amp = torch.ones(1, 54, 1)
    noise = torch.ones(1, 54, 8)
    with hook.key(z, 4, 84, adaptive=True, force=-torch.ones(50), local=True):
        out = hook(None, None, (amp, h, noise))
    torch.testing.assert_close(out[1], h)
    assert (out[2] <= noise).all() and (out[2] < noise).any()
    assert hook.state.get() is None
