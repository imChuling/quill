"""Control tests with no URMP material or audio hardware."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from desktop.boundary import Boundary
from desktop.key_detail import detailed_controls
from desktop.phrase import leading_floor, next_valid_row
from desktop.residual_fit import Residual
from desktop.voicing import ONSET, PARTS, Instrument, Voicing
from tests.test_follow_take import capture, play


def test_floor_needs_separation_confidence_and_register():
    hz = np.full(400, 440.0)
    hz[:24] = 60
    rows = [dict(midi=69, dur=0.12, t_on=0.25 * i, level_db=-16) for i in range(6)]
    ref = SimpleNamespace(hz=hz, pitch_hop=0.005)
    rows[0].update(level_db=-35, midi=34.51)
    check = lambda: leading_floor(rows, ref, list(range(6)))
    assert check() == {0}
    rows[0]["level_db"] = -22
    assert not check()
    rows[0]["level_db"] = -35
    hz[:24] = 61.74
    assert not check()
    hz[:24] = 60
    rows[1]["t_on"] = 0.125
    assert not check()
    rows[1]["t_on"] = 0.25
    for m in rows[1:]:
        m["midi"] = 38
    assert not check()


def test_long_silence_needs_repeated_lock_and_contrast():
    hz = np.full(1200, 440.0)
    hz[:300] = 60.0
    rows = [dict(midi=34.5, dur=.4, t_on=.5*i, level_db=-39) for i in range(3)]
    rows.extend(dict(midi=69, dur=.2, t_on=2.0+.3*i, level_db=-14) for i in range(6))
    ref = SimpleNamespace(hz=hz, pitch_hop=.005)
    def skipped():
        return leading_floor(rows, ref, list(range(len(rows))))
    assert skipped() == {0, 1, 2}
    rows[0]["level_db"] = -30
    assert not skipped()
    rows[0]["level_db"] = -39
    hz[100:130] = 62.0
    assert not skipped()
    hz[:300] = 60.0
    rows[3]["t_on"] = 1.51
    assert not skipped()


def test_filter_is_opt_in_and_non_destructive():
    player = capture()
    p = player.phrase
    p.lead_in = {0}
    next_valid_row(player, 0)
    assert player.position == 0
    next_valid_row(player, 0, skip_lead=True)
    assert player.position == 1 and p.order == [0, 1, 2] and not p.quiet


@pytest.mark.parametrize("interval", [0.06, 0.21, 0.49, 1.4])
def test_keyboard_boundary_is_frozen_for_sustain(interval):
    player = capture()
    play(player, 0)
    player.key_history = ("check", 69, 0.0, np.zeros(20), np.ones(20))
    ctl = play(player, interval, 70, True)
    _, g = detailed_controls(player, 70, 0, 1.0, 69, interval, ctl)
    b = Boundary(g, 1.0, 250)
    assert 0.006 <= g.join <= 0.023 and g.break_db == 0
    signal = 0.04 * np.sin(np.arange(44100) * 0.06)
    x = b.shape(signal[:7056], 44100, 250)
    play(player, interval + 0.05, 71, True)
    y = b.shape(signal, 44100, 250)
    assert np.isfinite(y).all()
    np.testing.assert_allclose(x[:5000], y[:5000], atol=1.0e-6)
    assert np.max(abs(y)) < 1


def profile():
    data = dict(
        version=1,
        support=[46, 84],
        drive=0.16,
        beta=np.full((3, PARTS), 1.0).tolist(),
        motion=dict(slopes=np.full((2, PARTS), 0.5).tolist()),
    )
    return dict(voicing=data, residual={"version": 1, "db": [0.8] * 17})


def test_forward_control_is_local_continuous_and_energy_bounded():
    dec = SimpleNamespace(n_harm=60, n_noise=65)
    voice = Instrument(dec, profile())
    f = torch.linspace(220, 380, 96).view(1, -1, 1)
    l = torch.linspace(0, 0.5, 96).view(1, -1, 1)
    h = torch.ones(1, 96, 60)
    old = (torch.ones_like(f), h, torch.ones(1, 96, 65))
    assert voice(dec, (f, l), old) is old
    with voice.key(7, 0.9):
        updated = voice(dec, (f, l), old)
        short = voice(dec, (f[:, :40], l[:, :40]), tuple(x[:, :40] for x in old))
    assert ONSET.get() is None and not torch.equal(h, updated[1])
    for a, b in zip(updated, short):
        torch.testing.assert_close(a[:, :40], b)

    def rms(out):
        amp, color, _ = out
        mask = f * torch.arange(1, 61) < 8000
        return (
            amp * (mask * color).norm(dim=-1, keepdim=True) / (color.sum(-1, keepdim=True) + 1.0e-7)
        )

    torch.testing.assert_close(rms(old), rms(updated))
    assert h.min() == 1 and h.max() == 1
    with pytest.raises(RuntimeError):
        with voice.key(0, 1.0):
            raise RuntimeError
    assert ONSET.get() is None


def test_nonfinite_and_excess_profile_rejected():
    with pytest.raises(ValueError):
        Residual(dict(version=1, db=[np.inf] * 17), 65)
    data = profile()["voicing"]
    data["motion"]["slopes"][0][1] = 8.0
    with pytest.raises(ValueError):
        Voicing(data, 60)
    with pytest.raises(ValueError):
        Residual(dict(version=1, db=[0.1] * 16), 65)
