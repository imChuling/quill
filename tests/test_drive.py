from types import SimpleNamespace as S
import pytest
import numpy as np
import torch

from desktop.drive import Drive, decoder_input
from desktop.energy import Energy
from desktop.excitation import Excitation


def fixture(kind, offset=0.0):
    t = np.arange(1400) / 100
    gap = 0.35 if kind == "pulse" else 2.0
    phase = (t - 0.18) % gap
    if kind == "pulse":
        db = -12 - 23 * np.minimum(phase / 0.19, 1)
    elif kind == "beat":
        db = -12 - 9 * np.cos(t * 2 * np.pi * 5.5)
    else:
        db = -12 - 10 * phase + 4 * np.sin(phase * 2 * np.pi * 5.5)
    b = S(
        meta=[dict(t_on=start, dur=gap * 0.94) for start in np.arange(0.18, 13, gap)],
        reference=S(levels=db + offset, level_start=0.0, level_hop=0.01),
    )
    return Drive.fit(b, Energy.fit(b))


def test_scales_reject_beating_and_recover_underlying_decay():
    assert fixture("beat").kind == "sustain"
    a = fixture("ring")
    assert a.kind == "impact"
    assert a.energy.fall == pytest.approx(10, abs=1)
    assert fixture("ring", -8.0).energy.fall == pytest.approx(a.energy.fall)
    assert Drive.fit(None, None) is None


@pytest.mark.parametrize("kind", ["pulse", "beat", "ring"])
def test_ablated_drive_preserves_requested_level_and_pitch(kind):
    profile = fixture(kind)
    ctl = (np.full(1000, 440.0),)
    curves = []
    for coupled in [False, True]:
        g = S(previous=-1, boundary=S(interval=0.34, goal=np.zeros(100)), db=np.zeros(100))
        assert profile.apply(g, ctl, 1.0, coupled) is ctl
        curves.append(g.boundary.goal)
        assert hasattr(g, "force_curve") == coupled
    assert (ctl[0] == 440.0).all()
    np.testing.assert_equal(*curves)
    assert np.isfinite(g.force_curve).all() and abs(g.force_curve).max() <= 1
    if kind == "pulse":
        assert profile.kind == "pulsed"
        assert np.ptp(curves[0][200:]) < 0.1
        assert curves[0][25] > curves[0][-1] + 5


def test_force_is_local_to_one_voice_and_cannot_open_noise_bands():
    ex = Excitation(8, 16)
    plan = torch.zeros(3, 100)
    output = tuple(torch.ones(1, 100, k) for k in (1, 8, 16))
    with ex.key(plan, 0, 90, force=-torch.ones(100)):
        _, _, noise = ex(None, None, output)
        assert torch.all(noise <= output[2]) and noise.min() < 0.9
        with ex.key(plan, 0, 90):
            assert ex.force.get() is None
        assert ex.force.get() is not None
    assert ex.force.get() is None
    assert ex(None, None, output) is output
    x = np.linspace(-0.1, 0.2, 240)
    np.testing.assert_array_equal(
        decoder_input(x, S(force_curve=np.zeros(240), neutral=0.0), 240), x
    )
