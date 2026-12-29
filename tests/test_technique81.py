from types import SimpleNamespace as NS
import numpy as np
import pytest
from desktop.technique81 import (
    oscillation,
    glide,
    connection,
    Inventory,
    apply,
    connect,
)
from neural.perform import FPS


@pytest.mark.parametrize(
    "f,depth,wait", [(4.6, 8, 0.4), (5.6, 17, 0.12), (6.7, 34, 0.26)]
)
def test_delayed_wave(f, depth, wait):
    t = np.arange(480) / FPS
    z = depth * np.sin(t * 2 * np.pi * f) * np.clip((t - wait) / 0.11, 0, 1)
    w, start, corr = oscillation(2, z)
    assert abs(w.rate - f) < 0.32 and start > wait - 0.18 and corr > 0.72
    assert abs(np.ptp(w.cycle) / 2 - depth) < depth * 0.35


def test_reject_steps_and_gaps():
    t = np.arange(270) / FPS
    for x in [
        t * 17,
        50.0 * (t > 0.5),
        4 * np.sin(t * 2 * np.pi * 5.6),
        np.full(t.shape, np.nan),
        np.r_[np.zeros(90), np.ones(90) * 100, np.zeros(90)],
    ]:
        assert oscillation(3, x) is None
    x = 25 * np.sin(t * 2 * np.pi * 6)
    x[::9] = np.nan
    assert oscillation(3, x) is None


@pytest.mark.parametrize("step", [-5, 2, 4])
def test_slide_rejects_platform_and_missing(step):
    t = np.arange(-0.15, 0.15, 0.005)
    hz = lambda x: 440 * 2 ** (step * x / 12)
    z = glide(1, hz(np.clip(0.5 + t / 0.125, 0, 1)), 0.005)
    assert z.span[0] == 1 and z.span[-1] == 0 and np.all(np.diff(z.span) <= 0)
    assert abs(z.duration - 0.125) < 0.018
    assert glide(1, hz(t >= 0), 0.005) is None
    assert glide(1, hz(0.5 * (t > -0.045) + 0.5 * (t > 0.045)), 0.005) is None
    w = hz(np.clip(0.5 + t / 0.12, 0, 1))
    w[30] = np.nan
    assert glide(1, w, 0.005) is None


def test_join_needs_continuity_and_two_notes():
    m = dict(t_on=0.55, dur=0.65, midi=71)
    b = dict(t_on=0.0, dur=0.55, midi=69)
    t = np.arange(0, 1.3, 0.005)
    ref = NS(
        pitch_hop=0.005,
        hz=440 * 2 ** (2 * (t >= 0.55) / 12),
        levels=np.full(len(t), -16.0),
        level_hop=0.005,
        level_start=0.0,
    )

    def check():
        return connection(1, m, b, ref, 2.0, 0.03)

    assert check().glide is None
    b["dur"] = 0.38
    assert check() is None
    b["dur"] = 0.55
    ref.levels[110] = -45.0
    assert check() is None


def test_inactive_and_impact():
    ctl = (np.ones(128),)
    for kind in ("impact", "pulsed", None):
        g = NS(local_kind=kind)
        assert apply(NS(art81=NS()), g, ctl, 67, NS(), 0, 1.0, "on") is ctl
        assert not hasattr(g, "tech81")
    a = np.zeros(4000)
    connect(a, 16000, (1, 0.02, 1))
    assert not np.any(a)


def test_no_new_destination_notes():
    t = np.arange(-0.15, 0.15, 0.005)
    shape = glide(3, 440 * 2 ** (2 * np.clip(0.5 + t / 0.12, 0, 1) / 12), 0.005)
    e = NS(row=3, glide=shape, step=2, elapsed=0.3, depth=2.0, rise=0.03)
    inv = Inventory.__new__(Inventory)
    inv.n = 1
    inv.joins = inv.slides = {3: e}
    inv.waves = {}
    p = NS(art81=inv, last_on=0.3)
    ctl = (np.full(450, 440.0), np.ones(450), FPS, None, None, None, None)
    q = NS(elapsed=0.3, step=2)
    g = NS(previous=67, local_kind="sustain")
    out = apply(p, g, ctl, 69, q, 0, 1.0, "on")
    assert np.isclose(out[0][0], 440 * 2 ** (-2 / 12))
    assert np.all(out[0][60:] == 440) and np.all(ctl[0] == 440)
    p.last_on = 0.6
    g = NS(previous=67, local_kind="sustain")
    apply(p, g, ctl, 69, q, 0, 1.0, "on")
    assert "slide" not in g.tech81 and "join" in g.tech81
