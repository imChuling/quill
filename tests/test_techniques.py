"""Regression guards for the optional native Solo technique layer."""

from types import SimpleNamespace as NS
import numpy as np
import pytest

from desktop.techniques import FPS, Connected, automatic, glide_time, periodic, transfer
from ui.bridge_session import clean_session


def test_cycle_keeps_source_rate_and_ignores_drift():
    t = np.arange(2 * FPS) / FPS
    for hz in (4.5, 6.0, 7.0):
        wave = periodic(3, 15 * np.sin(t * hz * 2 * np.pi) + 8 * t)
        assert wave.rate == pytest.approx(hz, abs=0.13)
        assert wave.entry[0] == 0.0
        assert abs(wave.cycle.mean()) < 1.0e-6
    for x in [np.ones(400), t * 120, np.full(400, np.nan), np.arange(15)]:
        assert periodic(0, x) is None


def test_slide_rejects_jump_and_drift():
    for sign in (-1, 1):
        good = sign * np.interp(np.arange(48), [0, 3, 16, 47], [0, 0, 170, 170])
        assert 0.05 <= glide_time(good, 0.54) <= 0.2
        assert glide_time(good * 0.15, 0.54) is None
        assert glide_time(sign * (np.arange(48) > 12) * 180, 0.44) is None


def test_capture_uses_only_overlaps_supported_by_this_donor():
    p = NS(techniques=NS(slides={2: True}), last_on=1.0)
    b = NS(
        _live_player=p,
        _trained=NS(native=True, detail=True, expressive_detail=True),
        _expressive_keys=True,
        _follow_take=True,
        _technique_mode="capture",
        _live_ready=True,
    )
    assert automatic(b, "slide", 67, 60, 1.4) == "slide"
    assert automatic(b, "slide", 67, 60, 1.1) == "legato"
    assert automatic(b, "slide", 72, 60, 1.4) == "legato"
    assert automatic(b, "pluck", 67, -1, 1.4) is None
    b._technique_mode = "legato"
    assert automatic(b, "slide", 67, 60, 1.4) == "legato"
    b._technique_mode = "slide"
    assert automatic(b, "legato", 62, 60, 1.4) == "slide"
    p.techniques.slides.clear()
    assert automatic(b, "slide", 67, 60, 1.4) == "legato"
    b._voice_mode = "poly"
    assert automatic(b, "slide", 67, 60, 1.4) is None


def test_wheel_and_transposition():
    w = periodic(1, 20 * np.sin(np.arange(FPS) / FPS * 2 * np.pi * 6))
    bank = NS(waves={1: w}, joins={}, choose=lambda *args: 1)
    p = NS(techniques=bank, row=3, bank=None)
    b = NS(_technique_mode="capture", _live_vib=0.0)
    g = NS(previous=-1, boundary=NS(interval=0.6))
    c = (np.ones(450), np.ones(450), FPS, None, None, None)
    assert transfer(b, p, g, c, 60, 1, 1.0) is c
    b._live_vib = 0.8
    a = transfer(b, p, g, c, 60, 1, 1.0)
    z = transfer(b, p, g, c, 72, 1, 1.0)
    np.testing.assert_allclose(z[0], 2 * a[0])
    assert abs(1200 * np.log2(a[0] / a[0][0])).max() <= 35.001
    assert np.ptp(a[5]) > 16
    assert transfer(b, p, g, c, 60, 0, 1.0) is c


def test_join_does_not_modify_body_or_boost_silence():
    g = NS(boundary=NS(goal=np.r_[np.full(13, -28.0), np.zeros(180)]), join=0.008)
    shape = Connected(3, 0.02, 1.0)
    shape.plan(g, FPS)
    assert g.join == pytest.approx(0.020)
    assert -28 < g.boundary.goal[2] <= -15
    assert np.all(g.boundary.goal[30:] == 0.0)
    y = np.zeros(44100)
    shape.realize(y, 44100, 0.02)
    assert not y.any()
    y[:] = 0.15
    shape.realize(y, 44100, 0.02)
    assert np.all(y[4410:] == 0.15)
    assert np.max(abs(np.diff(y))) < 0.001


def test_legacy_session_is_opt_in():
    for bad in (None, "unknown", [], True):
        assert "technique_mode" not in clean_session({"technique_mode": bad})
    assert "technique_mode" not in clean_session({})
    assert clean_session({"technique_mode": "capture"})["technique_mode"] == "capture"
