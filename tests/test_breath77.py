"""Regression checks for B-only adaptation and causal MIDI continuation."""

from types import SimpleNamespace as NS

import numpy as np
from desktop.breath77 import Breath, correction, measure, inputs, adapt, PRIOR
from desktop.flow75 import Motion
from desktop.movement76 import Continuations
from ui.bridge_session import clean_session


def build(n=7, gain=0, transpose=0):
    t = np.arange(250 * n) / 250.0
    levels = (
        -24
        + gain
        + 0.8 * np.sin(2 * np.pi * 1.3 * t)
        + 0.28 * np.sin(2 * np.pi * 5.6 * t)
    )
    b = NS(
        reference=NS(levels=levels, level_start=0.0, level_hop=0.004),
        meta=[
            dict(
                t_on=i,
                dur=0.96,
                midi=65 + i * (-1) ** i + transpose,
                level_db=-18 + gain + i,
            )
            for i in range(n)
        ],
    )
    mo = Motion(b, NS(cycle=None, rows=range(n), rate=35.0))
    return Breath(b, Continuations(b, mo))


def test_default_missing_and_sparse():
    assert "breath_response" not in clean_session({"breath_response": "yes"})
    assert clean_session({"breath_response": True})["breath_response"]
    assert build(2).render(0, None) is None


def test_gain_and_key_independence():
    a, b = build(), build(gain=7, transpose=-7)
    q = NS(step=5, elapsed=0.4, touch=0.6)
    for i in a.base.links:
        ((x, _), r), ((y, _), s) = a.render(i, q, 0.27), b.render(i, q, 0.27)
        np.testing.assert_allclose(x, y, atol=1e-8)
        np.testing.assert_allclose(r["breath"]["depth"], s["breath"]["depth"])


def test_context_and_preservation():
    a = build()
    q = NS(step=-4, elapsed=0.37, touch=0.9)
    (old, _), _ = a.base.render(1, q)
    (new, _), r = a.render(1, q, 0.25)
    assert np.array_equal(old[:180], new[:180])
    assert np.array_equal(old, a.base.render(1, q)[0][0])
    assert r["breath"]["depth"] != a.render(1, q, 0.0)[1]["breath"]["depth"]
    a.ablation = "neutral"
    assert (
        a.render(1, q, 0.25)[1]["breath"]["depth"]
        == a.render(1, q, 0)[1]["breath"]["depth"]
    )
    np.testing.assert_allclose(inputs(7, 3, 1.4), inputs(-6, 4, 2.4), atol=2e-7)


def test_low_power_and_attack_protection():
    _, r = build().render(2, None)
    t = np.arange(640) * 0.01
    assert not correction(-60 + np.sin(t), t, r).any()
    z = correction(-20 + np.sin(31 * t), t, r)
    assert np.max(abs(z)) <= 1.15
    assert not z[:76].any()


def test_profile_shrinks_unsupported_directions():
    x = np.array([inputs(0, 0.5, 0.03)] * 6)
    db = np.sin(np.arange(46) * 0.34)
    y = np.array([measure(db + c) for c in range(6)])
    _, mid, beta = adapt(x, y, PRIOR)
    np.testing.assert_allclose(mid, measure(db))
    np.testing.assert_allclose(beta, PRIOR)
