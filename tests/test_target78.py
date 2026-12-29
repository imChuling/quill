"""Receiver invariants, legacy fallback and agreement between score and player."""

import numpy as np
import torch
from types import SimpleNamespace as NS
from desktop.target78 import (
    Response,
    prepare,
    realize,
    shape,
    inputs,
    design,
    predict,
    target_table,
)
from desktop.flow75 import Plan
from desktop.support74 import State
from ui.bridge_session import clean_session


def test_response_missing_and_session():
    assert "target_response" not in clean_session({"target_response": 1})
    assert clean_session({"target_response": True})["target_response"]
    assert target_table({}) is None
    assert (
        target_table(
            dict(
                acoustics={"beta": [[float("nan")] * 18], "trust": np.ones((89, 18))},
                capture_spectrum=True,
            )
        )
        is None
    )
    g = NS()
    prepare(g, None, None, 64, None, 0, "on")
    assert not hasattr(g, "target78")


def test_changed_partials_preserve_zero_and_attack():
    a = torch.ones(1, 480, 18)
    a[:, :, 5] = 0
    initial = a.clone()
    z = np.sin(np.arange(480) * 0.05)

    def run(p, amount):
        return shape(a, Response(z, p, np.ones(18), amount))

    slope = np.linspace(-0.6, 0.6, 18)
    out = run(slope, 1.0)
    assert torch.equal(a, initial) and torch.equal(out[:, :50], a[:, :50])
    assert not out[:, :, 5].count_nonzero()
    assert torch.isfinite(out).all() and torch.equal(run(slope, 0.0), a)
    assert not torch.equal(run(-slope, 1.0), out)
    assert np.corrcoef(z[75:], out[0, 75:, -1].numpy())[0, 1] > 0.97


def test_same_behavior_separate_response():
    db = np.sin(np.arange(700) * 0.04)
    model = NS(
        stats=(np.zeros(5), np.array([-1.5, 0, -0.58]), np.ones((5, 3)) * 0.05),
        steady=1.0,
    )
    q = NS(step=3, elapsed=0.55)

    def apply(table, mode):
        g = NS(
            flow75=Plan(db, db * 0, 1, (), {"breath": {}}),
            support74=State(db, db, 30, False, 2, 0.1),
        )
        prepare(g, model, table, 60, q, 0.08, mode)
        return g

    a = apply((np.ones(18), np.ones((89, 18))), "on")
    b = apply(None, "on")
    assert a.target78["spectral"] and not b.target78["spectral"]
    assert a.target78["slow"] == b.target78["slow"]
    assert apply(None, "neutral").target78["slow"] != b.target78["slow"]
    x = inputs(q.step, q.elapsed, 0.08)
    for i in range(5):
        np.testing.assert_allclose(
            a.target78["slow"][i], np.exp(predict(model.stats, x, i)[1])
        )
        np.testing.assert_allclose(
            a.target78["fast"][i], np.exp(design(model.stats, x, i)[0][0])
        )
    t = np.arange(550) * 0.01
    assert not realize(t * 0 - 61, t, b.target78).any()
    delta = realize(-20 + 2 * np.sin(t * 34), t, b.target78)
    assert not delta[:49].any() and abs(delta).max() <= 1.65
