from types import SimpleNamespace as NS
import numpy as np
from desktop import movement76 as c, flow75 as f
from ui.bridge_session import clean_session


def make(n=6, transpose=0, shift=0):
    t = f.clock(n * 250)
    r = NS(
        levels=-20.0 + shift + (np.floor(t) + 1) * 0.26 * np.sin(2 * np.pi * 4.7 * t),
        level_start=0.0,
        level_hop=0.004,
        hz=440.0 * 2 ** ((6 * np.sin(2 * np.pi * 4.7 * t) + 100 * transpose) / 1200),
        pitch_hop=0.004,
    )
    bank = NS(
        reference=r,
        meta=[
            dict(
                t_on=i,
                dur=1.0,
                level_db=-15 + i + shift,
                midi=60 + i * (-1) ** i + transpose,
            )
            for i in range(n)
        ],
    )
    m = f.Motion(bank, NS(cycle=None, rows=range(n), rate=30.0))
    return m, c.Continuations(bank, m)


def test_no_training_or_session_evidence():
    assert make(2)[1].render(0, None) is None
    assert "context_response" not in clean_session({})
    assert "context_response" not in clean_session({"context_response": 1})
    assert clean_session({"context_response": True})["context_response"]


def test_context_starts_after_observations():
    m, b = make()
    previous = m.paths[0][0].copy()
    pos = NS(step=7, elapsed=0.2, touch=1)
    neg = NS(step=-5, elapsed=0.7, touch=-1)
    (x, used), d = b.render(0, pos)
    (y, _), e = b.render(0, neg)
    assert used[0] == 0 and used[1] != 0
    assert np.array_equal(x[: b.links[0].start], previous[: b.links[0].start])
    assert np.array_equal(x[: b.links[0].start], y[: b.links[0].start])
    assert d["predicted"] != e["predicted"] and np.linalg.norm(x - y) > 1
    assert np.array_equal(b.render(0, pos)[0][0], x)
    assert np.array_equal(previous, m.paths[0][0])


def test_context_no_pitch_or_level_identity():
    a = make()[1]
    b = make(transpose=7, shift=4)[1]
    for i in a.links:
        assert np.allclose(a.render(i, None)[0][0], b.render(i, None)[0][0], atol=1e-8)


def test_batch_and_scalar():
    z = np.sin(np.arange(100) / 8)
    t = np.array([0.6, 0.8, 1.2, 1.6, 2.0])
    u = c.predict(c.features(z, 0.6, 5, 0.3), -3, 0.22, t)
    target = [np.exp(c.features(z, age, -3, 0.22) @ c.BETA) for age in t]
    assert np.allclose(u, np.clip(target, 0.04, 3))
    assert np.isfinite(c.features(np.zeros(100), 0.8, 0, 0.1)).all()


def test_context_ablations():
    _, b = make()
    b.ablation = "neutral"
    x, _ = b.render(1, None)
    y, _ = b.render(1, NS(step=9, touch=1.0, elapsed=0.2))
    assert np.array_equal(x[0], y[0])
    b.ablation = "persist"
    _, report = b.render(1, None)
    assert report["late"] == report["predicted"] == report["observed"]


def test_silent_and_early_limits():
    t = np.arange(601) * 0.01
    info = dict(join_s=0.8, predicted=1.0, late=0.4)
    assert not c.residual(np.zeros(len(t)) - 100, t, info).any()
    out = c.residual(np.sin(t * 31) * 7 - 20, t, info)
    assert not out[:80].any()
    assert np.max(abs(out)) <= 1.35
