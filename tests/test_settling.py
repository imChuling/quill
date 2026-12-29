from types import SimpleNamespace as S

import numpy as np
import pytest

from desktop.settling import Settling, apply, cue, evidence_time, observe


def capture(transpose=0, flat=False):
    seq = np.tile([65, 67, 70, 68, 69, 67, 64, 66, 63, 65], 4) + transpose
    f = np.zeros(80 * len(seq))
    notes = []
    for i, k in enumerate(seq):
        t = np.arange(80) * 0.005
        c = np.zeros_like(t) if flat else -np.sign(k - seq[i - 1]) * 30 * np.exp(-t / 0.06)
        f[80 * i : 80 * (i + 1)] = 440 * np.exp2((k - 69 + c / 100) / 12)
        notes.append(dict(t_on=i * 0.4, midi=int(k), dur=0.39))
    return S(reference=S(hz=f, pitch_hop=0.005), meta=notes)


def test_b_only_and_key_invariance():
    m, m2 = [Settling.learn(observe(capture(t))) for t in (0, 8)]
    assert m.count == 36  # three repeated-key boundaries are excluded
    assert m.mix[0] > 0
    assert m.mix == m2.mix
    assert np.allclose(m.weights, m2.weights)
    assert m.predict(cue(2, 0.32, 2))[0] < -8
    assert m.predict(cue(-2, 0.32, 2))[0] > 8
    assert Settling.learn(observe(capture(flat=True))).mix == (0.0, 0.0)


def test_reject_missing():
    a = capture()
    assert observe(None) == []
    assert Settling.learn(observe(a)[:4]) is None
    a.reference.hz[:] = np.nan
    assert observe(a) == []


def test_retrieval_preserves_order_and_time():
    p = S(last_on=71.0, last_off=None)
    ts = np.linspace(71.01, 73.1, 5000)
    u = np.array([evidence_time(p, t) for t in ts])
    assert np.all(np.diff(u) > 0)
    assert np.all(abs(u - 71.42) <= abs(ts - 71.42) + 1.0e-10)
    assert evidence_time(p, 71.42) == 71.42
    assert evidence_time(p, 71.3) > 71.3
    p.last_off = 71.2
    assert evidence_time(p, 71.38) == 71.38


@pytest.mark.parametrize(
    "block", ["manual", "slide", "scoop", "tech_slide", "fast_approach", "impact", "zero"]
)
def test_honor_existing_actions(block):
    m = Settling.learn(observe(capture()))
    p = S(settling=m, key_history=("x", 67, 0.1, None, None))
    g = S(now=0.4, previous=67, local_kind="sustain")
    d = S(slide=None, scoop=None, manual=False)
    ctl = (np.full(1500, 440.0), np.ones(1500), 250)
    if block in ("manual", "slide", "scoop"):
        setattr(d, block, True)
    if block in ("tech_slide", "fast_approach"):
        setattr(g, block, True)
    if block == "impact":
        g.local_kind = "impact"
    assert apply(p, g, ctl, 69, 0 if block == "zero" else 1, d) is ctl


def test_effect_local_and_history_bound():
    p = S(settling=Settling.learn(observe(capture())), key_history=("x", 67, 0.1, None, None))
    g = S(now=0.4, previous=67, local_kind="sustain")
    ctl = (np.full(1500, 440.0), np.ones(1500), 250)
    o = apply(p, g, ctl, 69, 1, S(slide=None))
    assert o[0][7] < 439 and o[1] is ctl[1]
    assert np.array_equal(o[0][42:], ctl[0][42:])
    assert 0 < g.linked["entry_max"] <= 19
    assert p.entry_history == (0.4, 2)
