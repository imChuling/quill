"""Causal energy behaviour from one B. No reference instrument shortcuts."""

from types import SimpleNamespace as S
import numpy as np
import pytest

from desktop.phrase85 import Phrase, response_curve, observe, AGES


def ref(db=0):
    x = np.arange(501) * 0.005
    levels = np.interp(
        x, [0, 0.13, 0.6, 0.87, 1.0, 2.5], [-33, -25, -21, -21, -37, -28]
    )
    return S(levels=levels + db, level_start=0.0, level_hop=0.005)


def model():
    return Phrase(
        [
            (
                s,
                i % 2 == 0,
                np.r_[-d, -d, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 3.0, 3.0, 2.0],
                12.0 if i % 2 == 0 else 1.0,
            )
            for i in range(8)
            for s, d in zip(("entry", "link", "run", "renew"), (10, 3, 1, 8))
        ]
    )


def plan(p, now, dt, gap, kind="sustain", amount=1.0, mode="on"):
    p.last_on = now
    g = S(local_kind=kind, decision82={"elapsed": dt, "joined": gap < 0.03})
    model().plan(p, g, gap, amount, mode)
    return getattr(g, "phrase85", None)


def test_take_relative_and_censored():
    a, b = observe(ref(), 0.0, 1.0)
    z, c = observe(ref(-8), 0.0, 1.0)
    np.testing.assert_allclose(z, a, equal_nan=True)
    assert b == pytest.approx(c) and b > 8 and np.isnan(a[-1]) and a[4] == 0
    assert observe(ref(), 0, 0.15) is None
    assert observe(ref(), -0.05, 0.5) is None
    assert observe(ref(-53), 0, 1.0) is None
    broken = ref()
    broken.levels[26] = np.nan
    assert observe(broken, 0, 1.0) is None


def test_state_and_reset():
    p = S()
    states = [
        plan(p, *u)["state"]
        for u in [
            (0, 0.42, 0.2),
            (0.3, 0.3, 0),
            (0.61, 0.31, 0),
            (1.5, 0.89, 0),
            (1.8, 0.3, 0.17),
            (3.5, 0.5, 0),
        ]
    ]
    assert states == ["entry", "link", "run", "renew", "entry", "entry"]
    assert plan(p, 4, 0.5, 0, kind="impact") is None
    assert plan(p, 4, 0.5, 0, amount=0) is None
    assert plan(p, 4, 0.5, 0, mode="stable85")["curve"] == model().base.tolist()


def test_sparse():
    model85 = Phrase([("run", False, np.zeros(len(AGES)), 0)] * 5)
    g = S(decision82={"elapsed": 0.3}, local_kind="sustain")
    model85.plan(S(), g, 0.0, 1.0)
    assert not hasattr(g, "phrase85")
    assert Phrase.fit(S(bank=S())).count == 0


def test_continuation_matches_attack_and_no_shared_writes():
    g = plan(S(), 0, 0.42, 0.2)
    receiver = S(rate=30, free=False)
    sr = 44100
    curve = response_curve(g, receiver, (0, 0, 12), sr)
    y = np.ones(2 * sr)
    first = y[:7000].copy()
    curve.anchor(first, g)
    curve.apply(y)
    curve.apply(first)
    assert np.array_equal(y[: len(first)], first)
    assert y[-1] == 1 and y[0] == 1 and 0.6 < y.min() < 0.9 and y.max() < 1.18
    assert np.abs(np.diff(y)).max() < 0.002
    tail = np.linspace(1, 0, sr // 4, dtype=np.float32)
    pristine = tail.copy()
    short, long = curve.tails(tail)
    assert np.array_equal(tail, pristine)
    assert short[0] == long[0] == 1 and 0 < long[4500] < short[4500] < tail[4500]
    receiver.free = True
    assert response_curve(g, receiver, (0, 0, 12), sr) is None


def test_flip_context_at_fixed_marginal():
    def source(flip):
        rows = []
        for state, depth in zip(("link", "run"), ([10, 1] if flip else [1, 10])):
            rows.extend(
                [(state, False, np.r_[-depth, np.zeros(len(AGES) - 1)], 0.0)] * 6
            )
        return Phrase(rows)

    a, b = source(False), source(True)
    assert np.array_equal(a.base, b.base)
    assert a.shapes["link"][0] > a.shapes["run"][0]
    assert b.shapes["link"][0] < b.shapes["run"][0]


def test_actual_mixer_clock_selects_long_tail():
    from desktop.trained_keys import _Playing

    sr = 44100
    short = np.ones(1024, dtype=np.float32)
    long = short * 0.45
    data = (np.ones(4096, dtype=np.float32), 512)
    for age, expected in ((8, short), (16, long)):
        voice = _Playing(S(note=64, value=S(data=data, tail=short, long85=long)))
        for _ in range(age):
            assert voice.mix(np.zeros(2048), np.arange(2048), 0.96)
        voice.release_key(sr)
        assert voice.tail is expected
        assert voice.age == age * 2048
        assert voice.pos < 4096


def test_correction_uses_existing_attack():
    receiver = S(rate=30, free=False)
    plan85 = plan(S(), 0, 0.42, 0.2)
    a = response_curve(plan85, receiver, (0.1, 0, 12), 44100)
    b = response_curve(plan85, receiver, (0.1, 0, 12), 44100)
    flat = np.ones(7056)
    dipped = flat.copy()
    dipped[:2205] *= 0.1
    a.anchor(flat, plan85)
    b.anchor(dipped, plan85)
    assert a.db[1] < a.db[4] < b.db[1]
    assert np.array_equal(a.db[4:], b.db[4:])
    assert max(abs(b.db[:4] - b.db[4])) <= 1.861
