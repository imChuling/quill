"""Direction of colour, bounded placement and inherited safety checks."""

from types import SimpleNamespace as NS
import numpy as np
from desktop import material79 as t, position79 as b


def test_fallback():
    assert b.learn(NS()) is None
    for a in (None, {}, dict(version=1, slope=float("nan"), detail=0.4, n=10)):
        assert t.profile(a) is None
    q = NS(step=3, elapsed=0.42)
    for kind in ("impact", "pulse"):
        a = NS(local_kind=kind)
        b.prepare(a, None, (0.5, 0.4, 6), q, 0, 1, "on")
        assert not hasattr(a, "entry79") and not hasattr(a, "material79")
    assert b.measure(np.full(8, -87)) is None


def test_conditioned_entry_and_bypass():
    x = np.stack(
        [b.features(j, 0.34, g) for g in [0, 0.18] for j in [-4, -2, 0, 1, 5]] * 3
    )
    stats = b.fit_take(x, 2 * x[:, 0] + 4 * x[:, 3])

    def apply(spec, gap, mode):
        a = NS(local_kind="sustain", flow75=True)
        b.prepare(a, stats, spec, NS(step=3, elapsed=0.34), gap, 1, mode)
        return a

    a = apply(None, 0.18, "on")
    assert a.entry79["goal"] > apply(None, 0, "on").entry79["goal"]
    assert a.entry79 == apply((-0.3, 0.4, 7), 0.18, "on").entry79
    assert not hasattr(apply(None, 1.3, "on"), "entry79")
    assert not hasattr(apply(None, 0.18, "body"), "entry79")
    assert apply(None, 0.18, "neutral").entry79["offset"] == 0
    w = np.full(7056, 0.09, np.float32)
    y = w.copy()
    b.render(y, 44100, a.entry79)
    assert -3.2 <= a.entry79["change"] < 0
    assert np.array_equal(y[4500:], w[4500:]) and np.array_equal(y[:200], w[:200])


def test_response_polarity():
    sr = 44100
    tm = np.arange(sr * 2) / sr
    y = (
        (np.sin(2 * np.pi * 440 * tm) + 0.35 * np.sin(2 * np.pi * 1320 * tm))
        * 0.1
        * (1 + 0.22 * np.sin(2 * np.pi * 3 * tm))
    ).astype(np.float32)
    for direction in [-1, 1]:
        z = t.render(y, sr, 69, (direction, 1.0, 8), 1)
        assert np.all(np.isfinite(z)) and np.array_equal(y[:4200], z[:4200])
        *_, contrast, db = t.bands(z, sr, 69)
        assert np.corrcoef(contrast[25:-12], db[25:-12])[0, 1] * direction > 0.9
        assert abs(np.std(z) / np.std(y) - 1) < 0.01
    assert np.array_equal(t.render(y, sr, 69, (1.0, 1.0, 4), 0), y)
    assert t.render(y, sr, 29, (0.5, 0.5, 9), 1) is y
