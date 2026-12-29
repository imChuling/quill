from types import SimpleNamespace as NS
import numpy as np
import pytest

from desktop import structure80 as s
from desktop import material79
from desktop.position79 import features


def training():
    return [
        (features(j, 0.42, 0.04), np.sin(s.AGE * 4) * j)
        for j in [-3, -2, -1, 0, 1, 2, 3]
    ]


def test_direction_and_order():
    model = s.fit(training())
    x = features(3, 0.42, 0.04)
    z = s.predict(model, x, "sustain", "on")
    assert z[3] > 0 and z[-1] < 0
    assert np.array_equal(
        np.sort(z), np.sort(s.predict(model, x, "sustain", "permute"))
    )
    assert np.allclose(s.predict(model, x, "sustain", "mean"), 0)
    assert np.all(np.diff(s.predict(model, x, "pulsed", "on")) <= 0)
    assert np.allclose(s.predict(s.fit(training()[::-1]), x, "sustain", "on"), z)


def test_missing_and_impact():
    assert s.fit(training()[:2]) is None and s.learn(NS()) == {}
    for kind in ("impact", None):
        a = NS(local_kind=kind)
        s.prepare(
            a, {"sustain": s.fit(training())}, NS(rate=24.0), NS(), 0.02, 1.0, "on"
        )
        assert not hasattr(a, "structure80")


def test_causal_no_target_key_duration():
    q = NS(step=4, elapsed=0.2)
    g = NS(local_kind="sustain")
    models = {"sustain": s.fit(training())}
    s.prepare(g, models, NS(rate=30), q, 0.01, 0.0, "on")
    assert not hasattr(g, "structure80")
    s.prepare(g, models, NS(rate=30), q, 0.01, 1.0, "on")
    a = g.structure80
    s.prepare(g, models, NS(rate=8), q, 0.01, 1.0, "on")
    assert g.structure80["db"] == a["db"] and g.structure80["rate"] != a["rate"]


@pytest.mark.parametrize("sr", [16000, 44100, 48000])
def test_decay_and_preview(sr):
    t = np.arange(sr * 5) / sr
    y = 0.15 * np.sin(t * 2 * np.pi * 440)
    p = dict(amount=1.0, kind="pulsed", dynamic=True, rate=40.0, db=[0] + [-20] * 10)
    z = s.render(y, sr, p)
    ring = s.render(y, sr, dict(p, rate=7.0))
    assert np.array_equal(z[: sr // 10], y[: sr // 10])
    assert np.max(abs(z)) <= 0.151
    assert np.max(abs(z[-sr:])) < 0.1
    assert np.max(abs(ring - z)) > 0.001
    preview = s.render(y[: int(sr * 0.86)], sr, p)
    assert np.max(abs(preview[: int(sr * 0.64)] - z[: int(sr * 0.64)])) < 1e-5
    assert s.render(y[:100], sr, p).shape == (100,)
    assert np.all(s.render(y * 0, sr, p) == 0)


def test_directional_colour():
    sr = 24000
    t = np.arange(sr * 2) / sr
    a = 2 * np.pi * t * 440
    y = (0.12 + 0.04 * np.sin(8 * t)) * (np.sin(a) + 0.4 * np.sin(4 * a))
    args = (y, sr, 69, (0.25, 0.5, 5), 1.0)
    a = material79.render(*args, 1.2)
    b = material79.render(*args, -1.2)
    assert np.std(a - b) > 0.001
    assert np.isfinite(a).all() and np.isfinite(b).all()
    assert abs(10 * np.log10((a @ a) / (b @ b))) < 0.1
