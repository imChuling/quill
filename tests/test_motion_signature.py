from types import SimpleNamespace as S

import numpy as np
import pytest

from desktop.evolution import Evolution, apply, observe
from desktop.motion_prior import PRIOR
from desktop.motion_signature import Channel, Signature, contours, population


def capture(depth=17.0, rate=5.6, shift=0):
    times = np.arange(0.0, 16.0, 0.005)
    keys = np.array([65, 67, 69, 65, 65, 68, 64, 63]) + shift
    midi = keys[(times / 2.0).astype(int)]
    hz = 440 * np.exp2((midi - 69) / 12 + np.sin(2 * np.pi * rate * times) * depth / 1200)
    return observe(
        S(
            reference=S(hz=hz, pitch_hop=0.005),
            meta=[dict(midi=int(k), t_on=2 * i, dur=1.8) for i, k in enumerate(keys)],
        )
    )


def test_capture_signature():
    a = Signature.fit(capture())
    b = Signature.fit(capture(26.0, 6.4))
    assert a.depth.offset < b.depth.offset and a.rate.offset < b.rate.offset
    assert Signature.fit(capture()[:3]) is None
    assert Signature.fit(capture(0.0)) is None
    assert Signature.fit([]) is None
    np.testing.assert_allclose(a.maps, Signature.fit(capture(shift=9)).maps, atol=1.0e-7)


@pytest.mark.parametrize("index", [0, 1])
def test_shared_offset(index):
    a = capture()
    b = capture(24.0, 6.2)
    for rows in (a, b):
        model = Channel.fit(rows, index, np.array(PRIOR[index]))
        x = rows[3].x
        np.testing.assert_allclose(
            model.matrix("offset")[:, 0] - model.matrix("common")[:, 0], model.offset
        )
        np.testing.assert_allclose(model.estimate(x), Signature.fit(rows).predict(x)[index])
        np.testing.assert_allclose(
            model.estimate(x, "offset"), Signature.fit(rows).predict(x, False)[index]
        )
    np.testing.assert_allclose(
        population([a, b], index), population([a + a, b], index), atol=1.0e-9
    )


@pytest.mark.parametrize("mode", ["label_residual", "label_residual_context"])
def test_causal_guard(mode):
    rows = capture()
    sig = Signature.fit(rows)
    e = Evolution.learn(rows)
    d, r = contours(sig, e, np.ones(6) * 8, mode.endswith("context"))
    assert np.max(abs(d - e.depth)) <= 5.0001 and np.max(abs(r - e.rate)) <= 0.4501

    def render(n, kind="sustain", signature=sig):
        p = S(signature=signature, evolution=e, key_history=None)
        g = S(now=0.1, local_kind=kind)
        ctl = (np.full(n, 440.0), np.ones(n), 250)
        out = apply(p, g, ctl, 69, 1.0, S(slide=True, travel=0.28), use_history=False, style=mode)
        assert out[1] is ctl[1] and np.array_equal(out[0][:88], ctl[0][:88])
        return out[0]

    y = render(450)
    np.testing.assert_allclose(y, render(1500)[:450])
    assert np.ptp(y) > 0 and np.ptp(render(450, "impact")) == 0
    assert np.isfinite(render(450, signature=None)).all()


def test_wide_retains_source_phase():
    rows = capture()
    p = S(signature=Signature.fit(rows), evolution=Evolution.learn(rows), key_history=None)
    g = S(now=0.1, local_kind="sustain", tech_vibrato=(4, 5.0, 75.0))
    hz = 440 * np.exp2(75 * np.sin(2 * np.pi * 5.0 * np.arange(1400) / 250) / 1200.0)
    out = apply(p, g, (hz, hz, 250), 69, 1.0, S(), use_history=False, style="label_residual")
    assert g.linked["evolution_preserve"] and np.corrcoef(out[0], hz)[0, 1] > 0.998
