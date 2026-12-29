"""Guard the real-time interface and sparse, automatic action estimates."""

from types import SimpleNamespace as S
import numpy as np
import pytest
from desktop import action_course as ac
from desktop.technique_policy import Decision
from desktop import phase_response as pr
from desktop.evolution import Evolution, Motion, apply


def rows():
    out = []
    for i in range(40):
        sign = 1 if i % 2 else -1
        x = ac.feature(sign * 3, 0.32, ac.EMPTY)
        y = np.zeros(26)
        y[:2] = [sign < 0, sign > 0]
        y[ac.ACTIVE] = float(sign > 0)
        y[ac.DEPTH] = 12 + sign * 8
        y[ac.RATE] = 5.0 + sign * 0.5
        y[-1] = np.nan
        out.append(ac.Example(i, x, y))
    return out


def test_musical_cue_learned_and_censored():
    r = rows()
    m = ac.Course.fit(r)
    assert m.counts[-1] == 0 and ac.Course.fit(r[:5]) is None
    a, b = m.predict(r[0].x), m.predict(r[1].x)
    assert a[0] > b[0] + 0.6 and b[1] > a[1] + 0.6 and b[2] > a[2] + 0.6
    assert b[10] - a[10] > 10 and b[18] - a[18] > 0.6
    assert np.isfinite(a).all()
    with pytest.raises(ValueError):
        pr._axes(800, 250)[2][0, 0] = 1


def test_slides_require_evidence_and_live_connection():
    model = ac.Course.fit(rows())
    v = S(slides={0: S(duration=0.12)}, joins={}, rows={i: (-3.0, -0.2, 0.0) for i in range(40)})
    p = S(last_on=12.0, last_off=None, last_pitch=67, vocabulary=v)
    d = Decision((0, 0, 0), None, None, None, 0, 0, 0, 0, False)
    assert model.plan(p, d, 67, 64, 12.32).slide is None
    v.slides.update({i: S(duration=0.12) for i in range(2, 40, 2)})
    assert model.plan(p, d, -1, 64, 12.32).slide is None
    assert model.plan(p, d, 67, 70, 12.32).slide is None
    assert model.plan(p, d, 67, 64, 12.32).slide in v.slides
    p.last_off = 12.03
    assert model.plan(p, d, 67, 64, 12.32).slide is None


def test_held_prefix_and_phase():
    rows0 = rows()
    c = ac.Course.fit(rows0)
    m = Evolution.learn(
        [
            Motion(i, 65.0, np.zeros(6), r.y[ac.DEPTH], np.full(8, 5.0), np.zeros(8, complex))
            for i, r in enumerate(rows0)
        ]
    )

    def run(n, side, wave=None):
        p = S(course=c, course_prediction=c.predict(rows0[side].x), key_history=None, evolution=m)
        g = S(local_kind="sustain", now=10.0)
        hz = 440 * np.exp2(np.sin(np.arange(n) * 2 * np.pi * 5 / 250) * (16 if wave else 0) / 1200)
        d = S(slide=3, travel=0.24, wave=wave)
        out = apply(p, g, (hz, np.ones(n), 250), 69, 1.0, d, style=ac.MODE, use_history=False)[0]
        np.testing.assert_array_equal(hz[:79], out[:79])
        if wave:
            assert np.corrcoef(hz, out)[0, 1] > 0.98
        return out

    np.testing.assert_allclose(run(450, 1), run(1650, 1)[:450])
    assert np.std(run(700, 1)) > 2 * np.std(run(700, 0))
    run(720, 1, 2)


@pytest.mark.parametrize("joined", [False, True])
@pytest.mark.parametrize("n,fps", [(1750, 250), (451, 250), (552, 100), (720, 440)])
def test_exact_response_cache(n, fps, joined):
    t = np.arange(max(2, round(n * pr.FPS / fps))) / pr.FPS
    for i in (1, 2):
        a = np.random.default_rng(i).normal(size=n)
        x = pr.drivers(
            t,
            np.interp(t, np.arange(n) / fps, pr.gaussian_filter1d(a, 0.016 * fps, mode="nearest")),
        )
        if joined:
            x[:, 0] *= 0.42
            x[:, 2:] *= np.clip((t[:, None] - 0.035) / 0.09, 0.0, 1.0)
        np.testing.assert_array_equal(pr._controls(a, fps, joined), x)
