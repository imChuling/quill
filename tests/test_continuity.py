from types import SimpleNamespace as S
import numpy as np
import pytest
from desktop.continuity import Tracker, restarts, Continuity
from desktop.linked import Contour


@pytest.mark.parametrize("rate", [0.72, 1.0, 1.35])
def test_track_reset_and_scale(rate):
    notes = np.array([62, 65, 61, 61, 67, 72, 65, 68])
    time = np.cumsum([0, 0.37, 0.48, 0.44, 0.9, 0.61, 0.36, 0.5])
    rows = [dict(midi=k, t_on=t, level_db=-23) for t, k in zip(time, notes)]
    nav = Tracker(rows, list(range(len(rows))))

    def render(shift, limit):
        pitches = notes + shift
        return [
            nav.advance(
                "refined",
                pitches[i] - pitches[max(0, i - 1)],
                rate * (time[i] - time[i - 1]) if i else None,
                86,
                0,
            )
            for i in range(limit)
        ]

    assert render(0, 8) == list(range(8))
    assert render(7, 5) == render(-5, 8)[:5]


def test_reattack_checks_both_flanks():
    t = np.arange(500) * 0.004
    r = S(level_hop=0.004, level_start=0.0, pitch_hop=0.004, hz=np.full(500, 440.0))
    m = {"midi": 69, "dur": 1.95, "t_on": 0}
    r.levels = -20 - 12 * np.exp(-(((t - 0.8) / 0.024) ** 2))
    assert abs(restarts(r, m)[0][0] - 0.8) < 0.01
    r.hz[215:250] = 490
    assert not restarts(r, m)
    r.hz[:] = 440
    for width in (0.15, 0.31):
        r.levels = -20 - 12 * np.exp(-(((t - 0.8) / width) ** 2))
        assert not restarts(r, m)


def fixture():
    obj = Continuity.__new__(Continuity)
    obj.meta = [dict(level_db=-26), dict(level_db=-27)]
    t = np.arange(311) / 250
    x = 9 * np.sin(t * 32)
    obj.contours = {
        i: Contour(i, 2.0 * i, x[:n], x[:n] / 6, x[:n] / 100, 0.0)
        for i, n in enumerate([64, 311])
    }
    obj.parents = {}
    obj.outgoing = {}
    obj.prepare_holds()
    return obj


def test_extend_matching_phase_without_modifying_short_row():
    c = fixture()
    assert len(c.contours[0].level) == 64
    assert len(c.extended[0].level) >= 200
    assert c.continued[0][0] >= 2
    assert 1 not in c.extended
    z = c.extended[0]
    for k in ("level", "cents", "effort"):
        np.testing.assert_array_equal(
            getattr(z, k)[:48], getattr(c.contours[0], k)[:48]
        )
    assert np.max(abs(np.diff(z.cents))) < 2
    c.contours.pop(1)
    c.prepare_holds()
    assert not c.extended


def test_extension_only_for_sustained_and_keeps_slide():
    obj = fixture()

    def render(kind, slide):
        g = S(
            local_kind=kind,
            force_curve=np.zeros(500),
            boundary=S(goal=np.zeros(500)),
            previous=-1,
        )
        decision = S(slide=slide, travel=0.24, scoop=None)
        f = obj.apply(g, (np.full(500, 440.0), None, 250.0), 69, 1, 0, decision)[0]
        return g, f

    g, f = render("sustain", 1)
    assert g.linked["handoff"] == 64 / 250
    assert np.all(f[:70] == 440)
    assert np.std(f[110:200]) > 0.4
    g, f = render("pulsed", None)
    assert "continuation" not in g.linked
    assert np.all(f[110:] == 440)
    g, f = render("impact", None)
    assert not hasattr(g, "linked")
    assert np.all(f == 440)


def test_tail_has_no_discontinuity_or_gain():
    obj = fixture()
    for d in [1, 8, 17, 28]:
        obj.outgoing[0] = d
        g = S(local_kind="sustain", energy_release=np.linspace(1, 0, 85))
        obj.damp(g, 0, 1.0)
        assert g.energy_release[0] == 1 and g.energy_release[-1] < 1e-6
        assert np.max(np.diff(g.energy_release)) <= 1e-10
        assert np.isfinite(g.energy_release).all()
