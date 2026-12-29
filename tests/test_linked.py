from types import SimpleNamespace as S
import numpy as np
import pytest
from desktop.linked import Navigator, Linked, extract, sustained_support
from desktop.labels import choose_label
from desktop.technique_policy import Decision


def line(seq):
    rows = [dict(t_on=i * 0.58, midi=p, level_db=-18) for i, p in enumerate(seq)]
    return Navigator(rows, list(range(len(seq))))


def test_tracking_transposed_repeated_intervals_and_reset():
    seq = [60, 62, 65, 60, 63, 65, 60, 64, 67]

    def follow(scale):
        matcher = line(seq)
        return [
            matcher.advance(
                "label_track",
                0 if i == 0 else seq[i] - seq[i - 1],
                None if i == 0 else scale * 0.58,
                80,
            )
            for i in range(len(seq))
        ]

    assert follow(1.0)[2:] == list(range(2, len(seq)))
    assert follow(1.09)[2:] == follow(1.0)[2:]
    matcher = line(seq)
    assert [matcher.advance("label_order", 0, t, 80) for t in [None, 0.1, 0.3, None]] == [
        0,
        1,
        2,
        0,
    ]


def event(gain=0, shape=None):
    t = np.arange(0, 2, 0.004)
    cents = 18 * np.sin(2 * np.pi * 5 * t)
    hz = 440 * np.exp2(np.round(cents / 10) * 10 / 1200)
    db = gain - 23 + 1.1 * np.cos(2 * np.pi * 5 * t) - 3 * np.sin(2 * np.pi * t)
    if shape is not None:
        db = shape(t)
    ref = S(pitch_hop=0.004, level_hop=0.004, level_start=0, levels=db, hz=hz)
    return extract(ref, 2, dict(t_on=0.0, midi=69), 1.9, cents[:375])


def test_detail_clock_and_gain():
    a = event()
    b = event(11)
    np.testing.assert_allclose(a.level, b.level, atol=1e-6)
    assert np.max(abs(a.cents)) <= 35 and 1.48 < a.fine_end <= 1.5
    assert np.ptp(a.cents[20:340]) > 35
    assert np.max(abs(np.diff(a.cents))) < 5
    assert np.max(abs(a.effort)) <= 0.30


def test_interruption_and_beating():
    a = event(shape=lambda t: -30 - 19 * ((t > 0.50) & (t < 0.70)))
    assert len(a.level) < 0.7 * 250
    assert event(shape=lambda t: -30 + 6 * np.cos(2 * np.pi * 4 * t)) is None


def test_recovery_requires_multiple_voiced_plateaux():
    level = np.zeros(250)
    held = S(level=level)
    hit = S(level=-20 * np.arange(len(level)) / 250)
    assert not sustained_support([held] * 3)
    assert not sustained_support([hit] * 5)
    assert sustained_support([held] * 4 + [hit])


def test_linked_pitch_is_relative_and_causal():
    obj = Linked()
    obj.contours = {2: event()}

    def run(n, key):
        g = S(
            force_curve=np.zeros(n), local_kind="sustain", boundary=S(goal=np.zeros(n)), previous=-1
        )
        hz = 440 * 2 ** ((key - 69) / 12)
        ctl = (np.full(n, hz), None, 250.0)
        d = S(slide=None, scoop=None)
        f = obj.apply(g, ctl, key, 1.0, 2, d)[0]
        return 1200 * np.log2(f / hz), g.boundary.goal

    a, b = run(520, 63)
    u, v = run(1050, 73)
    np.testing.assert_allclose(a, u[:520], atol=1e-6)
    np.testing.assert_allclose(b, v[:520], atol=1e-6)
    assert np.max(abs(a)) <= 35 and np.ptp(a) > 30
    assert np.ptp(v[600:]) == 0


@pytest.mark.parametrize(
    "request_label,wheel,expected",
    [
        ("plain", None, False),
        ("slide", None, False),
        (None, 0.0, False),
        (None, 1.0, False),
        (None, None, True),
    ],
)
def test_manual_priority(monkeypatch, request_label, wheel, expected):
    from desktop import labels

    decision = Decision((0, 0, 0), None, None, None, 0, 0, 0, 0, False)
    monkeypatch.setattr(labels, "_choose_label", lambda *a: (decision, None, -1))
    p = S(
        last_on=None,
        last_off=None,
        linked=S(recovery=None, choose=lambda *a: 5),
        local_drive=S(select=lambda *a: "sustain"),
    )
    b = S(_technique_mode="label_track", _live_player=p, _live_vib=wheel)
    result = choose_label(b, 62, 89, -1, "pluck", 0.0, request_label)[0]
    assert (result.linked_row == 5) == expected


def test_damping_only_on_actual_release():
    obj = Linked()
    obj.outgoing = {0: 3.0, 1: 22.0}

    def run(row, kind="sustain", strength=1.0):
        g = S(energy_release=np.linspace(1, 0, 25), local_kind=kind)
        obj.damp(g, row, strength)
        return g.energy_release

    a, b = run(0), run(1)
    for x in (a, b):
        assert x[0] == 1 and x[-1] == 0
        assert np.max(np.diff(x)) <= 1e-9
    assert b[12] < a[12]
    for x in (run(9), run(1, "impact"), run(1, strength=0)):
        np.testing.assert_array_equal(x, np.linspace(1, 0, 25))
