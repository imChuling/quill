"""Unit checks for independent scoop, slide, and sustain controls."""

from types import SimpleNamespace as Bag
import numpy as np

from desktop.inflection import Inflections, Placement, scoop_curve, span_curve
from desktop.technique_policy import Decision, cue
from desktop.techniques import Slide, MODES
from desktop.slide_context import SlideMap
from desktop.sustain_motion import drift, Sustain, FPS
from ui.bridge_session import clean_session


def test_signed_scoop():
    raw = -72 * np.maximum(1 - np.arange(48) / 13, 0.0)
    y = scoop_curve(raw, 0.42)
    assert -0.1 < y[-1] < 0.1 and -80 < y[0] < -60
    np.testing.assert_allclose(scoop_curve(-raw, 0.42), -y)
    assert scoop_curve(raw * 0.12, 0.42) is None
    assert scoop_curve(raw * 3, 0.42) is None
    assert scoop_curve(np.where(np.arange(48) < 9, -72.0, 0.0), 0.42) is None
    assert scoop_curve(np.full(48, np.nan), 0.42) is None


def test_glide_keeps_shape_and_midi_endpoints():
    s = Slide(0, np.linspace(1.0, 0.0, 46), np.zeros(46), 0.18)
    t = np.minimum(np.arange(48) / 15.0, 1.0)
    early = span_curve(-90 * (1 - t) ** 2, 0.38, s)
    late = span_curve(90 * (1 - t**2), 0.38, s)
    for q in [early, late]:
        assert q.span[0] == 1 and q.span[-1] == 0
        assert np.all(np.diff(q.span) <= 0)
        assert q.detail[0] == q.detail[-1] == 0
        assert abs(q.duration * FPS - (len(q.span) - 1)) < 1e-6
    assert early.duration < late.duration
    assert early.span[10] < late.span[10]


def test_conditional_gate_no_evidence_no_slide():
    t = np.stack([cue(i, 0.35) for i in (3, -3, 3, 1, 2)])
    for use in [False, True]:
        m = Placement(SlideMap(t, np.array([use] * 3 + [False] * 2), np.zeros(12)), t)

        def choose(i, connected=True, dt=0.32):
            return m.select(
                cue(i, dt), np.ones(5), np.arange(5), range(5), connected, dt, i, 0
            )

        assert choose(3, False)[1] is None
        assert choose(3, True, 0.05)[1] is None
        assert choose(0)[1] is None
        if use:
            assert choose(3)[0] > choose(1)[0]
            assert choose(-3)[1] == 1
        else:
            assert choose(3)[1] is None


def test_scoop_resets_and_respects_explicit_wheel():
    x = cue(0, 0.3)
    m = Inflections.__new__(Inflections)
    m.scoops = {0: np.ones(20), 1: np.ones(20)}
    m.tempo = np.array([x[3]] * 2)
    m.repeat = np.array([True, True])
    state = Bag(scoop_credit=0.9)
    d = Decision((0.4, 0.0, 0.0), None, None, None, 0.0, 0.0, 0.0, 0.0, False)
    from dataclasses import replace

    assert m.plan(state, d, x, 0, 0.3, True).scoop is None
    assert state.scoop_credit == 0
    assert m.plan(state, replace(d, manual=True), x, 0, 0.3, False).scoop is None
    assert m.plan(state, d, x, 0, 0.3, False).scoop == 0
    m.scoops.pop(1)
    assert m.plan(state, d, x, 0, 0.3, False).scoop is None


def test_paired_motion_and_legacy_prefix():
    t = np.linspace(0, 1, 48)
    raw = np.stack([np.sin(5 * t) * 12, t * 0.13, t * 0.04, np.zeros(48)])
    p = Bag(
        fine_pitch={},
        bank=Bag(meta=[dict(dur=0.8)], trajectories=[raw]),
        techniques=Bag(waves={}),
        phrase=Bag(order=[0], quiet=set(), lead_in=set()),
        row=0,
    )
    old = Sustain(p)
    new = Sustain(p, coupled=True)
    assert old.bodies[0].shape == (2, round(FPS * 3.8))
    assert new.bodies[0].shape == (3, round(FPS * 6.15))
    np.testing.assert_array_equal(old.bodies[0], new.bodies[0][:2, : old.frames])
    assert 0 < np.ptp(new.bodies[0][2]) <= 12
    a = drift(p, 0, raw)
    raw[0] += 300
    np.testing.assert_allclose(drift(p, 0, raw), a)
    raw[0, 25] += 250
    assert not drift(p, 0, raw).any()
    assert "inflect" in MODES
    assert clean_session({"technique_mode": "inflect"})["technique_mode"] == "inflect"


def test_midi_clock_before_queue(monkeypatch):
    from ui import bridge
    import threading

    ticks = [0.0]
    entered = threading.Event()
    allow = threading.Event()
    seen = []

    class Input:
        _technique_mode = "inflect"

        def note_on(self, *args):
            entered.set()
            allow.wait(2)
            seen.append(bridge._gesture_time(self))

        def note_off(self, *args):
            seen.append(bridge._gesture_time(self))

    device = Input()
    router = bridge._MidiRouter(device)
    monkeypatch.setattr(bridge, "time", Bag(perf_counter=lambda: ticks[0]))
    router.put(Bag(kind="on", note=61, vel=92))
    assert entered.wait(2)
    ticks[0] = 0.26
    router.put(Bag(kind="off", note=61))
    ticks[0] = 0.40
    allow.set()
    router.flush()
    assert seen == [0.0, 0.26] and not router.error_flag
    assert bridge._gesture_time(device) == 0.40
