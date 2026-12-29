"""0.65. Decisions are tested separately from waveform measurements."""

from types import SimpleNamespace as Obj
import numpy as np
import pytest
from desktop.held_actions import Credit, HeldActions, Query, query, transition
from desktop.portable import BoundaryPlan
from neural.perform import FPS as CONTROL_RATE
from ui.bridge_session import clean_session

FPS = int(CONTROL_RATE)


def test_abort_and_reset():
    player = Obj(
        last_on=1.0,
        last_off=1.31,
        last_pitch=66,
        action_credit=Credit(1.0, 0.1, 0.70, 0.2, 0.3, 2),
    )
    q = query(player, 64, 80, 1.88)
    assert q.balance == 0.2 and q.last_wave == -1 and q.step == -2
    player.last_off = None
    assert query(player, 64, 80, 1.88).balance < 0
    assert query(player, 64, 80, 1.88).last_wave == 2
    player.last_off = 1.4
    assert query(player, 64, 80, 3.0).balance == 0
    player.last_on = 1.01
    assert query(player, 64, 80, 2.0).slide == 0


def test_optional_and_legacy():
    assert HeldActions.fit(Obj(captured=False)) is None
    assert HeldActions.fit(Obj(captured=True, vocabulary=None)) is None
    assert "held_actions" not in clean_session({"held_actions": "on"})
    for v in [True, False]:
        assert clean_session({"held_actions": v})["held_actions"] is v


def bank(duration, shift=0):
    t = np.arange(200) * 0.005
    notes = 64 + shift + 2 * (1 - np.clip((t - 0.485) / duration, 0.0, 1.0))
    return Obj(
        reference=Obj(hz=440 * np.exp2((notes - 69) / 12), pitch_hop=0.005),
        meta=[dict(t_on=0.5, midi=64 + shift)],
    )


def test_glide_requires_voiced_continuity_and_transposes():
    m = bank(0.1)
    x = transition(m, 0, -2)
    assert x[0] == pytest.approx(1.0) and x[-1] == pytest.approx(0.0)
    assert (np.diff(x) <= 0).all()
    assert np.allclose(transition(bank(0.1, 12), 0, -2), x)
    assert transition(bank(0.005), 0, -2) is None
    m.reference.hz[105] = np.nan
    assert transition(m, 0, -2) is None


def test_can_only_slide_in_observed_direction():
    h = HeldActions.__new__(HeldActions)
    h.rows = np.array([14])
    h.edges = {0: transition(bank(0.1), 0, -2)}
    h.cues = np.array([[-2.0, 0.0, 0.0]])
    h.sites = np.array([True])
    x = np.full(2 * FPS, 440.0)
    assert h.slide(Query(2, 0, 0, 0.42, 0, 0.3, -1), np.ones(1), 69, x, 1.0) is None
    assert np.all(x == 440.0)
    assert h.slide(Query(-2, 0, 0, 0.42, 0, 0.3, -1), np.ones(1), 69, x, 1.0)[1] == 14
    assert x[0] == pytest.approx(440 * 2 ** (2 / 12)) and np.all(
        x[round(0.2 * FPS) :] == 440.0
    )


def test_held_development_is_causal_and_source_conditional():
    h = HeldActions.__new__(HeldActions)
    h.rows = np.arange(6)
    h.cues = np.array([[-3, 0, 1]] * 3 + [[3, 0, 1]] * 3)
    h.positive = h.rows < 3
    h.risk = np.ones(6, dtype=bool)
    h.rate, h.age = 0.5, 0.4
    h.waves = {
        i: (20 * np.sin(np.arange(FPS * 2) * 6 * 2 * np.pi / FPS), 6, 0.14)
        for i in range(3)
    }

    def run(step, n):
        q = Query(step, 0, 1, 0.42, 0, 0, -1)
        hz = np.full(n, 440.0)
        rate, additional = h.sustain(q, h.weights(q), hz, 69, 1.0)
        return hz, rate, additional

    long, a, entry = run(-3, 2 * FPS)
    short, b, _ = run(-3, FPS)
    assert a == b and a > run(3, FPS)[1]
    assert np.array_equal(short, long[:FPS])
    assert np.all(short[: round(entry[1] * FPS)] == 440.0) and np.ptp(short) > 5
    h.waves.clear()
    assert np.all(run(-3, FPS)[0] == 440.0)


def test_break_cannot_amplify_or_modify_body():
    g = Obj(boundary=Obj(goal=np.zeros(FPS)), held_restrike=True)
    plan = BoundaryPlan(0.95, 28.0, 1.0)
    x = np.full(44100, 0.1)
    gain = plan.realize(x, 44100, 0.012, g, restrike=True)
    assert -22 <= gain < -12
    assert np.max(x) == 0.1 and np.min(x) > 0 and np.all(x[5600:] == 0.1)
