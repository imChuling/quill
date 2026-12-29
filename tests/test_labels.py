"""Causal controls and isolation of the opt-in 0.34 layer."""

from types import SimpleNamespace as NS
import threading
import numpy as np
import pytest

from desktop.labels import coupling, choose_label, Vocabulary, shape_edge
from desktop.techniques import Wave, LABEL_MODES, KEY_LABELS
from ui.bridge_session import clean_session
from ui.bridge import _MidiRouter


def test_phase_coupling_only_if_consistent():
    phase = np.arange(300) * 2 * np.pi * 6 / 250
    cents = np.sin(phase) * 20
    db = 0.8 * np.cos(phase)
    a, b = coupling(cents, db, 6)
    assert abs(a) < 0.01 and 0.02 < b < 0.05
    assert coupling(cents, db * 0.0, 6) is None
    assert coupling(cents, db * np.sign(phase - phase.mean()), 6) is None
    assert coupling(cents[:30], db, 6) is None
    assert coupling(cents, db * np.nan, 6) is None


def make_bridge():
    v = Vocabulary.__new__(Vocabulary)
    v.rows = {1: (2.0, 0.4, 0.0), 5: (-2.0, 0.0, 1.0)}
    v.waves = {1: Wave(1, np.zeros(20), np.array([-14.0, 15.0]), 6.0)}
    v.slides = {1: NS(duration=0.10), 5: NS(duration=0.17)}
    v.joins = {5: (3.0, 0.02)}
    p = NS(
        vocabulary=v,
        policy=None,
        last_pitch=65,
        last_on=0.0,
        last_off=None,
        policy_cue=None,
        techniques=NS(),
    )
    return NS(
        _live_player=p,
        _trained=NS(native="a", detail=True, expressive_detail=True),
        _live_ready=True,
        _expressive_keys=True,
        _follow_take=True,
        _technique_mode="label_keys",
        _live_vib=1.0,
        _voice_mode="solo",
    )


def test_label_overrides_wheel_and_respects_evidence():
    b = make_bridge()

    def choose(label, key=67, prev=65):
        return choose_label(b, key, 92, prev, "legato", 0.41, label)[0]

    for label in KEY_LABELS[:-1]:
        d = choose(label)
        assert (d.wave is not None) == (label in ("vibrato", "both"))
        assert (d.slide is not None) == (label == "slide")
        assert (d.join is not None) == (label in ("slide", "legato", "both"))
    assert choose("slide").travel == 0.10
    assert choose("slide", 63).travel == 0.17
    assert choose("slide", 65).slide is None
    assert choose("slide", prev=-1).slide is None
    b._live_player.vocabulary.waves.clear()
    assert choose("vibrato").wave is None
    b._live_player.vocabulary.slides.clear()
    assert choose("slide").slide is None
    b._voice_mode = "poly"
    assert choose_label(b, 67, 92, 65, "legato", 0.41, "both") is None


def test_switches_are_optional_and_release_safe():
    b = make_bridge()
    b._key_lock = threading.Lock()
    b._held = []
    notes = []
    b.note_on = lambda k, *args: notes.append(k)
    b.note_off = lambda k: notes.append(-k)
    router = _MidiRouter(b)
    for i, label in enumerate(KEY_LABELS):
        router._handle(NS(kind="on", note=i, vel=40))
        assert b._key_label == label
        b._technique_mode = "inflect"
        router._handle(NS(kind="off", note=i))
        b._technique_mode = "label_keys"
    assert not notes
    b._technique_mode = "label_plain"
    router._handle(NS(kind="on", note=2, vel=40))
    router._handle(NS(kind="off", note=2))
    assert notes == [2, -2]
    for mode in LABEL_MODES:
        assert clean_session(dict(technique_mode=mode))["technique_mode"] == mode


@pytest.mark.parametrize("detached", [False, True])
def test_edge_is_local(detached):
    goal = np.full(250, -8.0)
    g = NS(boundary=NS(goal=goal), join=0.02)
    p = NS(
        phrase=NS(
            edges={1: (2.0, 0.04, 0.0)},
            recoveries={1: (0.0, np.arange(20) / 100, np.linspace(-2, 0, 20))},
        )
    )
    shape_edge(p, g, NS(slide=None, join=1), (None, None, 250), 1.0, detached)
    assert goal[2] == pytest.approx(-23 if detached else -10)
    assert np.all(goal[32:] == -8.0)


def test_vibrato_opportunity_uses_only_elapsed_evidence(monkeypatch):
    from desktop.technique_policy import Decision
    from desktop import technique_policy

    b = make_bridge()
    p = b._live_player
    v = p.vocabulary
    v.waves[5] = v.waves[1]
    v.held = np.array([[2, 0, 0, 1], [-2, 0, 0, 0]])
    v.survival = 0.5
    assert v.probability(2, 0.42, 80) > 0.5 > v.probability(-2, 0.42, 80)
    d = Decision((0.0, 0.0, 0.0), None, None, None, 0.0, 0.0, 0.0, 0.3, False)
    monkeypatch.setattr(technique_policy, "interpret", lambda *args: (d, None, -1))
    p.policy = object()
    p.held_credit = 0.0
    p.held_opportunity = (0.66, -0.4)
    p.last_off = 0.15
    assert choose_label(b, 67, 80, -1, "pluck", 0.7, "auto")[0].wave == 1
    assert p.held_credit == 0.0
    p.last_off = 0.68
    assert choose_label(b, 67, 80, -1, "pluck", 0.7, "auto")[0].wave is None
    assert p.held_credit < 0.0
    assert choose_label(b, 67, 80, -1, "pluck", 0.7, "vibrato")[0].wave == 1
    assert p.held_opportunity is None
