"""Unit tests for the pure functions in ui/bridge.

Only tests deterministic logic that needs no sound card/PESTO: articulation decision semantics, recording pairing (art kept),
export (MIDI round trip/event compilation), volume balancing. Constructing QuillBridge() opens no stream, so it is safe.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ui"))

from bridge import QuillBridge, _RecQueue  # noqa: E402

from runtime.engine import Event  # noqa: E402


@pytest.fixture(scope="module")
def bridge():
    return QuillBridge()


# ---------- Real-time articulation decision: semantics must match runtime/gesture.py ---------- #
def test_classify_pluck_legato_slide(bridge):
    b = bridge
    b._held, b._onsets = [], []
    art, frm = b._classify(60)
    assert art == "pluck" and frm == -1
    b._held = [60]  # holding 60
    b._onsets = []
    art, frm = b._classify(62)  # +2 semitones ≤ legato_max_st
    assert art == "legato" and frm == 60
    b._onsets = []
    art, frm = b._classify(67)  # +7 semitones > legato_max_st
    assert art == "slide" and frm == 60
    b._held, b._onsets = [], []


def test_classify_strum_window(bridge):
    b = bridge
    b._held, b._onsets = [], []
    arts = [b._classify(60 + i)[0] for i in range(3)]  # tight triplet (far faster than 80ms)
    assert arts[2] == "strum"
    b._held, b._onsets = [], []


def test_velocity_to_slide_speed(bridge):
    """Velocity -> slide speed: higher velocity slides faster (shorter duration). Single source of parameters = GestureInterpreter."""
    gi = bridge._gi
    assert gi._slide_dur(120) < gi._slide_dur(30)


# ---------- Recording pairing: articulation must survive recording ---------- #
def test_pair_keeps_articulation():
    log = [
        (0.00, Event("on", 60, 95, 0.0, -1)),
        (0.50, Event("legato", 62, 90, 0.04, 60)),
        (0.55, Event("off", 60, 0, 0.0, -1)),
        (1.00, Event("slide", 69, 105, 0.08, 62)),
        (1.05, Event("off", 62, 0, 0.0, -1)),
        (1.60, Event("off", 69, 0, 0.0, -1)),
    ]
    notes = QuillBridge._pair(log, 1.60)
    arts = {n["midi"]: n["art"] for n in notes}
    assert arts == {60: "pluck", 62: "legato", 69: "slide"}
    assert all(n["len"] > 0 for n in notes)


def test_recqueue_stop_clears_log():
    q = _RecQueue()
    q.arm()
    q.put(Event("on", 60, 100, 0.0, -1))
    out, elapsed = q.snapshot(stop=True)
    assert len(out) == 1 and len(q.log) == 0  # data handed out, internal state cleared
    assert elapsed >= out[0][0]


def test_record_live_behavior_handoffs_and_held_note(monkeypatch):
    from types import SimpleNamespace

    import bridge as bridge_mod

    b = QuillBridge()
    now = 0.0
    monkeypatch.setattr(bridge_mod, "time", SimpleNamespace(perf_counter=lambda: now))
    # Only trajectory generation is stubbed. Exercise the normal keyboard and recording paths.
    ctl = (np.ones(8), np.ones(8), 250.0)
    monkeypatch.setattr(b, "_live_ctl", lambda *args, **kwargs: ctl)
    b._live_behavior, b._live_ready = "violin", True
    b._live_on_t, b._live_dur = {}, 0.8
    b.record_start()
    b.note_on(60, 91)
    now = 0.4
    b.note_on(62, 87)
    now = 0.5
    b.note_off(60)
    now = 1.0
    b.note_on(69, 93)
    now = 1.1
    b.note_off(62)
    now = 1.5
    b.note_off(69)
    b.vibrato(0.5)
    now = 1.6
    b.note_on(65, 90)
    now = 1.8
    b.note_on(67, 88)
    now = 2.0
    expected = [
        {"midi": 60, "start": 0.0, "len": 0.4, "vel": 91, "art": "pluck"},
        {"midi": 62, "start": 0.4, "len": 0.6, "vel": 87, "art": "legato"},
        {"midi": 69, "start": 1.0, "len": 0.5, "vel": 93, "art": "slide"},
        {"midi": 65, "start": 1.6, "len": 0.2, "vel": 90, "art": "vibrato"},
        {"midi": 67, "start": 1.8, "len": 0.2, "vel": 88, "art": "vibrato", "legato": True},
    ]
    assert b.record_poll()["notes"] == expected
    assert b.record_stop() == expected
    assert b._q.get_nowait().value is ctl  # the audio engine still receives its arrays


def test_recorded_legato_vibrato_survives_save_and_replay():
    from unittest.mock import Mock

    from neural.neural_take import NeuralTake, apply_timing
    from ui.bridge_session import clean_session

    b = QuillBridge()
    log = [
        (0.0, Event("ctl", 60, 90, "pluck", -1)),
        (0.4, Event("ctl_legato", 62, 90, "vibrato", 60)),
        (0.8, Event("ctl_legato", 64, 90, "legato", 62)),
        (1.2, Event("off", 64, 0, 0.0, -1)),
    ]
    notes = b._pair(log, 1.2)
    restored = clean_session({"piano": {"notes": notes}})["piano"]["notes"]
    assert restored == notes
    assert restored[1]["art"] == "vibrato" and restored[1]["legato"] is True
    timing = Mock()
    timing.predict_timing.return_value = (0.25, 1.0)
    phrases = NeuralTake._phrases(apply_timing(restored, timing))
    assert len(phrases) == 1 and phrases[0][1]["art"] == 1
    events = sorted(b._take_events(restored), key=lambda event: event[0])
    assert [event[1] for event in events] == ["on", "legato", "note_vibrato", "legato", "note_vibrato", "off"]
    for _, *fields in events:
        ev = Event(*fields)
        b.engine._apply_event(ev)
        if ev.kind == "on":
            source = b.engine._note2voice[60]
        if ev.kind == "legato":
            assert b.engine._note2voice[ev.note] is source
        if ev.kind == "note_vibrato":
            assert source._vib_depth == (b.engine.vib_max_cents if ev.note == 62 else 0)
    assert not b.engine._note2voice


# ---------- Export: MIDI round trip / event compilation semantics ---------- #
NOTES = [
    {"midi": 60, "start": 0.0, "len": 0.5, "vel": 100, "art": "pluck"},
    {"midi": 62, "start": 0.45, "len": 0.5, "vel": 90, "art": "legato"},
    {"midi": 69, "start": 0.9, "len": 0.8, "vel": 105, "art": "slide"},
]


def test_take_events_articulation(bridge):
    evs = bridge._take_events(NOTES)
    kinds = [e[1] for e in evs if e[1] != "off"]
    assert kinds == ["on", "legato", "slide"]
    slide = [e for e in evs if e[1] == "slide"][0]
    assert slide[5] == 62  # prev = the previous note in time order


@pytest.mark.parametrize("art", ["legato", "slide"])
def test_touching_recorded_notes_transfer_the_sounding_voice(art):
    b = QuillBridge()
    notes = [
        {"midi": 60, "start": 0.0, "len": 0.4},
        {"midi": 67, "start": 0.4, "len": 0.6, "art": art},
    ]
    events = sorted(b._take_events(notes), key=lambda event: event[0])
    for t, *fields in events:
        b.engine._apply_event(Event(*fields))
        if t == 0:
            source = b.engine._note2voice[60]
        if fields[0] == art:
            assert b.engine._note2voice[67] is source
    assert not b.engine._note2voice


def test_slide_before_delayed_strum_releases_all_voices():
    b = QuillBridge()
    notes = [{"midi": m, "start": 0, "len": 0.5, "art": "strum"} for m in (60, 64, 67)]
    notes.append({"midi": 69, "start": 0.005, "len": 0.2, "art": "slide"})
    for _, *fields in sorted(b._take_events(notes), key=lambda event: event[0]):
        b.engine._apply_event(Event(*fields))
    assert not b.engine._note2voice


@pytest.mark.parametrize("art", ["legato", "pluck"])
def test_overlapping_same_pitch_sounds_until_latest_release_then_silence(art):
    b = QuillBridge()
    notes = [{"midi": 60, "start": 0, "len": 0.6, "art": "pluck"},
             {"midi": 60, "start": 0.4, "len": 0.6, "art": art}]
    events = b._take_events(notes)
    assert [e[0] for e in events if e[1] == "off"] == ([1.0] if art == "legato" else [0.4, 1.0])
    audio = b.engine.render_offline(events, 2.0)
    sr = b.engine.sr
    assert np.max(np.abs(audio[int(0.8 * sr):int(0.9 * sr)])) > 0.01
    assert np.max(np.abs(audio[-sr // 10:])) < 1e-6
    assert not any(v.active for v in b.engine.pool)


def test_live_retrigger_and_glide_onto_an_occupied_pitch_release_every_voice():
    b = QuillBridge()
    events = [
        (0.0, "on", 60, 100), (0.1, "on", 60, 96), (0.2, "on", 62, 88),
        (0.3, "legato", 60, 92, 0.04, 62), (0.6, "off", 60),
    ]
    audio = b.engine.render_offline(events, 2.0)
    assert np.max(np.abs(audio[:b.engine.sr // 2])) > 0.01
    assert np.max(np.abs(audio[-b.engine.sr // 10:])) < 1e-6
    assert not any(v.active for v in b.engine.pool)


@pytest.mark.parametrize(("start", "expected"), [(0.2679, "slide"), (0.27, "on")])
def test_legacy_grid_rounding_preserves_handoff_but_respects_rests(start, expected):
    b = QuillBridge()
    notes = [{"midi": 60, "start": 0.1339, "len": 0.1339},
             {"midi": 67, "start": start, "len": 0.1339, "art": "slide"}]
    events = b._take_events(notes)
    assert [event[1] for event in events if event[0] == start] == [expected]


def test_export_midi_roundtrip(bridge, tmp_path):
    import mido

    p = tmp_path / "t.mid"
    r = bridge.export_take(NOTES, bpm=120, fmt="midi", path=str(p))
    assert r["ok"]
    mid = mido.MidiFile(str(p))
    ons = [m for tr in mid.tracks for m in tr if m.type == "note_on" and m.velocity > 0]
    assert [m.note for m in ons] == [60, 62, 69]
    tempos = [m for tr in mid.tracks for m in tr if m.type == "set_tempo"]
    assert round(mido.tempo2bpm(tempos[0].tempo)) == 120


def test_export_empty_rejected(bridge, tmp_path):
    r = bridge.export_take([], fmt="midi", path=str(tmp_path / "x.mid"))
    assert not r["ok"]


# ---------- Volume balancing: captured loudness brought to the reference ---------- #
def test_balance_normalizes_energy(bridge):
    import copy

    inst = copy.copy(bridge.engine.instrument)
    inst.H_steady = (np.asarray(inst.H_steady, np.float64) * 3.7).astype(np.float32)  # pretend it was recorded very loud
    bridge._balance(inst)
    e = float(np.sqrt((np.asarray(inst.H_steady, np.float64) ** 2).sum()))
    assert abs(e - bridge._ref_energy) / bridge._ref_energy < 1e-3
