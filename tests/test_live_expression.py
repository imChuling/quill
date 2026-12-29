"""Keyboard response checks without a sound card or any private recordings."""

import queue
from types import SimpleNamespace

import mido
import numpy as np
import pytest

from desktop.live_behavior import LiveBehavior, connection_depths
from neural.neural_take import ConditionedNN
from runtime.midi_in import MidiInput
from ui import bridge
from ui.bridge_session import clean_session


def make_bank():
    x = np.linspace(0, 1, 48)
    curves = np.zeros((4, 4, 48), np.float32)
    for i in range(4):
        curves[i, 0] = 6 * np.sin(2 * np.pi * x)
        curves[i, 1] = (i + 1) * 0.1 * np.cos(2 * np.pi * x)
        curves[i, 2] = 0.3 * np.cos(3 * np.pi * x)
        curves[i, 3] = 0.15 * np.sin(np.pi * x)
    entries = [[69, 0.3, 0.0, 0.0, 0, 0, 0] for _ in curves]
    meta = [dict(track="piece", note_idx=i) for i in range(4)]
    return ConditionedNN(entries, curves, meta=meta)


def player():
    obj = LiveBehavior(make_bank(), "sustain", "custom")
    obj.depth[:, 0] = [1, 6, 15, 26]
    return obj


def test_side_table_uses_source_identity(tmp_path):
    np.savez(
        tmp_path / "urmp_vn_connections.npz",
        track=["piece", "piece", "discard"],
        note_idx=[3, 0, 1],
        dip_in=[22.0, 4.0, 20.0],
        dip_out=[2.0, 16.0, 30.0],
    )
    depth = connection_depths(make_bank(), "violin", tmp_path)
    np.testing.assert_allclose(depth[[0, 3]], [[4, 16], [22, 2]])


def test_join_retrieval_uses_observed_gap():
    obj = player()
    obj.select(69, 0, False, 0)
    assert obj.select(69, 0, True, 0.3)[0] == 0
    obj.reset()
    obj.select(69, 0, False, 0)
    obj.release(69, 0.25)
    assert obj.select(69, 0, False, 0.4)[0] == 3
    obj.reset()
    obj.select(69, 0, False, 0)
    obj.release(69, 0.05)
    assert obj.select(69, 0, False, 0.085)[1] < 0.17
    assert obj.select(69, 0, False, 4.0)[1] == pytest.approx(0.3)


def test_repeated_notes_select_alternatives():
    obj = player()
    obj.depth[:] = 5
    selections = [obj.select(69, 0, False, i * 0.15)[0] for i in range(4)]
    assert len(set(selections)) > 1


def test_short_history_does_not_stretch_a_short_vibrato_fragment():
    lengths = [(0.12, 0), (0.12, 1), (0.15, 1), (0.92, 1)]
    entries = [[69, length, 0, 0, 0, 0, art] for length, art in lengths]
    curves = np.zeros((4, 4, 48), np.float32)
    curves[3, 0] = 20 * np.sin(2 * np.pi * 6 * np.linspace(0, 0.92, 48))
    bank = ConditionedNN(entries, curves)
    assert bank.enable_auto_vibrato() == 1
    obj = LiveBehavior(bank, "sustain", "recording")
    assert obj.row is None and not obj.recent and bank.last_idx is None
    assert obj.select(69, 0, False, 0)[0] == 0
    obj.release(69, 0.075)
    assert obj.controls(69, 90, "pluck", -1, 1, 1.0, 0.15)[5] is not None
    assert obj.row == 3 and obj.length < 0.2
    assert obj.select(69, 0, False, 0.35)[0] == 0
    # The rare-vibrato path must keep its original mixed pool.
    bank.vibrato_rare = True
    rare = LiveBehavior(bank, "sustain", "recording")
    assert rare.sustained_vibrato is None
    assert rare.select(69, 1, False, 0)[0] == 0


@pytest.fixture
def keys(monkeypatch):
    b = bridge.QuillBridge()
    bank = make_bank()
    monkeypatch.setattr(
        b, "_neural", lambda: SimpleNamespace(resolve_behavior=lambda name: (bank, "sustain"))
    )
    b.set_expressive_keys(True)
    assert b.set_live_behavior("custom", wait=True)["ok"]
    return b


def test_sustain_and_legato_velocity(keys):
    b = keys
    b.note_on(69, 55)
    first = b._q.get_nowait()
    assert first.kind == "ctl" and len(first.value) == 7
    f, amp, rate, tilt, noise, _, shape = first.value
    assert len(f) == len(amp) == len(tilt) == len(noise)
    assert np.ptp(tilt) > 0 and np.ptp(noise) > 0
    b.engine._apply_event(first)
    v = b.engine._note2voice[69]
    assert np.ptp([v._ctl_at(int(t * v.sr))[1] for t in np.arange(2.0, 2.5, 0.01)]) > 0.02
    v.samples_since_on = round(v.sr * 0.2)
    before = v._ctl_at(v.samples_since_on)[1] * v.vel_loud
    b.note_on(71, 110)
    joined = b._q.get_nowait()
    assert joined.kind == "ctl_legato"
    b.engine._apply_event(joined)
    assert b.engine._note2voice[71] is v
    assert v._ctl_at(v.samples_since_on)[1] * v.vel_loud == pytest.approx(before)
    assert v.vel_loud == pytest.approx((110 / 127) ** b.engine.vel_cfg["loud_exp"])
    assert v._ctl_at(v.samples_since_on + int(v.sr * 0.03))[0] > 470


def test_fast_midi_repeats_and_pedal(keys, monkeypatch):
    b = keys
    midi = MidiInput()
    midi.queue = bridge._MidiRouter(b)
    clock = SimpleNamespace(perf_counter=lambda: now)
    monkeypatch.setattr(bridge, "time", clock)
    events = []
    for i in range(5):
        for t, velocity in [(0, 96), (0.017, 0)]:
            now = i * 0.032 + t
            midi._on_message(mido.Message("note_on", note=69, velocity=velocity))
            midi.queue.flush()
            ev = b._q.get_nowait()
            assert ev.kind == ("ctl" if velocity else "off")
            events.append((now, *ev))
    assert not b._pending_strums and not b._held and not midi.queue.error_flag
    assert b._q._q.empty()
    events += [
        (0.25, "pedal", -1, 0, 1),
        (0.26, *events[0][1:]),
        (0.34, "off", 69),
        (0.72, "pedal", -1, 0, 0),
    ]
    audio = b.engine.render_offline(events, 1.2)
    assert not b.engine.error_flag and np.all(np.isfinite(audio))
    assert np.max(np.abs(audio[int(0.42 * b.engine.sr) : int(0.68 * b.engine.sr)])) > 0.001
    assert np.max(np.abs(audio[-3000:])) == 0 and not any(v.active for v in b.engine.pool)


def test_switch_classic_and_no_library(keys):
    b = keys
    b.set_expressive_keys(False)
    b.note_on(60)
    assert len(b._q.get_nowait().value) == 3
    b.note_off(60)
    b._q.get_nowait()
    assert b.set_expressive_keys(True)["available"]
    b.set_live_behavior(None)
    b._onsets = []
    b.note_on(61)
    assert b._q.get_nowait().kind == "on"
    with pytest.raises(queue.Empty):
        b._q.get_nowait()
    assert clean_session({"expressive_keys": False})["expressive_keys"] is False
    assert "expressive_keys" not in clean_session({"expressive_keys": "false"})


def test_short_note_releases_before_next_strike(keys):
    b = keys
    b.note_on(69)
    on = b._q.get_nowait()
    audio = b.engine.render_offline([(0, *on), (0.08, "off", 69)], 0.4)
    assert np.max(abs(audio[:3000])) > 0.001
    assert np.max(abs(audio[int(0.16 * b.engine.sr) :])) == 0
    assert not b.engine.error_flag
