"""Clock-controlled timing checks, independent of host load."""

from types import SimpleNamespace

import pytest

from desktop import key_meter
from desktop.trained_keys import render_keys
from tests.test_key_stability import NOTES, instrument


def test_time_budget_and_bounded_window(monkeypatch):
    meter = key_meter.KeyMeter()
    assert meter.snapshot(0)["attack_p95_ms"] is None
    now = 0
    monkeypatch.setattr(key_meter, "perf_counter_ns", lambda: now)
    for _ in range(130):
        now += 200_000_000
        stamp = key_meter.Sustain(160)
        meter.queued(now - 20_000_000, SimpleNamespace(sustain_timing=stamp), 1000)
        now += 140_000_000
        stamp.publish()
    assert meter.snapshot(3) == dict(
        keys=128,
        attack_p95_ms=20.0,
        sustains_ready=128,
        sustain_wait_p95_ms=140.0,
        min_margin_ms=20.0,
        short_loops=3,
    )
    delayed = key_meter.Sustain(160)
    meter.queued(now, SimpleNamespace(sustain_timing=delayed), 1000)
    assert meter.snapshot(3)["sustains_ready"] == 127
    now += 185_000_000
    delayed.publish()
    assert meter.snapshot(3)["min_margin_ms"] == -25


def test_offline_notes_do_not_enter_live_statistics():
    b = instrument()
    b.note_on(64, 98)
    note = b._q.get_nowait().value
    note.future.result(timeout=10)
    first = b.performance_status()
    assert first["keys"] == first["sustains_ready"] == 1
    assert first["attack_p95_ms"] >= 0
    render_keys(b, NOTES, b._live_behavior)
    assert b.performance_status() == first


@pytest.mark.parametrize("held", [False, True])
def test_first_sustain_is_timed_even_for_long_keys(held):
    import numpy as np

    from desktop.key_pipeline import NoteAudio

    tone = instrument()._trained
    note = NoteAudio((np.ones(7000), 0), 1.0)

    def produce(length):
        if held and length == 1200:
            assert note.sustain_timing.ready_ns is not None
        return np.ones(round(length * tone.sr / tone.fps))

    voice = SimpleNamespace(length=1200, prefix=0, synthesize=produce)
    tone._schedule_hold(
        note, SimpleNamespace(long_hold=held, streaming=False), note.data[0], None, voice
    )
    note.future.result(timeout=10)
    assert note.complete and note.sustain_timing.ready_ns is not None
    assert note.sustain_timing.frames == 7000
