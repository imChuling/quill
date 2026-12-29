"""Regression probes for the trained-key route. No weights, audio or MIDI ports."""

import queue
from concurrent.futures import Future
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from desktop.key_adapter import DEFAULT_PIPELINE
from desktop.key_pipeline import AcousticPlan, GesturePlan, Selection
from desktop.trained_keys import NoteAudio, TrainedKeys, render_keys
from tests.test_behavior_model import make
from ui import bridge


class Tone(TrainedKeys):
    """Use the normal attack, continuation and mixer with a deterministic oscillator."""

    def __init__(self):
        self.key = "test"
        self.native = "violin"
        self.sr = 44100
        self.fps = 250
        self.detail = self.expressive_detail = True
        self.drive = 0.16
        self.drive_span = 0
        self.response = (np.full(10, 0.16), np.full(10, 20.0))
        self.losses = None
        self.error = None

    def _audio(self, hz, loud):
        t = np.arange(round(len(hz) * self.sr / self.fps)) * self.fps / self.sr
        pitch = np.interp(t, np.arange(len(hz)), hz)
        level = np.interp(t, np.arange(len(loud)), loud)
        return (0.1 * np.sin(np.cumsum(pitch) * 2 * np.pi / self.sr) * np.exp(level)).astype(
            np.float32
        )


def instrument(**hooks):
    b = bridge.QuillBridge(key_pipeline=replace(DEFAULT_PIPELINE, **hooks))
    b._trained = Tone()
    p = make()
    b._live_player = p
    b._live_src = (p.bank, p.envelope)
    b._live_behavior = p.name
    b._live_ready = b._expressive_keys = b._follow_take = True
    b._learned_behavior = True
    b._technique_mode = "label_factor61"
    b._articulation = b._portable_behavior = b._held_actions = True
    b._live_vib = None
    b._live_dur = 0.4
    return b


def independent(pitch, velocity, acoustic):
    # No prefix call, access to a player or delegation to a Quill renderer.
    t = np.arange(22050) / 44100
    y = 0.1 * np.sin(2 * np.pi * acoustic.controls[0][0] * t)
    note = NoteAudio((y.astype(np.float32), 0), 1.0)
    note.complete = True
    note.future = Future()
    note.future.set_result(None)
    return note


NOTES = [
    dict(midi=p, vel=90, start=i * 0.35, len=0.36, art="pluck" if i == 0 else "legato")
    for i, p in enumerate([60, 62, 64, 62])
]


def perform(monkeypatch, b, interrupt=None):
    clock = SimpleNamespace(perf_counter=lambda: stamp)
    monkeypatch.setattr(bridge, "time", clock)
    outputs = []
    last = None
    for i, pitch in enumerate((60, 62, 64, 67, 65, 64, 60, 62, 72, 71)):
        stamp = 0.32 * i
        if i == 4 and interrupt:
            interrupt(b)
        b.note_on(pitch, 90)
        note = b._q.get_nowait().value
        note.future.result(timeout=10)
        assert note.complete, b._trained.error
        outputs.append(note.data[0].copy())
        if i:
            stamp += 0.03
            b.note_off(last)
            b._q.get_nowait()
        last = pitch
    b.note_off(last)
    return outputs


def test_backend_does_not_choose_next_gesture(monkeypatch):
    def run(engine):
        plans = []

        def record(event, context, profile, selected):
            plan = DEFAULT_PIPELINE.planner(event, context, profile, selected)
            plans.append((plan.controls[0].copy(), plan.gesture.db.copy()))
            return plan

        b = instrument(planner=record, synthesis=engine)
        perform(monkeypatch, b)
        assert b._live_player.key_history is not None
        return plans

    original = run(None)
    other = run(independent)
    assert len(original) == len(other) == 10
    for x, y in zip(original, other):
        for a, c in zip(x, y):
            np.testing.assert_array_equal(a, c)


def test_export_during_phrase(monkeypatch):
    def export(b):
        wave, rate = render_keys(b, NOTES, b._live_behavior)
        assert rate == 44100 and np.std(wave) > 0

    reference = perform(monkeypatch, instrument())
    result = perform(monkeypatch, instrument(), export)
    for x, y in zip(reference, result):
        np.testing.assert_array_equal(x, y)


def test_independent_behavior(monkeypatch):
    def behavior(event, context, capabilities, retrieve):
        f = 440 * 2 ** ((event.pitch - 69) / 12)
        ctl = (
            np.full(200, f),
            np.full(200, 0.8),
            250.0,
            np.zeros(200),
            np.ones(200),
            np.zeros(1),
            (event.velocity, 0.9, 100),
        )
        return Selection(ctl, follow=True, learned=True)

    b = instrument(behavior=behavior)
    assert all(np.std(y) > 0 for y in perform(monkeypatch, b))


@pytest.mark.parametrize("roll", [False, True])
def test_invalid_engine_result_stops_before_queue(roll):
    b = instrument(synthesis=lambda p, v, a: np.zeros(64))
    with pytest.raises(TypeError, match="NoteAudio"):
        if roll:
            render_keys(b, NOTES, b._live_behavior)
        else:
            b.note_on(60, 90)
    assert not b._held


@pytest.mark.parametrize("loaded", [False, True])
def test_export_owns_mutable_cursor_and_keeps_internal_aliases(loaded):
    seen = []

    def observe(event, context, profile, selected):
        seen.append(context.player)
        return GesturePlan(selected.controls)

    b = instrument(planner=observe)
    live = b._live_player

    # A real mutable cursor shared by two components. Resetting a shallow
    # copy would clear the state before the first note is even planned.
    class Clock:
        def reset(self):
            self.history.clear()

    live.sequence_clock = Clock()
    live.sequence_clock.history = [1]
    live.action_chain = live.sequence_clock
    if loaded:
        b._roll_template = live.fork()
    render_keys(b, NOTES, b._live_behavior)
    assert live.sequence_clock.history == [1]
    assert len(seen) == len(NOTES)
    assert seen[0].sequence_clock is seen[0].action_chain
    assert seen[0].sequence_clock is not live.sequence_clock
    assert seen[0].bank is not live.bank
    assert np.shares_memory(seen[0].bank.trajectories, live.bank.trajectories)


def test_roll_does_not_advance_live_noise(monkeypatch):
    import torch

    b = instrument()
    decode = b._trained._audio

    def noisy(hz, loud):
        y = decode(hz, loud)
        return y + torch.rand(len(y)).numpy() * 0.001

    monkeypatch.setattr(b._trained, "_audio", noisy)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(123)
        start = torch.get_rng_state().clone()
        y, _ = render_keys(b, NOTES, b._live_behavior)
        assert torch.equal(start, torch.get_rng_state())
        other, _ = render_keys(b, NOTES, b._live_behavior)
        np.testing.assert_array_equal(y, other)


@pytest.mark.parametrize("stage", ["planner", "response", "synthesis"])
def test_independent_stage_on_real_mixer(stage, monkeypatch):
    def plan(event, context, profile, selection):
        return GesturePlan(selection.controls)

    def respond(event, context, receiver, selection, gesture):
        return AcousticPlan(gesture.controls, gesture.gesture)

    b = instrument(
        **{stage: {"planner": plan, "response": respond, "synthesis": independent}[stage]}
    )
    assert all(np.std(y) > 0 for y in perform(monkeypatch, b))
    y, _ = render_keys(b, NOTES, b._live_behavior)
    assert np.isfinite(y).all() and np.std(y) > 0


def test_delegating_backend_keeps_the_same_warm_up(monkeypatch):
    def relay(pitch, velocity, acoustic):
        return b._trained.render_key(
            pitch,
            velocity,
            acoustic.controls,
            acoustic.gesture,
            excitation=acoustic.excitation if acoustic.protected else None,
        )

    b = instrument(synthesis=relay)
    expected = perform(monkeypatch, instrument())
    actual = perform(monkeypatch, b)
    for reference, rendered in zip(expected, actual, strict=True):
        np.testing.assert_array_equal(reference, rendered)


def test_direct_model_can_own_technique_selection(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("recorded technique selector ran")

    monkeypatch.setattr("desktop.labels.choose_label", forbidden)
    events = []

    def select(event, context, capabilities, retrieve):
        events.append(event)
        return Selection((np.full(200, 330.0), np.ones(200), 250.0))

    b = instrument(behavior=select, use_recorded_techniques=False)
    perform(monkeypatch, b)
    y, _ = render_keys(b, NOTES, b._live_behavior)
    assert np.std(y) > 0 and len(events) == 10 + len(NOTES)
    assert all(e.technique is None for e in events)


@pytest.mark.parametrize("bad", [[], [np.nan], [[1.0, 0.0]]])
def test_synchronous_engine_rejects_corrupt_audio(bad):
    b = instrument(synthesis=lambda p, v, a: NoteAudio.from_samples(bad))
    with pytest.raises(ValueError, match="mono"):
        b.note_on(60, 90)
    assert not b._held
    with pytest.raises(queue.Empty):
        b._q.get_nowait()


def test_live_phrase_while_roll_is_in_progress(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    paused, resume = Event(), Event()

    def plan(event, context, profile, selection):
        if context.player is not b._live_player and not paused.is_set():
            paused.set()
            assert resume.wait(20)
        return DEFAULT_PIPELINE.planner(event, context, profile, selection)

    b = instrument(planner=plan)
    b._roll_template = b._live_player.fork()
    reference = perform(monkeypatch, instrument())
    with ThreadPoolExecutor(max_workers=1) as executor:
        task = executor.submit(render_keys, b, NOTES, b._live_behavior)
        try:
            assert paused.wait(10)
            actual = perform(monkeypatch, b)
        finally:
            resume.set()
        y, _ = task.result(timeout=20)
    for a, c in zip(reference, actual, strict=True):
        np.testing.assert_array_equal(a, c)
    expected, _ = render_keys(instrument(), NOTES, b._live_behavior)
    np.testing.assert_array_equal(expected, y)


def test_roll_cannot_occupy_the_live_sustain_worker(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event, current_thread

    from desktop import trained_keys

    b = instrument()
    b._roll_template = b._live_player.fork()
    decode = b._trained._audio
    blocked, resume = Event(), Event()
    live_thread = trained_keys._WORKER.submit(current_thread).result(timeout=10)

    def pause_roll_hold(hz, loud):
        # The attack is short. Block only the first long sustain decode.
        if len(hz) > 2 * trained_keys._ATTACK and not blocked.is_set():
            blocked.set()
            assert resume.wait(15)
        return decode(hz, loud)

    monkeypatch.setattr(b._trained, "_audio", pause_roll_hold)
    with ThreadPoolExecutor(max_workers=1) as executor:
        roll = executor.submit(render_keys, b, NOTES, b._live_behavior)
        try:
            assert blocked.wait(10)
            assert trained_keys._WORKER.submit(current_thread).result(timeout=3) is live_thread
            b.note_on(62, 90)
            live = b._q.get_nowait().value
            live.future.result(timeout=5)
            assert live.complete
        finally:
            resume.set()
        assert np.std(roll.result(timeout=20)[0]) > 0


@pytest.mark.parametrize("mode", ["classic", "phrase", "reference"])
@pytest.mark.parametrize("loaded", [True, False])
def test_neural_wav_uses_private_noise(tmp_path, monkeypatch, mode, loaded):
    import soundfile as sf
    import torch

    def render(notes, **options):
        assert options["performance"] == mode
        return torch.rand(512).numpy() * 0.25, 44100

    b = instrument()
    take = SimpleNamespace(render=render)
    b._trained.take = take
    monkeypatch.setattr(b, "_neural", lambda: take)
    path = tmp_path / "neural.wav"
    with torch.random.fork_rng(devices=[]):
        state = torch.get_rng_state()
        fmt = "wav_neural:test" if loaded else "wav_neural:other"
        info = b.export_take(NOTES, fmt=fmt, path=path, neural_opts={"performance": mode})
        assert info["ok"], info
        assert torch.equal(state, torch.get_rng_state())
        y, sr = sf.read(path)
        assert sr == 44100
        np.testing.assert_allclose(y, torch.rand(512).numpy() * 0.25, atol=1 / 32768)


def test_stale_donor_is_not_applied_to_another_row():
    from desktop.key_pipeline import Donor

    def stale(event, context, capabilities, retrieve):
        selected = DEFAULT_PIPELINE.behavior(event, context, capabilities, retrieve)
        donor = selected.donor
        return replace(selected, donor=Donor((donor.row + 1) % 22, donor.action))

    b = instrument(behavior=stale)
    with pytest.raises(ValueError, match="donor row"):
        b.note_on(60)


def test_export_keeps_the_initial_resonance_setting(monkeypatch):
    seen = []

    def capture(self, *args, **kwargs):
        seen.append(self.modal_enabled)
        if len(seen) == 1:
            b.set_modal_response(False)
        return render(self, *args, **kwargs)

    b = instrument()
    b._trained.modal73 = None
    b.set_modal_response(True)
    render = Tone.render_key
    monkeypatch.setattr(Tone, "render_key", capture)
    render_keys(b, NOTES, b._live_behavior)
    assert seen == [True] * len(NOTES)
    seen.clear()
    render_keys(b, NOTES, b._live_behavior)
    assert seen == [False] * len(NOTES)


def test_roll_cannot_silently_use_a_replacement_timbre():
    b = instrument()
    original = b._trained
    b._trained = Tone()
    with pytest.raises(ValueError, match="timbre changed"):
        render_keys(b, NOTES, b._live_behavior, expected_voice=original)
