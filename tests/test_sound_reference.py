"""Trained-key regression without a checkpoint or recorded audio."""

from types import SimpleNamespace

import numpy as np
import pytest

from desktop.modal73 import Bank
from desktop.nonlinear72 import Receiver
from desktop.performance_options import KEY_FLAGS
from desktop.support74 import receiver
from tests.test_key_stability import instrument
from ui import bridge


def _phrase(monkeypatch):
    b = instrument()
    for key in KEY_FLAGS:
        setattr(b, "_" + key, True)
    b._voice_mode = "solo"
    b._live_gain = 1.32
    tone = b._trained
    tone.receiver74 = receiver({}, "test")
    tone.nonlinear72 = Receiver({})
    tone.modal73 = Bank(None)
    tone.modal_enabled = True
    tone.capture_spectrum = True
    tone.material79 = None
    # The clock is local to MIDI classification. The real sustain worker runs.
    monkeypatch.setattr(bridge, "time", SimpleNamespace(perf_counter=lambda: now))
    render = tone.render_key
    controls = []

    def play(*args, **kwargs):
        decision = args[3].decision82
        assert decision["joined"] == bool(controls)
        assert decision["step"] == (0, 2, 2, 3, -2, -1)[len(controls)]
        prepared, prefix = kwargs["prepared"]
        ix = np.array([0, 14, 61]) + prefix
        controls.append([prefix, prepared.hz[0], *prepared.hz[ix], *prepared.loud[ix]])
        return render(*args, **kwargs)

    monkeypatch.setattr(tone, "render_key", play)
    last = None
    levels = []
    for now, pitch, velocity in [
        (0, 60, 90),
        (0.3, 62, 70),
        (0.55, 64, 110),
        (0.8, 67, 96),
        (1.3, 65, 60),
        (1.6, 64, 88),
    ]:
        b.note_on(pitch, velocity)
        note = b._q.get_nowait().value
        note.future.result(timeout=15)
        assert note.complete, tone.error
        wave = note.data[0]
        # 10 ms intervals through the attack, transition and sustain.
        levels.append(
            [np.sqrt(np.mean(wave[441 * i : 441 * (i + 1)] ** 2)) for i in (0, 1, 7, 16, 31, 75)]
        )
        if last is not None:
            now += 0.03
            b.note_off(last)
            b._q.get_nowait()
        last = pitch
    b.note_off(last)
    return controls, levels


def test_expressive_phrase(monkeypatch):
    """Values from 25912f1. Keep the expected arrays independent of the implementation."""
    controls, levels = _phrase(monkeypatch)
    # History length, first frequency, then pitch and decoder drive at frames 0, 14 and 61.
    np.testing.assert_allclose(
        controls,
        [
            [
                0.0,
                261.5741882,
                261.5741882,
                261.7790397,
                261.6604445,
                0.010003,
                0.2402136,
                0.2586352,
            ],
            [
                20.0,
                261.622114,
                293.5878906,
                293.8944762,
                293.7169785,
                0.0106323,
                0.0325211,
                0.0500088,
            ],
            [
                20.0,
                293.5260081,
                329.5628357,
                329.8209194,
                329.6715071,
                0.0100452,
                0.2053858,
                0.2561319,
            ],
            [
                20.0,
                329.507068,
                391.918457,
                392.225388,
                392.0479566,
                0.0106393,
                0.0325557,
                0.0499569,
            ],
            [
                20.0,
                391.995501,
                349.1825256,
                349.3647794,
                349.2597333,
                0.0100467,
                0.2019384,
                0.255576,
            ],
            [
                20.0,
                349.2253261,
                329.5412598,
                329.8853715,
                329.6848074,
                0.0106012,
                0.046222,
                0.0509842,
            ],
        ],
        rtol=2e-6,
        atol=2e-6,
    )
    np.testing.assert_allclose(
        levels,
        [
            [0.0269378, 0.0328532, 0.1200708, 0.1149097, 0.1130233, 0.1086333],
            [0.0113101, 0.0122262, 0.0424923, 0.0460235, 0.0467739, 0.0467778],
            [0.0109053, 0.0141233, 0.1380743, 0.1323974, 0.1315323, 0.1281952],
            [0.0155885, 0.0168008, 0.0589607, 0.061809, 0.0639768, 0.065205],
            [0.005742, 0.0075535, 0.0741287, 0.0737031, 0.0723468, 0.0709746],
            [0.0167579, 0.0183482, 0.0626394, 0.0611186, 0.0609368, 0.0604423],
        ],
        rtol=4e-4,
        atol=2e-6,
    )


def test_loop_direction_and_level():
    from desktop.key_synthesis import prepare_controls

    tone = instrument()._trained
    ctl = (np.full(4, 440.0), np.ones(4), 250.0, None, None, np.array([0.0, 100.0, -100.0]))
    frames = prepare_controls(tone, 69, ctl, None, None)
    np.testing.assert_allclose(frames.hz[4:7], [440, 466.16376, 415.30470], rtol=1e-6)
    np.testing.assert_allclose(frames.loud[:7], 0.25)


@pytest.mark.parametrize("held", [False, True])
def test_attack_and_sustain_splices(held):
    from desktop.key_pipeline import NoteAudio

    tone = instrument()._trained

    # Distinct levels reveal stale attack buffers and misplaced crossfades.
    def synth(length):
        return np.full(round(length * tone.sr / tone.fps), 0.6 if length == 1200 else 0.35)

    gesture = SimpleNamespace(long_hold=held, streaming=False)
    voice = SimpleNamespace(length=1200, prefix=0, synthesize=synth)
    attack = np.full(round(0.16 * tone.sr), 0.1)
    note = NoteAudio((attack, 0), 1.0)
    tone._schedule_hold(note, gesture, attack, None, voice)
    note.future.result(timeout=10)
    assert note.complete, tone.error
    samples = note.data[0]
    ix = np.rint(np.array([0.09, 0.14, 0.5, 0.7]) * tone.sr).astype(int)
    expected = [0.1, 0.35, 0.35, 0.6] if held else [0.1, 0.6, 0.6, 0.6]
    np.testing.assert_allclose(samples[ix], expected)


def test_linked_partial_carry():
    import torch

    from desktop.key_adapter import _receiver
    from desktop.key_pipeline import Context, GesturePlan, KeyEvent, Selection, Settings
    from desktop.key_response import respond
    from desktop.sequence_clock import SequenceClock

    tone = instrument()._trained
    clock = SequenceClock([], {})
    clock.carry = (tone, 0.0, torch.ones(200, 2))
    action = SimpleNamespace(
        clock=clock, linked={"row": 1}, previous=60, now=0.2, phase_response=torch.zeros(200, 2)
    )
    ctl = (np.ones(200) * 330, np.ones(200), 250.0)
    event = KeyEvent(64, 90, "legato", 60, 0, 0.2, True)
    context = Context(None, Settings(mode="label_sequence"))
    respond(
        event, context, _receiver(tone), Selection(ctl), GesturePlan(ctl, action, detailed=True)
    )
    assert action.phase_response[0, 0].item() == pytest.approx(0.55)
    assert action.phase_response[-1, 0].item() == 0


def test_release_envelope_reaches_the_mixer():
    from desktop.performance import Gesture

    tone = instrument()._trained
    gesture = Gesture(np.zeros(20), np.zeros(20), None, -1, 0.0, np.array([0.0, -6.0]))
    controls = SimpleNamespace(envelope=None, release=1.0)
    voice = SimpleNamespace(
        contour=None,
        motion89=None,
        response90=None,
        body89=None,
        balance=None,
        support=None,
        bank=None,
        impact=False,
        effort=None,
        prefix=0,
        synthesize=lambda length: np.ones(7056),
    )
    note, _, _ = tone._start_note(60, gesture, controls, voice)
    assert note.tail is not None and len(note.tail) == 6174
    np.testing.assert_allclose(note.tail[[0, 3087, -1]], [1.0, 0.2335, 0.0], atol=0.0003)


def test_link_moves_pitch_level_and_force_together():
    from desktop.key_adapter import _receiver
    from desktop.key_pipeline import Context, GesturePlan, KeyEvent, Selection, Settings
    from desktop.key_response import respond
    from desktop.linked import Contour, Linked

    linked = Linked()
    linked.contours = {
        5: Contour(5, 0.0, np.full(250, 100.0), np.full(250, -5.0), np.full(250, 0.4), 0.9)
    }
    action = SimpleNamespace(
        previous=67,
        local_kind="sustain",
        force_curve=np.zeros(250),
        boundary=SimpleNamespace(goal=np.zeros(250)),
    )
    decision = SimpleNamespace(linked_row=5, slide=None, scoop=None)
    ctl = (np.full(250, 440.0), np.ones(250), 250.0)
    event = KeyEvent(69, 90, "legato", 67, 0, 0.2, True, (decision, None, 0))
    context = Context(SimpleNamespace(linked=linked, flow=None), Settings(mode="label_link"))
    plan = GesturePlan(ctl, action, detailed=True, path_mode="label_link")
    out = respond(event, context, _receiver(instrument()._trained), Selection(ctl), plan)
    np.testing.assert_allclose(out.controls[0][[0, 75]], [440.0, 466.16376])
    np.testing.assert_allclose(action.boundary.goal[[0, 75]], [0.0, -4.8])
    np.testing.assert_allclose(action.force_curve[[0, 75]], [0.0, 0.4])
