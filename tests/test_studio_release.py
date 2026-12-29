"""Sound at a key boundary, using the desktop mixer without a device or weights."""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from tests.test_bridge_live import _drain
from ui import bridge
from ui.studio_ddsp import center_pickup
from ui.studio_instant import configure_pick


@pytest.mark.parametrize("connection", ["slide", "legato"])
@pytest.mark.parametrize("pick", [0., 1.])
def test_pick_does_not_restart_on_join(connection, pick):
    engine = bridge.QuillBridge().engine
    engine.eval_mode = True
    notes = [(0., "on", 60, 90), (.21, connection, 64, 82, .067, 60), (.48, "off", 64)]
    dry = engine.render_offline(notes, .61)
    configure_pick(engine, pick)
    wet = engine.render_offline(notes, .61)
    assert np.max(np.abs(wet - dry)) > 1e-4
    assert np.max(np.abs(dry[int(.21 * engine.sr):])) > 1e-4
    np.testing.assert_array_equal(wet[int(.07 * engine.sr):], dry[int(.07 * engine.sr):])


@pytest.mark.parametrize("offset", [-.0001, .0001, .003, .008])
def test_delayed_strum_survives_release_boundary(monkeypatch, offset):
    player = bridge.QuillBridge()
    player.set_voice_mode("poly")
    player.set_param("strum", 1.)
    timers = []
    clock = [1.]

    def schedule(delay, fn):
        timer = Mock(fire=fn, delay=delay)
        timers.append(timer)
        return timer

    monkeypatch.setattr(bridge, "threading", SimpleNamespace(Timer=schedule))
    monkeypatch.setattr(bridge, "time", SimpleNamespace(perf_counter=lambda: clock[0]))
    _drain(player)
    for key in [52, 59, 64, 71]:
        player.note_on(key, 95)
        clock[0] += .002
    attack = player._pending_strums[64][0]
    engine = player.engine
    engine._queue = player._q
    blocks = []

    def pump(count):
        for _ in range(count):
            buf = np.zeros(engine.blocksize, np.float32)
            engine.process_block(buf, len(buf), len(blocks) * len(buf))
            blocks.append(buf)

    _drain(player)  # isolate string three
    clock[0] = 1.156
    if offset > 0:
        attack.fire()
        pump(int(offset * engine.sr / engine.blocksize))
    clock[0] += offset
    player.note_off(64)
    if offset < 0:
        attack.fire()  # the cancelled timer must not create a second note
        delay = timers[-1].delay
        assert .04 <= delay <= .055
        pump(round(delay * engine.sr / engine.blocksize))
        timers[-1].fire()
    pump(450)
    assert np.all(np.max(np.abs(blocks[:7]), axis=1) > 1e-4)
    assert np.max(np.abs(blocks[-10:])) == 0.
    assert 64 not in player._pending_strums
    assert 64 not in engine._note2voice


def pickup(offset):
    t = np.arange(420) / 250.
    drift = np.interp(t, [0, .04, .08, .41, .45], [0, 0, offset, offset, 0])
    cents = drift + np.where(t > .53, 24 * np.sin(2 * np.pi * 5.5 * t), 0.)
    return 440 * np.exp2(cents / 1200), np.ones_like(t), 250., None, None, None


@pytest.mark.parametrize("offset", [-73, 67])
def test_follow_pickup_only_changes_biased_segment(offset):
    ctl = pickup(offset)
    raw = ctl[0].copy()
    corrected = center_pickup(ctl, 69)
    assert np.max(np.abs(1200 * np.log2(corrected[0][25:99] / 440))) < 1.
    np.testing.assert_array_equal(raw, ctl[0])
    np.testing.assert_array_equal(corrected[0][115:], raw[115:])
    assert all(a is b for a, b in zip(ctl[1:], corrected[1:]))


def test_no_recentering_of_ordinary_attacks_bends_or_vibrato():
    t = np.arange(420) / 250.
    for cents in [28 * np.sin(2 * np.pi * 5.5 * t), 200 * np.minimum(t, .5),
                  -80 * ((t > .03) & (t < .125)), -75 * (t > .03),
                  np.interp(t, [0, .1, .4], [0, -90, 0])]:
        ctl = 440 * np.exp2(cents / 1200), np.ones_like(t), 250.
        assert center_pickup(ctl, 69) is ctl


@pytest.mark.parametrize("rate", [0., .25, .5, .75, 1.])
def test_held_pickup_keeps_the_rate_in_the_audio(rate):
    from collections import namedtuple

    from scipy.signal import hilbert

    from desktop.trained_keys import _buffer
    from tests.test_key_stability import Tone

    player = bridge.QuillBridge()
    player.set_output(dict(rate=rate))
    engine = player.engine
    voice = Tone()
    donor = center_pickup(pickup(-70), 69)
    hz = np.r_[donor[0], np.full(30, 440.)]
    controls = namedtuple("Controls", "hz loud")(hz, np.zeros_like(hz))
    opts = {"prepared": (controls, 0)}
    event = SimpleNamespace(pitch=69, art="pluck", behavior=True)
    rendered = engine.key_insert(voice, event, SimpleNamespace(controls=donor), opts)
    assert rendered is not voice and not hasattr(voice, "sustain_window")
    signal = rendered._audio(*opts["prepared"][0])
    data, loop = _buffer(signal, voice.sr, True, window=rendered.sustain_window)
    held = np.resize(data[loop:], 5 * voice.sr)
    phase = np.unwrap(np.angle(hilbert(held.astype(float))))
    freq = np.diff(phase) * voice.sr / (2 * np.pi)
    cents = 1200 * np.log2(np.clip(freq / 440, .9, 1.1))
    spectrum = np.abs(np.fft.rfft((cents - cents.mean()) * np.hanning(len(cents))))
    bins = np.fft.rfftfreq(len(cents), 1 / voice.sr)
    peak = np.argmax(spectrum * ((bins > 2) & (bins < 12)))
    assert bins[peak] == pytest.approx(5.5 * 2 ** (rate - .5), rel=.08)
    assert 4 * spectrum[peak] / len(cents) > 13


def test_strum_release_does_not_follow_a_reused_voice():
    from runtime.engine import Event
    from ui.studio_instant import StrumOn

    engine = bridge.QuillBridge().engine
    engine._apply_event(StrumOn("on", 62, 90, 0.))
    engine._apply_event(Event("off", 62, 0, 0.))
    engine._apply_event(Event("on", 62, 88, 0.))
    for i in range(40):
        block = np.zeros(engine.blocksize)
        engine.process_block(block, len(block), i * len(block))
    assert np.max(np.abs(block)) > 1e-4
    assert not engine._note2voice[62].release_due


def test_follow_take_boundary_is_scoped_to_the_first_unjoined_vibrato():
    player = bridge.QuillBridge()
    source = pickup(-72)
    bank = SimpleNamespace(features=np.ones((2, 7)))
    live = SimpleNamespace(phrase=SimpleNamespace(order=[0, 1]), bank=bank,
                           row=0, motion={0: (np.log2(source[0] / 440),)},
                           controls=lambda *args, **kwargs: source)
    player._live_player = live
    player._live_src = bank, None
    player._live_dur = .4
    player._expressive_keys = player._follow_take = True
    player.set_voice_mode("solo")
    assert player._live_ctl(69, 98, "pluck", -1, label=1) is not source
    assert player._live_ctl(69, 98, "pluck", -1, label=0) is source
    assert player._live_ctl(69, 98, "slide", 67, label=1) is source
    live.row = 1
    assert player._live_ctl(69, 98, "pluck", -1, label=1) is source
    live.row = 0
    player._follow_take = False
    assert player._live_ctl(69, 98, "pluck", -1, label=1) is source


@pytest.mark.parametrize("intensity", [0., .15, .25, .31, .35, .5, .66, .67, .7, .8, 1.])
def test_follow_pickup_uses_the_donor_before_pitch_limiting(intensity):
    """The same limited key curve can represent a pickup or a real neighbour."""
    from desktop.live_behavior import LiveBehavior

    player = bridge.QuillBridge()
    player._live_dur = .4
    player._expressive_keys = player._follow_take = True
    player.set_voice_mode("solo")
    player.set_param("artint", intensity)
    live = LiveBehavior.__new__(LiveBehavior)
    live.row = 0
    live.phrase = SimpleNamespace(order=[0])
    live.bank = SimpleNamespace(features=np.ones((1, 7)))
    player._live_player = live
    player._live_src = live.bank, None
    calls = []

    def controls(pitch, velocity, art, previous, label, strength, *args, **kwargs):
        hz, loop = live._pitch(0, pitch, previous, label, strength, 420)
        calls.append((hz, np.ones_like(hz), 250., None, None, loop))
        return calls[-1]

    live.controls = controls
    try:
        for offset in [-200, -100, -72, 0, 72, 100, 200]:
            donor = np.log2(pickup(offset)[0] / 440)
            donor.setflags(write=False)
            live.motion = {0: (donor,)}
            result = player._live_ctl(69, 90, "pluck", -1, label=1)
            before = calls[-1]
            cents = 1200 * np.log2(before[0][30:95] / 440)
            expected = np.clip(offset * max(.3, 2 * intensity), -100, 100)
            np.testing.assert_allclose(cents, expected, atol=1e-7)
            if abs(offset) == 72:
                np.testing.assert_allclose(result[0][30:95], 440, atol=1e-7)
                np.testing.assert_array_equal(result[0][115:], before[0][115:])
                assert all(x is y for x, y in zip(result[1:], before[1:]))
            else:
                assert result is before
    finally:
        player.set_param("artint", .5)


def test_pickup_skips_unusable_source():
    ctl = pickup(-72)
    for reference in (np.full(420, np.nan), np.zeros(20), np.full(420, np.inf)):
        assert center_pickup(ctl, 69, reference=reference) is ctl
