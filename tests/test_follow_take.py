"""Self-contained tests for ordered live controls. No recordings or MIDI device."""

from types import SimpleNamespace

import numpy as np
import pytest

from desktop.live_behavior import LiveBehavior
from neural.neural_take import ConditionedNN
from ui.bridge_session import clean_session


def capture(order=(0, 1, 2), version=1):
    rows = [dict(src="recording", note_idx=i, dur=.4, t_on=.4*i, level_db=level,
                 capture_version=version, art=0, midi=55) for i, level in enumerate((-24, -18, -21))]
    curves = np.zeros((len(order), 4, 48), dtype=np.float32)
    bank = ConditionedNN([[55, .4, 0, 0, 0, 0, 0] for i in order], curves,
                         meta=[rows[i] for i in order])
    levels = np.repeat([-24., -18., -21.], 80)
    levels[78:82] = -23
    levels[156:164] = -39
    bank.reference = SimpleNamespace(notes=rows, levels=levels, level_hop=.005, level_start=0.)
    return LiveBehavior(bank, "sustain", "example")


def play(p, now, note=69, joined=False, sequential=True, follow=True, strength=1):
    return p.controls(note, 86, "legato" if joined else "pluck", 68 if joined else -1,
                      1, strength, now, sequential=sequential, follow_take=follow)


def test_order_loops_and_restarts_only_after_a_rest():
    p = capture((2, 0, 1))
    play(p, 0)
    assert p.row == 1
    play(p, 3, 70, True)
    assert p.row == 2
    p.release(69, 3.1)
    assert p.last_off is None
    p.release(70, 3.2)
    play(p, 4)
    assert p.row == 0
    play(p, 4.4)
    assert p.row == 1
    play(p, 4.6)
    p.release(69, 4.7)
    play(p, 6)
    assert p.row == 1
    p.reset()
    play(p, 6.1)
    assert p.row == 1


def test_strength_velocity_pitch_and_transitions():
    p = capture()
    soft, strong, detached = [play(p, .4*i, joined=i > 0) for i in range(3)]
    for f0, amp, fps, tilt, noise, loop, shape in (soft, strong, detached):
        assert np.allclose(f0, 440)
        assert np.isfinite(amp).all() and 0 < amp.min() <= amp.max() <= 1
        assert len(tilt) == len(noise) == len(f0) == len(amp)
        assert shape[0] == 86 and shape[2] == len(amp)//2
    assert strong[1][-1] > detached[1][-1] > soft[1][-1]
    assert detached[1][5] < strong[1][5] * .3
    assert np.ptp(detached[1][len(detached[1])//2:]) == 0
    p.reset()
    for i in range(3):
        a = play(p, .4*i, joined=i > 0, strength=0)
        assert a[1][-1] == pytest.approx(1.)
    p.reset()
    assert np.allclose(play(p, 1, 57)[0], 220)


def test_filtered_rows_not_spliced_and_poly_resets_cursor():
    p = capture((0, 2))
    assert not p.phrase.edges
    play(p, 0)
    play(p, .2, sequential=False)
    assert p.position == 0
    play(p, .3)
    assert p.row == 0


@pytest.mark.parametrize("order,version", [((0,), 1), ((0, 1, 2), 0)])
def test_one_note_or_old_capture_uses_existing_keys(order, version):
    p = capture(order, version)
    assert p.phrase is None
    a = play(p, 0)
    p.reset()
    b = play(p, 0, follow=False)
    for left, right in zip(a, b):
        np.testing.assert_equal(left, right)


def test_session_flag_only_accepts_bool():
    assert clean_session({"follow_take": True})["follow_take"] is True
    assert "follow_take" not in clean_session({"follow_take": "yes"})
