from types import SimpleNamespace as S

import numpy as np
import pytest

from desktop.energy import Energy, impact_tables, set_release
from desktop.trained_keys import _Playing


def bank(fall, n=4):
    t = np.arange(150) / 100
    y = np.where(t < 0.14, -65., -12. - (t - 0.14) * fall)
    return S(reference=S(levels=np.tile(y, n), level_hop=.01, level_start=0.),
             meta=[dict(t_on=.14 + 1.5 * i, dur=1.24) for i in range(n)])


def test_shape_is_invariant_to_recording_gain():
    b = bank(21)
    e = Energy.fit(b)
    b.reference.levels -= 11
    other = Energy.fit(b)
    assert e.examples == e.count == 4
    assert e.fall == pytest.approx(21, abs=1)
    assert other.fall == pytest.approx(e.fall)
    np.testing.assert_allclose(other.attack, e.attack, atol=1e-6)
    assert Energy.fit(bank(21, 1)).fall == 0
    assert Energy.fit(bank(0)).fall == 0
    assert Energy.fit(S()) is None
    b.reference.levels[3] = np.nan
    assert Energy.fit(b) is None


@pytest.mark.parametrize("bend", [.75, 1.31])
def test_decay_follows_elapsed_time_in_a_loop(bend):
    sr = 8000
    sound = S(data=(np.ones(72), 12))
    set_release(sound, S(fall_db_s=20., energy_release=None), sr)
    voice = _Playing(S(note=60, value=sound))
    ticks = np.arange(80)
    for i in range(110):
        frame = np.zeros(80)
        assert voice.mix(frame, ticks, bend)
        assert frame[0] == pytest.approx(10**(-.01*i), rel=1e-5)
    voice.release_key(sr)
    assert sound.cancelled
    end = np.zeros(len(sound.tail))
    assert not voice.mix(end, np.arange(len(end)), bend)
    assert np.all(np.diff(end) <= 0) and end[-1] == 0
    assert impact_tables(20., sr)[0][-1] == 0


def test_goal_extends_through_held_note_without_pitch_change():
    e = Energy.fit(bank(0))
    g = S(previous=-1, boundary=S(goal=np.zeros(45)), db=np.zeros(45))
    ctl = (np.full(1300, 440.),)
    assert e.apply(g, ctl, 1.) is ctl
    assert not hasattr(g, "fall_db_s")
    assert np.isfinite(g.boundary.goal).all() and len(g.boundary.goal)==1300
    assert (ctl[0] == 440.).all()
    note = S()
    set_release(note, g, 24000)
    assert note.tail[0] == 1 and note.tail[-1] == 0
