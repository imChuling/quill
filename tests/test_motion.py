from types import SimpleNamespace as S
import numpy as np
import pytest
from desktop.motion import Motion, events, recover, FPS, MODE
from desktop.linked import Contour


def synthetic(width=0.14, step=1, offset=0.21, base=65, loss=3, gap=False, vibrato=0):
    t = np.arange(0, 1.6, 0.005)
    u = t - 0.68
    pitch = (
        base
        + step * np.clip(0.5 + u / width, 0, 1)
        + vibrato * np.sin(t * 2 * np.pi * 5.5)
    )
    hz = 440 * 2 ** ((pitch - 69) / 12)
    if gap:
        hz[abs(u) < 0.03] = 0
    r = S(
        hz=hz,
        levels=-23 - loss * np.exp(-((u / 0.03) ** 2)),
        pitch_hop=0.005,
        level_hop=0.005,
        level_start=0,
    )
    c = S(
        nav=S(
            time=np.array([0.04, 0.68 + offset]),
            rows=np.array([0, 1]),
            pitch=np.array([base, base + step]),
        )
    )
    return events(r, c)


@pytest.mark.parametrize("base,step", [(50, 1), (69, -1), (73, 3), (70, -4)])
def test_scan_not_tied_to_delayed_cut(base, step):
    (e,) = synthetic(base=base, step=step)
    assert abs(e.time - 0.68) < 0.01 and abs(e.step - step) < 0.01
    assert e.span[0] == 1 and e.span[-1] == 0 and np.all(np.diff(e.span) <= 0)
    assert e.row == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(gap=True),
        dict(step=12),
        dict(step=0, vibrato=0.74),
        dict(step=0, loss=24),
        dict(loss=26),
        dict(step=0.24),
    ],
)
def test_no_false_crossings(kwargs):
    assert not synthetic(**kwargs)


def test_step_join_without_slide():
    (e,) = synthetic(width=0.002)
    assert e.span is None


def test_pitch_repair_does_not_invent_motion():
    t = np.arange(int(FPS)) / FPS
    x = 54 * np.sin(2 * np.pi * t * 6)
    path = Contour(0, 0.0, x.clip(-35, 35), t * 0, t * 0, 0.78)
    ref = S(hz=440 * 2 ** (x / 1200), pitch_hop=1 / FPS)
    y = recover(path, ref)
    assert 35 < np.max(y.cents) <= 44
    assert np.linalg.norm(y.cents - x) < np.linalg.norm(path.cents - x)
    ref.hz[:] = 440
    assert recover(path, ref) is path


def test_selection_gap_and_cooldown():
    (event,) = synthetic()
    a = Motion.__new__(Motion)
    a.model = S(choose=lambda *args: 1, reset=lambda: None)
    a.router = S(meta=[{}, dict(t_on=0.68)])
    a.edges = [event]
    a.steps = np.array([1])
    a.intervals = np.array([0.64])
    a.quality = np.array([1])
    a.stamps = np.array([0.68])
    a.reset()
    p = S(last_on=0.0, last_pitch=58, last_off=None)
    a.choose(p, MODE, 59, 86, 0.64)
    assert a.selected.span is not None
    a.last_slide = 0.56
    a.choose(p, MODE, 59, 86, 0.64)
    assert a.selected.span is None
    p.last_off = 0.5
    a.choose(p, MODE, 59, 86, 0.64)
    assert a.selected is None
    a.choose(p, MODE, 59, 86, 2.0)
    assert a.last_slide is None and a.average is None
