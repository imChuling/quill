"""Signal counterexamples, not fitted thresholds from named recordings."""

from types import SimpleNamespace as S
import numpy as np
import pytest
from desktop.evidence import Evidence, oscillation, transition
from desktop.linked import extract
from neural.perform import FPS

t = np.arange(int(FPS)) / FPS
wave = 88 * np.sin(2 * np.pi * 5.7 * t)


def ref(x):
    return S(
        hz=440 * np.exp2(x / 1200),
        pitch_hop=1 / FPS,
        level_hop=1 / FPS,
        levels=-25 + 2 * np.sin(t * 30),
        level_start=0.0,
    )


@pytest.mark.parametrize(
    "x",
    [
        wave * 0.10,
        170 * t - 75,
        (t > 0.4) * 110,
        86 * np.sign(wave),
        np.where((t > 0.4) & (t < 0.5), np.nan, wave),
        np.zeros_like(t),
        np.where(t > 0.6, 1200.0, wave),
    ],
)
def test_reject_unconfirmed(x):
    r = ref(x)
    assert oscillation(r.hz, 440, r.levels, None) is None


def test_recover_without_inventing_pitch():
    r = ref(wave)
    m = dict(t_on=0.0, midi=69)
    old = extract(r, 1, m, 1, wave)
    x = extract(r, 1, m, 1, wave, verify=oscillation)
    assert x and (not old or max(abs(old.cents)) <= 35)
    assert 40 < max(abs(x.cents)) < 96
    assert np.corrcoef(x.cents, wave[: len(x.cents)])[0, 1] > 0.97
    assert extract(r, 1, m, 1, -wave, verify=oscillation) is None
    assert oscillation(r.hz, 440, r.levels, None) > 0.9


def edge(width=0.12, hole=False, dip=False, sign=1):
    r = ref(sign * 200 * np.clip((t - 0.5) / width + 0.5, 0, 1))
    if hole:
        r.hz[125] = 0
    if dip:
        r.levels[125] -= 26
    return transition(
        r,
        dict(t_on=0.0, dur=0.5, midi=69),
        1,
        dict(t_on=0.5, dur=0.4, midi=69 + sign * 2),
    )


def test_transitions():
    assert edge(hole=True) is None and edge(dip=True) is None
    assert edge(0.008).span is None and edge(0.055).span is None
    for s in [1, -1]:
        z = edge(sign=s).span
        assert z[0] == 1 and z[-1] == 0 and np.all(np.diff(z) <= 0)


def test_context_transposes_rests_and_suppresses_repetition():
    e = Evidence.__new__(Evidence)
    e.model = S(choose=lambda *a: 1, reset=lambda: None)
    e.edges = [edge()]
    e.slides = [e.edges[0]]
    for key in (44, 61, 80):
        e.reset()
        p = S(last_pitch=key, last_on=0.5, last_off=None)
        e.choose(p, None, key + 2, 83, 1)
        assert e.selected.span is not None
        e.last_slide = 0.7
        e.choose(p, None, key + 2, 83, 1)
        assert e.selected.span is None
        e.choose(p, None, key - 2, 83, 1)
        assert e.selected is None
        p.last_off = 0.8
        e.choose(p, None, key + 2, 83, 1)
        assert e.selected is None
        e.choose(p, None, key + 2, 83, 2.2)
        assert e.last_slide is None and e.selected is None
