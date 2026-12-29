import numpy as np
from types import SimpleNamespace as S
import pytest
from desktop.fidelity import (
    turns,
    glide,
    connection,
    guarded_attack,
    ripple,
    attack_support,
    protect,
    FPS,
)


@pytest.mark.parametrize("rate,depth", [(4.5, 15), (5.4, 22), (6.3, 62), (7.2, 34)])
def test_period_and_depth(rate, depth):
    t = np.arange(round(1.5 * FPS)) / FPS
    # A mild crescendo, evolving pitch centre and deliberately asymmetric turn.
    phase = 2 * np.pi * t * rate
    raw = (np.sin(phase) + 0.09 * np.sin(phase * 2.0)) * (0.9 + 0.08 * t) * depth + 15 * t
    tr = turns(raw)
    assert tr and abs(FPS / tr.period - rate) < 0.18
    assert abs(tr.depth - depth) < 0.28 * depth
    assert abs(tr.motion[-1] - tr.motion[-tr.period]) < 0.25 * depth
    assert turns(raw + 130).period == tr.period


def test_negative_and_sparse_controls():
    t = np.arange(round(1.5 * FPS)) / FPS
    for x in (
        np.zeros_like(t),
        20 * t,
        50 * np.exp(-(((t - 0.3) / 0.13) ** 2)),
        50 * np.sign(np.sin(30 * t)),
        t * np.nan,
        t[:12],
    ):
        assert turns(x) is None
    assert attack_support(None) == 0
    for bad in [
        None,
        {},
        dict(attack_support="hi"),
        dict(attack_support=np.inf),
        dict(attack_support=-1),
    ]:
        assert guarded_attack(bad) == 0


def test_shoulders_follow_observed_motion_and_never_cross_unvoiced_gap():
    time = np.arange(0, 1, 0.005)
    u = 1 / (1 + np.exp(-52 * (time - 0.5)))
    for delta in (-2, 3):
        event = S(source=69.0, time=0.5, step=delta, width=0.12, span=np.ones(10))
        ref = S(hz=440 * np.exp2(delta * u / 12), pitch_hop=0.005)
        path = glide(event, ref)
        assert path[0] == 1 and path[-1] == 0 and np.max(np.diff(path)) <= 0
        assert 0.06 < np.count_nonzero((path > 0.1) & (path < 0.9)) / FPS < 0.11
        ref.hz[100] = 0
        assert glide(event, ref) is None


def test_bypass_and_join_guard():
    ctl = (np.ones(120) * 440, None, FPS)
    for kind, manual in [("impact", False), ("pulsed", False), ("sustain", True)]:
        g = S(local_kind=kind, linked={"row": 0})
        assert ripple(g, ctl, None, 69, S(manual=manual), 1) is ctl
    g = S(
        fidelity_join=True,
        tech_join=(1, 2.0, 0.04),
        linked={},
        boundary=S(strength=1.0, goal=np.zeros(200)),
    )
    y = np.zeros(7000)
    connection(y, 44100, g, 0.02)
    assert not np.any(y)
    t = np.arange(7000) / 44100
    y = 0.15 * np.sin(2 * np.pi * 440 * t) * np.clip(t / 0.08, 0.25, 1)
    orig = y.copy()
    connection(y, 44100, g, 0.02)
    assert 0 < g.linked["dip_trim_db"] <= 2.45
    np.testing.assert_array_equal(y[5000:], orig[5000:])


def test_one_cycle_source_wins_without_adding_to_the_old_pitch():
    t = np.arange(400) / FPS
    x = 18 * np.sin(2 * np.pi * 5 * t)
    tr = turns(x)
    player = S(motion_index=S(turns={0: tr}), techniques=S(waves={0: S(rate=5.0)}))
    d = S(manual=False, wave=0, depth=18.0, delay=0.16, scoop=None)
    g = S(local_kind="sustain", linked={"row": 4}, previous=67, tech_slide=(8, 0.12))
    current = 440 * np.exp2(27 * np.sin(2 * np.pi * 7 * t) / 1200)
    f = ripple(g, (current, None, FPS), player, 69, d, 1)[0]
    cents = 1200 * np.log2(f / 440)
    np.testing.assert_allclose(f[t < 0.16], current[t < 0.16])
    assert np.max(abs(cents)) <= 35
    assert g.linked["turn_row"] == 0 and abs(g.tech_vibrato[1] - 5.0) < 0.15


def test_receiver_confidence_fades_out():
    import torch
    from desktop.acoustics import FPS as fps

    g = S(phase_response=torch.ones((round(fps), 18)), linked={})
    protect(g, 0.0)
    assert not g.phase_response[: round(0.08 * fps)].any()
    assert g.phase_response[round(0.2 * fps) :].min() == 1
