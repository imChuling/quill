"""Receiver independence, manual control, and no second synthetic attack."""

from types import SimpleNamespace as S
import numpy as np
import pytest
from desktop.unified_drive import ExcitationBank, apply
from desktop.labels import choose_label
from desktop.technique_policy import Decision


def fixture(level=-19, voiced=True, kind="pulsed", secondary=False):
    t = np.arange(0, 2.0, 0.005)
    u = np.round(t % 0.5, 4)
    z = level - np.maximum(0.0, 0.055 - u) * 240 - np.maximum(0.0, u - 0.105) * 66
    if secondary:
        z[u > 0.25] = level
    ref = S(
        pitch_hop=0.005,
        hz=np.full(len(t), 440.0 * voiced),
        level_hop=0.005,
        level_start=0.0,
        levels=z,
    )
    notes = [dict(t_on=0.5 * i, midi=69.0, dur=0.405, level_db=level) for i in range(4)]
    return ExcitationBank.fit(S(meta=notes, reference=ref), S(profiles={kind: None}, events=[]))


def play(bank, kind="pulsed", strength=1.0, fall=0):
    g = S(
        local_kind=kind, boundary=S(goal=np.zeros(500), interval=0.31), previous=-1, fall_db_s=fall
    )
    apply(bank, g, 1, 62, 87, 250.0, strength)
    return g


def test_relative_and_no_retrigger():
    bank = fixture()
    a, b = play(bank), play(fixture(-29))
    assert a.linked["renewal"] > 0.65
    assert np.allclose(a.boundary.goal, b.boundary.goal)
    x = a.boundary.goal
    assert x[0] == 0.0 and min(x) < -1.0 and min(x) >= -5.2
    assert np.all(x[140:] == 0.0)
    assert np.max(abs(np.diff(x))) < 1.0
    assert not bank.events[0].curve.flags.writeable


def test_no_second_attack():
    e = fixture(secondary=True).events[1]
    assert 0.18 < 0.005 * len(e.curve) < 0.26


def test_impact_no_pitch_and_strength():
    assert fixture(kind="impact") is None and fixture(voiced=False) is None
    for opts in [dict(fall=10), dict(kind="impact"), dict(strength=0)]:
        g = play(fixture(), **opts)
        assert not hasattr(g, "linked")
        assert not np.any(g.boundary.goal)


def test_known_transition_and_missing():
    b = fixture()
    e, off = b.select(2, dict(motion_at=0.53), True, 0.32, 2, 80)
    assert e.row == 1 and off == pytest.approx(0.03)
    assert b.select(2, dict(motion_at=0.83), True, 0.32, 2, 80)[0] is None


@pytest.mark.parametrize(
    "label,wheel,expected",
    [
        (None, None, True),
        ("plain", None, False),
        ("slide", None, False),
        (None, 1.0, False),
        (None, 0.0, False),
    ],
)
@pytest.mark.parametrize("mode", ["label_unified", "label_gesture", "label_factor61", "label_intent60", "label_grace60", "label_shape59", "label_course", "label_residual", "label_residual_context", "label_stable", "label_contour56", "label_evolution", "label_context", "label_chain", "label_sequence"])
def test_implicit_plain_only(monkeypatch, label, wheel, expected, mode):
    plan = Decision((0, 0, 0), None, None, None, 0, 0, 0, 0, True)
    monkeypatch.setattr("desktop.labels._choose_label", lambda *a: (plan, None, -1))
    p = S(
        last_on=None,
        last_off=None,
        linked=None,
        excitation_bank=fixture(),
        local_drive=S(select=lambda *a: "pulsed"),
    )
    b = S(_technique_mode=mode, _live_player=p, _live_vib=wheel)
    actual = choose_label(b, 62, 86, -1, "pluck", 0.0, label)[0]
    assert actual.unified is expected


def test_refine_once_with_uncropped_behavior(monkeypatch):
    from desktop.excitation_window import retry, stable_span
    import analysis.harmonic

    sr = 44100
    y = np.sin(2 * np.pi * 440 * np.arange(sr * 2) / sr)
    times = np.arange(0.0, 2.0, 0.005)
    hz = np.where((times > 0.48) & (times < 1.12), 440.0, np.nan)
    assert stable_span(np.full_like(times, np.nan), times, 2.0) is None
    assert stable_span(220.0 * np.exp2(np.arange(len(times)) % 2), times, 2.0) is None
    assert stable_span(hz, times, 0.3) is None
    calls = []

    preview = y * 0.8

    def capture(x, rate, **kwargs):
        assert kwargs["preview_audio"] is preview
        calls.append(kwargs)
        assert rate == sr and abs(len(x) - 0.48 * sr) < 2
        assert kwargs["behavior_audio"] is y and not kwargs["keep_raw"]
        return {"ok": True}

    monkeypatch.setattr(analysis.harmonic, "track_f0", lambda *a, **k: (hz, None, times))
    result = retry(S(_capture_audio=capture), y, sr, "demo", preview)
    assert len(calls) == 1 and result["win_used"] and result["ok"] and "Full take" in result["warn"]
