from types import SimpleNamespace as S
import numpy as np
import pytest
from desktop.transfer import Transfer, context, features
from desktop.linked import Contour
from desktop.labels import choose_label
from desktop.technique_policy import Decision


def fixture():
    x = np.array([context(step, 0.45, None) for step in [2, -2] * 6])
    y = np.array([[4, 0.4, 2, 128, -3, 0, 3], [12, 0.9, 4, 287, 4, 0, 21]] * 6, float)
    return Transfer(np.arange(12), x, y, np.full(12, 0.85))


def play(model, melody, mode="label_transfer"):
    p = S(last_on=None, last_off=None, last_pitch=None)
    out = []
    for i, key in enumerate(melody):
        out.append(model.choose(p, mode, key, 86, i * 0.45))
        p.last_on = i * 0.45
        p.last_pitch = key
    return out


def test_independent_of_absolute_pitch_and_future_keys():
    seq = np.array([69, 71, 69, 67, 65, 66, 67, 68])
    m = fixture()
    full = play(m, seq)
    assert play(m, seq - 11) == full
    assert play(m, seq[:4]) == full[:4]
    assert len(set(full)) > 1


def test_same_distribution_different_placement():
    m = fixture()
    up = np.arange(60, 69, 2)
    down = up[::-1]
    assert play(m, up, "label_palette") == play(m, down, "label_palette")
    assert play(m, up) != play(m, down)
    for sign in (-1, 1):
        w = m.distribution(context(sign * 2, 0.45, None), 86, True)
        assert w.min() > 0 and np.isclose(w.sum(), 1)
        assert (w[0] > w[1]) == (sign == 1)
    rare = m.distribution(np.full(7, 90.0), 86, True)
    np.testing.assert_allclose(rare, m.distribution(None, 86, False))


def test_rests_clear_deficit_and_cue():
    m = fixture()
    play(m, [60, 62, 64, 67, 64])
    p = S(last_on=3.0, last_pitch=60, last_off=3.3)
    result = m.choose(p, "label_transfer", 62, 75, 5.0)
    assert m.prior is None and result == play(fixture(), [72])[0]


def test_soft_recovery_and_no_synthetic_motion():
    c = fixture()
    assert Transfer.fit(None) is None
    assert Transfer.fit(S(nav=S(rows=[]))) is None
    path = Contour(0, 0.0, np.zeros(200), np.zeros(200), np.zeros(200), 0.8)
    assert np.all(features(path, 0.0, 0.0) == 0)
    row = play(c, [69])[0]
    g = S(
        local_kind="sustain",
        linked={"end": 0.8},
        flow_weight=np.ones(200),
        boundary=S(goal=np.zeros(200)),
    )
    a = (np.full(200, 440.0), None, 250.0)
    f = c.realize(g, a, S(extended={}, contours={row: path}), row)
    np.testing.assert_array_equal(f[0], a[0])
    assert not g.boundary.goal.any()
    g.local_kind = "impact"
    assert c.realize(g, a, None, row) is a


@pytest.mark.parametrize(
    "mode",
    ["label_transfer", "label_palette", "label_arc", "label_evidence", "label_motion", "label_identity", "label_response", "label_fidelity", "label_continuous", "label_articulation", "label_unified", "label_gesture", "label_factor61", "label_intent60", "label_grace60", "label_shape59", "label_course", "label_residual", "label_residual_context", "label_stable", "label_contour56", "label_evolution", "label_context", "label_chain", "label_sequence"],
)
def test_explicit_techniques_bypass_policy(monkeypatch, mode):
    from desktop import labels

    plan = Decision((0, 0, 0), None, None, None, 0, 0, 0, 0, False)
    monkeypatch.setattr(labels, "_choose_label", lambda *args: (plan, None, -1))
    q = fixture()
    p = S(
        last_on=None,
        last_off=None,
        last_pitch=None,
        linked=S(recovery=None),
        transfer=q,
        evidence=q,
        motion_index=q,
        local_drive=S(select=lambda *args: "sustain"),
    )
    b = S(_technique_mode=mode, _live_player=p, _live_vib=None)
    assert choose_label(b, 62, 86, -1, "pluck", 0.0, "slide")[0].linked_row is None
    b._live_vib = 1.0
    assert choose_label(b, 62, 86, -1, "pluck", 1.0)[0].linked_row is None
    assert q.last is None
    b._live_vib = None
    assert choose_label(b, 62, 86, -1, "pluck", 2.0)[0].linked_row is not None
