from types import SimpleNamespace as NS
from dataclasses import replace
import numpy as np
import pytest
from desktop.intent import attribute, context, affinity, Local, Intent, quiet_profile
from desktop.gesture_shape import Path
from desktop.technique_policy import Decision


def test_pitch_lock_and_transposed_repetition():
    a = {
        0: (-4, 0.40, 67, 0.06),
        1: (-4, 0.40, 67.2, 0.07),
        2: (4, 0.45, 71, 0.045),
        3: (-5, 0.27, 73, 0.095),
    }
    assert attribute(a) == {0: "ambiguous", 1: "ambiguous", 2: "ambiguous", 3: "note-like"}
    a[4] = (-5, 0.39, 70, 0.07)
    assert attribute(a)[0] == "portable"
    assert attribute(a) == attribute({i: (s, t, m + 11, h) for i, (s, t, m, h) in a.items()})


def test_identifiability_limit():
    # Identical observed notes, divergent intentions have identical predictions.
    events = {i: (-4, 0.45, 62 + 3 * i, 0.06) for i in range(4)}
    assert set(attribute(events).values()) == {"portable"}


def test_fast_query():
    rng = np.random.default_rng(874)
    x = rng.normal(size=(269, 4))
    y = (x > 0).astype(float)
    y[::5, 1] = np.nan
    m = Local.fit(x, y)
    assert min(m.gain) > 0.3
    for q in x[:14]:
        p, w = m.predict(q)
        np.testing.assert_allclose(w, affinity(x, q), rtol=1e-12)
        assert ((p >= 0) & (p <= 1)).all()


def test_sparse_opportunities_and_no_false_plain():
    x = np.array([context(i % 2, 0.23) for i in range(8)])
    y = np.full((8, 4), np.nan)
    y[:3, 3] = [1, 0, 1]
    m = Local.fit(x, y)
    np.testing.assert_allclose(m.mean, [0, 0, 0, 2 / 3])
    assert not m.gain.any()


@pytest.mark.parametrize(
    "role,allow,play",
    [
        ("ambiguous", False, False),
        ("note-like", False, False),
        ("portable", False, True),
        ("ambiguous", True, True),
        ("glide", False, True),
    ],
)
def test_transfer_and_manual_priority(role, allow, play):
    x = np.array([context(-4, 0.35) for _ in range(7)])
    model = Local.fit(x, np.ones((7, 4)))
    policy = Intent(model, tuple(range(7)), {1: role}, {1: 0})
    shape = Path("glide" if role == "glide" else "ornament", 0.14, 0.50, 0.08, 0.03)
    p = NS(
        last_on=0.1,
        last_off=None,
        gates=NS(shapes={1: shape}),
        pending_shape=(1, shape, np.zeros(3)),
        vocabulary=NS(rows={1: (-4, 0.0, 0.0)}),
    )
    d = Decision((), None, 1, 3, 0, 0.14, 5, 0, False)
    manual = replace(d, manual=True)
    assert policy.choose(p, manual, 66, 62, 0.45, 0, allow) is manual
    assert policy.choose(p, d, -1, 62, 0.45, 0, allow) is d
    out = policy.choose(p, d, 66, 62, 0.45, 0, allow)
    assert out.join == 3 and bool(out.slide) == play and bool(p.pending_shape) == play
    if play:
        assert 0 < out.travel < 0.14
    else:
        assert p.intent_trace["withheld"] == "score-risk"


def test_attack_nan_and_unreliable_interior():
    f = np.tile(440 * np.exp2(7 * np.sin(np.arange(350) * 2 * np.pi * 5.5 / 250) / 1200), 3)
    bank = NS(
        reference=NS(hz=f, pitch_hop=0.004),
        meta=[dict(t_on=i * 1.4, dur=1.3, midi=69) for i in range(3)],
    )
    f[1] = np.nan
    assert quiet_profile(bank)[1] == 3
    f[200] = np.nan
    assert quiet_profile(bank) is None


def test_late_path_does_not_undo_score_guard():
    from desktop.intent import check_linked, annotate
    from dataclasses import make_dataclass

    Event = make_dataclass("Event", ["row", "span", "rise"])
    orig = Event(5, [0.5, 0.5], 0.08)
    r = NS(selected=orig)
    p = NS(intent=NS(roles={5: "ambiguous"}))
    d = Decision((), None, None, 3, 0, 0, 1, 0, False)
    check_linked(p, r, replace(d, manual=True), False)
    assert r.selected is orig
    check_linked(p, r, d, False)
    assert r.selected.span is None and r.selected.rise == orig.rise
    assert p.intent_trace["withheld"] == "score-risk"
    r.selected = orig
    p.intent_trace = None
    check_linked(p, r, d, True)
    assert r.selected is orig
    g = NS(linked={"voiced_slide": 5}, tech_slide=True)
    annotate(p, g)
    assert g.linked["path_kind"] == "ornament" and not hasattr(g, "tech_slide")
