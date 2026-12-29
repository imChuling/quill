"""0.69 selection and source integrity. No audio devices."""

from types import SimpleNamespace as Obj
import numpy as np
import pytest
from desktop.choice69 import Choice, fit_policy, stable, read_policy
from ui.bridge_session import clean_session


def model(onsets=(0.2, 0.2), lens=None):
    items = {
        i: Obj(end=d, entry=e)
        for i, (d, e) in enumerate(zip(lens or [1.2] * len(onsets), onsets))
    }
    return Choice(
        Obj(
            items=items,
            targets={},
            rows=list(items),
            timing=Obj(cues=np.zeros((len(items), 2))),
        ),
        None,
    )


q = Obj(step=0, pace=0)


def test_interrupted_note_does_not_consume_gesture():
    m = model()
    assert m.select(q)[0] == 0
    m.settle(0.25)
    assert m.select(q)[0] == 0
    m.settle(0.36)
    assert m.select(q)[0] == 1
    m.reset()
    assert m.select(q)[0] == 0


def test_no_mandatory_alternation_and_no_empty_gesture():
    m = model((0.2,))
    for _ in range(4):
        assert m.select(q)[0] == 0
        m.settle(1.0)
    assert model((np.inf,)).select(q) is None
    assert model(()).select(q) is None


def test_earlier_duration_only_matters_if_observed():
    rows = [
        dict(cue=(0, 0), entry=0.32, end=0.52),
        dict(cue=(1, 1), entry=None, end=1.0),
    ] * 4
    a = fit_policy(rows)
    b = fit_policy(rows + [dict(cue=(4, -1), entry=None, end=0.25)] * 100)
    assert np.allclose(a, b)


def test_learns_context_and_keeps_output_finite():
    rows = [
        dict(cue=(2, -1), entry=0.21, end=1.1),
        dict(cue=(-2, 0.8), entry=None, end=1.1),
    ] * 32
    m = model((0.2, 0.85))
    m.beta = fit_policy(rows)
    assert m.select(Obj(step=2, pace=-1))[0] == 0
    assert m.select(Obj(step=-2, pace=0.8))[0] == 1
    assert np.isfinite(m.score((4, 0.1))[1]).all()


@pytest.mark.parametrize(
    "kind,ok",
    [("fm", True), ("flat", True), ("change", False), ("gap", False), ("glitch", True)],
)
def test_guard(kind, ok):
    t = np.arange(120) * 0.01
    hz = 440 * 2 ** (
        (90 * np.sin(t * 2 * np.pi * 5) if kind == "fm" else np.zeros(len(t))) / 1200
    )
    if kind == "change":
        hz[40:82] *= 2 ** (1 / 12)
    if kind == "gap":
        hz[41:62] = np.nan
    if kind == "glitch":
        hz[61] = 0
    assert stable(dict(t_on=0, midi=69), Obj(hz=hz, pitch_hop=0.01), Obj(end=1.1)) == ok


def test_missing_or_malformed_prior(tmp_path, monkeypatch):
    from neural import neural_take

    monkeypatch.setattr(neural_take, "USER_STYLES_DIR", tmp_path / "user_styles")
    assert read_policy() is None
    (tmp_path / "choice69.json").write_text('{"schema":"choice69-a","weights":[[1]]}')
    assert read_policy() is None
    assert clean_session({"action_choice": False})["action_choice"] is False
    assert "action_choice" not in clean_session({"action_choice": "true"})
