import numpy as np

from desktop.slide_context import SlideMap, compatible, eligible, features
from desktop.sustain_motion import FPS, evolve, sequence, turns
from desktop.technique_policy import cue
from desktop.techniques import MODES
from ui.bridge_session import clean_session


def test_direction_and_coverage():
    x = np.array([cue(i, 0.32) for i in (0, 2, -3, 7, 11, 1)])
    assert compatible(x, np.array([70, 80, -110, 70, 700, -85])).tolist() == [
        False,
        True,
        True,
        False,
        False,
        False,
    ]
    assert not eligible(cue(3, 0.09))
    assert features(x).shape == (6, 12)


def test_no_fabricated_slide():
    x = np.stack([cue(2, 0.42), cue(-3, 0.45)])
    weights = np.zeros(12)
    for lab in [np.zeros(2, bool), np.ones(2, bool)]:
        m = SlideMap(x, lab, weights)

        def choose(joined, step, elapsed):
            return m.select(
                x[0],
                np.array([1.0, 0.5]),
                np.arange(2),
                {0, 1},
                joined,
                elapsed,
                step,
                0.0,
            )[1]

        assert choose(False, 2, 0.42) is None
        assert choose(True, 0, 0.42) is None
        assert choose(True, 10, 0.42) is None
        assert choose(True, 2, 0.09) is None
        assert choose(True, 2, 0.42) == (0 if lab.any() else None)


def test_local_fallback():
    x = np.stack([cue(2, 0.42), cue(-3, 0.45)])
    m = SlideMap(x, np.array([True, False]), None)
    assert m.predict(x[0]) > m.predict(x[1])
    assert clean_session(dict(technique_mode="perform"))["technique_mode"] in MODES


def test_turns_and_causal_continuation():
    t = np.arange(FPS * 2) / FPS
    raw = np.sin(2 * np.pi * 6 * t) * (11 + 6 * t)
    bank = turns(raw, 6.0)
    assert len(bank) >= 6
    cycle = np.sin(2 * np.pi * np.arange(42) / 42) * 15
    full = evolve(cycle, bank, 700)
    assert np.isfinite(full).all() and max(abs(full)) <= 15 * 1.28
    np.testing.assert_allclose(full[:350], evolve(cycle, bank, 370)[:350])
    np.testing.assert_array_equal(evolve(cycle, [], 130), np.resize(cycle, 130))
    assert np.std(full[42:] - full[:-42]) > 0.2
    assert max(abs(np.diff(full))) < 4.0
    assert np.all(sequence(np.arange(10), 1) == 0)
    assert sequence(np.arange(7), 3).tolist() == [0, 1, 2, 1, 0, 1, 2]
