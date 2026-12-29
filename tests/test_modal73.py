import numpy as np
import pytest
from desktop.modal73 import Bank, learn
from ui.bridge_session import clean_session


def impacts(ratio, keys=(480,) * 6, s=24000):
    t = np.arange(int(s * 0.48)) / s
    signals = [np.zeros(s // 10)]
    for h in keys:
        signals.append(
            0.5 * np.sin(2 * np.pi * h * t) * np.exp(-6 * t)
            + 0.12 * np.sin(2 * np.pi * ratio * h * t) * np.exp(-14 * t)
        )
    return np.concatenate(signals)


def test_mode_recovery():
    spec = learn(impacts(2.54), 24000)
    assert spec
    r, g, d, hits = Bank(spec).modes[0] + (spec["modes"][0][3],)
    assert abs(r - 2.54) < 0.035 and 0.09 < g < 0.3 and 4 < d < 13 and hits >= 3


def test_harmonic_or_melodic_or_too_few():
    assert learn(impacts(3), 24000) is None
    assert learn(impacts(2.54, [320, 440, 520, 710, 400, 620]), 24000) is None
    assert learn(impacts(2.54, [480, 480]), 24000) is None


@pytest.mark.parametrize("bad", [np.zeros(30000), np.ones(8), np.full(30000, np.nan)])
def test_no_support(bad):
    assert learn(bad, 24000) is None


def test_phase_continuity_and_midi():
    sr = 24000
    x = np.sin(2 * np.pi * 440 * np.arange(sr) / sr) * 0.08
    b = Bank(dict(version=1, modes=[[2.54, 0.2, 6, 5]]))
    y = b.mix(x, sr, 69, 92, 1.0)
    z = b.mix(x[:3840], sr, 69, 92, 1.0)
    assert np.array_equal(y[:3400], z[:3400])
    assert np.array_equal(y[15500:], x[15500:])
    assert abs(abs(np.fft.rfft(y - x)).argmax() - 440 * 2.54) < 2
    assert np.max(abs(b.mix(x, sr, 69, 40, 0.68) - x)) < np.max(abs(y - x))
    assert np.array_equal(b.mix(x, sr, 127, 100, 1), x)
    assert not b.mix(np.zeros_like(x), sr, 60, 127, 1).any()


def test_bad_asset_old_session():
    assert not Bank(None).modes
    assert not Bank(
        dict(
            version=1, modes=[[2.5, np.nan, 6, 5], [2.5, 0.3, 2, 1], [3, 0.1, 5, 6], {}]
        )
    ).modes
    assert "modal_response" not in clean_session({"modal_response": "true"})
    assert "modal_response" not in clean_session({})
    assert clean_session({"modal_response": True})["modal_response"]
