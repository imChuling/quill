"""Local DDSP match, independent of licensed checkpoints and recordings."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from desktop.match import calibrate, partials
from desktop.performance import matched_gesture, matched_vibrato
from neural.ddsp import DDSP
from tests.test_follow_take import capture, play


def test_harmonic_measurements_ignore_level_and_silence():
    rate = 16000
    t = np.arange(rate) / rate
    audio = np.sin(2*np.pi*250*t) + .5*np.sin(2*np.pi*500*t)
    args = (rate, np.full(200, 250.), .005, [{"dur": 1., "t_on": 0.}], 16, 7200)
    f, a = partials(audio, *args)[0]
    assert f == 250 and a[1]/a[0] == pytest.approx(.5, abs=.01)
    assert np.allclose(a, partials(.05*audio, *args)[0][1])
    with pytest.raises(ValueError, match="stable"):
        partials(audio*0, *args)


def test_match_is_bounded_and_only_calibrates_supported_biases():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1)
        model = DDSP().eval()
    before = {k: v.clone() for k,v in model.state_dict().items()}
    v = np.array([1., .5, .2, .1, .02])
    sample = (330., v / np.linalg.norm(v))
    stats = calibrate(model.dec, [sample, (300., sample[1][:4]), sample], sample)
    assert stats["error_db_after"] < stats["error_db_before"]
    for k, after in model.state_dict().items():
        if k == "dec.out.bias":
            delta = (before[k] - after).abs()
            assert 0 < delta.max() <= 1.601
            assert not delta[0] and not delta[6:].any()
        else:
            assert torch.equal(before[k], after)


def test_midi_pitch_centres_wide_vibrato_without_changing_rate():
    t = np.arange(250) / 250
    offset = (30 + 115*np.sin(2*np.pi*6*t)) / 1200
    ctl = (np.ones(250), 1, 250., None, None, None, (100, 1., 0))
    for key in (57, 69, 81):
        f = matched_vibrato(offset, key, 1., ctl)[0]
        cents = 1200*np.log2(f / (440 * 2**((key-69)/12)))
        assert abs(cents.mean()) < 4 and 35 < abs(cents).max() < 80
        assert np.argmax(abs(np.fft.rfft(cents))) == 6


def test_matched_gesture_retains_native_amplitude_contrast():
    p = capture()
    ctl = play(p, 0)
    g = matched_gesture(p, 1., -1, 0., ctl)
    wave = np.sin(np.arange(4096)/7)
    assert np.allclose(g.shape(wave, 16000, 250), 2*g.shape(.5*wave, 16000, 250))
    assert np.isfinite(g.drive(64, (np.zeros(10), np.ones(10)*6))).all()


def test_missing_model_leaves_library_untouched(monkeypatch):
    from desktop.capture_pairs import save_capture
    from neural import neural_take
    monkeypatch.setattr(neural_take, "available_instruments", lambda: [])
    result = save_capture(SimpleNamespace(_capture_source=()), "A", match=True)
    assert not result["ok"] and "Save Both" in result["msg"]


def test_quick_key_recovers_before_the_next_note():
    def gesture(interval):
        p = capture()
        play(p, 0)
        ctl = play(p, interval, joined=True)
        p.key_history = ("ddsp:A", 69, 0., None, None)
        p.phrase.edges[p.row] = (16., .060, 0.)
        return matched_gesture(p, 1., 69, interval, ctl)

    short, long = gesture(.21), gesture(.49)
    assert short.db[18] > long.db[18] + 4
    np.testing.assert_allclose(short.db[80:], long.db[80:])
    np.testing.assert_allclose(short.release, long.release)
