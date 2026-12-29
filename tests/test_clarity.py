"""No recordings, devices or model downloads required."""

from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

from desktop.clarity import Clarity
from neural.ddsp import DDSP


def install(mode="clean", voice="violin"):
    m = DDSP().eval()
    tone = Clarity(voice, m, mode)
    m.dec.register_forward_pre_hook(tone.register)
    m.dec.register_forward_hook(tone)
    return m, tone


@pytest.mark.parametrize("voice,limit", [("violin", 40), ("trumpet", 43), ("glass", 20)])
def test_only_decoder_is_bounded(voice, limit):
    m, tone = install(voice=voice)
    f = torch.linspace(95.0, 160.0, 60).reshape(1, -1, 1)
    old = f.clone()
    seen = []
    m.harm.register_forward_pre_hook(lambda _, args: seen.append(args))
    with torch.inference_mode(), tone.key(0):
        y = m(f, torch.zeros_like(f))
    assert torch.isfinite(y).all() and torch.equal(f, old)
    assert torch.equal(seen[0][0], old)
    h = seen[0][2]
    assert h[..., limit:].count_nonzero() == 0
    assert (h[..., :limit] > 0).any()
    assert tone.state.get() is None


def test_inactive_calibration_and_exception_restore():
    m, tone = install()
    f = torch.full((1, 44, 1), 131.0)
    l = torch.zeros_like(f)
    expected = m.dec(f, l)
    with pytest.raises(RuntimeError):
        with tone.key(0):
            assert not torch.equal(m.dec(f, l)[1], expected[1])
            raise RuntimeError
    assert tone.state.get() is None
    for x, y in zip(m.dec(f, l), expected):
        assert torch.equal(x, y)


def test_noise_limits_keep_attack_and_silent_input():
    m, tone = install()
    f = torch.full((1, 80, 1), 440.0)
    h = torch.ones(1, 80, 60)
    n = torch.full((1, 80, 65), 0.4)

    def target(level):
        return (torch.full_like(f, level), h, n)

    def output(level):
        with tone.key(5):
            tone.register(m.dec, (f, f))
            return tone(m.dec, (f, f), target(level))

    a, p, clean = output(0.4)
    assert torch.isfinite(a).all() and torch.all(clean <= n) and torch.all(clean > 0)
    assert clean[0, 5, -1] > clean[0, -1, -1]
    assert clean[0, 5, 0] < n[0, 5, 0] * 0.1
    assert (output(0.04)[2] < clean).all()
    assert torch.isfinite(output(0.0)[2]).all()
    assert torch.all(n == 0.4) and torch.all(h == 1.0)


def test_sustain_and_new_key_have_separate_contexts():
    m, tone = install()
    f = torch.full((1, 36, 1), 130.0)
    with ThreadPoolExecutor(max_workers=1) as pool:
        with tone.key(7):
            tone.register(m.dec, (f, f))
            assert pool.submit(tone.state.get).result() is None
            assert tone.state.get()[0] == 7
    assert tone.state.get() is None


def test_unknown_mode():
    with pytest.raises(ValueError):
        install("bad")
