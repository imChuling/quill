"""Neural post-render processing: spectral tilt + algorithmic reverb. Shared by desktop and web so the same knob gives the same sound."""

from __future__ import annotations

import numpy as np


def apply_reverb(y: np.ndarray, sr: int, wet: float) -> np.ndarray:
    """The Reverb knob (0 to 1): a room from a decaying filtered-noise impulse response (apply_room).

    Until December 2026 this was six feedback comb filters (29 to 79 ms). Their echo density, about 120 per second,
    is far below the 1,500 to 2,000 per second at which a reverb tail sounds smooth, so sustained partials that fell
    on a comb peak rang metallic. The knob keeps its range: the reverb time grows from 1.2 to 3.0 s with it, and the
    reverb's energy share of the mix is 0.6 times the knob, at most one half.
    """
    wet = float(wet)
    if wet <= 0.01:
        return y
    return apply_room(y, sr, min(0.5, 0.6 * wet), rt60=1.2 + wet * 1.8)


def apply_comb_reverb(y: np.ndarray, sr: int, wet: float) -> np.ndarray:
    """The earlier comb-filter reverb, kept for comparison (see apply_reverb)."""
    from scipy.signal import fftconvolve

    wet = float(wet)
    if wet <= 0.01:
        return y
    rt60 = 1.2 + wet * 1.8
    ir_len = int(sr * rt60)
    ir = np.zeros(ir_len, np.float64)
    ir[0] = 1.0
    for delay_ms in [29, 37, 43, 53, 67, 79]:
        d = int(delay_ms * sr / 1000)
        n_echoes = ir_len // d
        for k in range(1, n_echoes):
            ir[k * d] += 0.6**k * (0.7 + 0.3 * np.sin(k * 0.7))
    ir /= np.max(np.abs(ir)) + 1e-12
    reverb = fftconvolve(y, ir, mode="full")[: len(y)]
    return y * (1.0 - wet) + reverb * wet


def apply_tilt(y: np.ndarray, sr: int, brightness: float) -> np.ndarray:
    """First-order spectral tilt (brightness 0.5=pass-through, >0.5 boosts highs, <0.5 boosts lows)."""
    from scipy.signal import butter, sosfilt

    tilt = (float(brightness) - 0.5) * 2.0
    if abs(tilt) < 0.02:
        return y
    sos = butter(1, 1200.0 / (sr / 2.0), btype="high", output="sos")
    hi = sosfilt(sos, y)
    return y + tilt * 0.85 * (hi if tilt > 0 else (y - hi))


def apply_room(y: np.ndarray, sr: int, wet: float, rt60: float = 1.6, predelay_ms: float = 14.0, seed: int = 0) -> np.ndarray:
    """Room reverb from an exponentially decaying noise impulse response, with highs decaying faster than lows.

    Used by apply_reverb (the Reverb knob); the comb-filter design it replaced is apply_comb_reverb.
    wet is the share of reverb energy in the mix (0 = dry). Not used by the paper; the knob defaults to 0.
    """
    from scipy.signal import butter, fftconvolve, sosfilt

    wet = float(wet)
    if wet <= 0.01:
        return y
    rng = np.random.default_rng(seed)
    n = int(sr * rt60 * 1.2)
    t = np.arange(n) / sr
    edges = [0.0, 500.0, 2000.0, 6000.0, sr / 2.0 - 1.0]
    rts = [rt60 * 1.15, rt60, rt60 * 0.7, rt60 * 0.4]  # air and walls absorb highs first
    ir = np.zeros(n)
    for (lo, hi), rt in zip(zip(edges[:-1], edges[1:]), rts):
        noise = rng.standard_normal(n)
        if lo <= 0:
            sos = butter(4, hi / (sr / 2), btype="low", output="sos")
        else:
            sos = butter(4, [lo / (sr / 2), min(hi / (sr / 2), 0.999)], btype="band", output="sos")
        ir += sosfilt(sos, noise) * np.exp(-6.91 * t / rt)
    fade = min(n, int(0.004 * sr))
    ir[:fade] *= np.linspace(0, 1, fade)  # soft onset, no click
    d = int(predelay_ms * sr / 1000)
    ir = np.concatenate([np.zeros(d), ir])
    rev = fftconvolve(y, ir, mode="full")[: len(y)]
    e_dry = np.sqrt(np.mean(y**2)) + 1e-12
    e_rev = np.sqrt(np.mean(rev**2)) + 1e-12
    rev = rev * e_dry / e_rev
    return np.sqrt(1.0 - wet) * y + np.sqrt(wet) * rev
