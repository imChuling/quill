"""Loudness leveling for finished renders, shared by the desktop piano roll, exports and the web render service.

Peak normalization leaves timbres with sharp attacks about 10 dB quieter than sustained ones. level() measures
integrated loudness (ITU-R BS.1770: K-weighting, 400 ms blocks, absolute and relative gates) and scales the render to a
target, then caps the gain so the peak stays under the ceiling. No limiter: a render too spiky for the target comes out
a little quieter instead of distorted.
"""

from __future__ import annotations

import numpy as np

TARGET_LUFS = -18.0  # leaves room under the ceiling for plucked attacks and sits near the level of live playing
PEAK_CEILING = 0.9


def _k_weight(y: np.ndarray, sr: int) -> np.ndarray:
    """BS.1770 K-weighting: a +4 dB high shelf near 1.7 kHz, then a 38 Hz high-pass, designed for this sample rate."""
    from scipy.signal import lfilter

    def biquad(f0, q, gain_db=None):
        k = np.tan(np.pi * f0 / sr)
        if gain_db is None:  # high-pass
            a0 = 1.0 + k / q + k * k
            return np.array([1.0, -2.0, 1.0]) / a0, np.array([1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0])
        vh = 10.0 ** (gain_db / 20.0)
        vb = vh**0.4996667741545416
        a0 = 1.0 + k / q + k * k
        b = np.array([vh + vb * k / q + k * k, 2.0 * (k * k - vh), vh - vb * k / q + k * k]) / a0
        return b, np.array([1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0])

    b, a = biquad(1681.974450955533, 0.7071752369554196, 3.999843853973347)
    y = lfilter(b, a, y)
    b, a = biquad(38.13547087602444, 0.5003270373238773)
    return lfilter(b, a, y)


def integrated_lufs(y: np.ndarray, sr: int) -> float:
    """Integrated loudness in LUFS (mono). -inf for silence or audio shorter than one 400 ms block."""
    y = np.asarray(y, np.float64)
    if y.ndim > 1:
        y = y.mean(axis=1)
    block, hop = int(0.4 * sr), int(0.1 * sr)
    if len(y) < block:
        return float("-inf")
    z = _k_weight(y, sr) ** 2
    c = np.concatenate(([0.0], np.cumsum(z)))
    starts = np.arange(0, len(y) - block + 1, hop)
    ms = (c[starts + block] - c[starts]) / block
    lk = -0.691 + 10.0 * np.log10(ms + 1e-12)
    keep = ms[lk > -70.0]  # absolute gate
    if not len(keep):
        return float("-inf")
    rel = -0.691 + 10.0 * np.log10(keep.mean()) - 10.0  # relative gate: 10 LU under the absolute-gated mean
    keep = keep[-0.691 + 10.0 * np.log10(keep + 1e-12) > rel]
    return float(-0.691 + 10.0 * np.log10(keep.mean())) if len(keep) else float("-inf")


def level(y: np.ndarray, sr: int, target_lufs: float = TARGET_LUFS, ceiling: float = PEAK_CEILING) -> np.ndarray:
    """Scale a render to the target loudness with its peak under the ceiling. Silence is returned unchanged; audio too
    short to measure falls back to peak normalization."""
    y = np.asarray(y, np.float64)
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak < 1e-9:
        return y.astype(np.float32)
    gain = ceiling / peak
    lufs = integrated_lufs(y, sr)
    if np.isfinite(lufs):
        gain = min(gain, 10.0 ** ((float(target_lufs) - lufs) / 20.0))
    return (y * gain).astype(np.float32)
