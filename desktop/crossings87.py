"""Second pitch observation on a short acoustic window, at Capture time."""

import numpy as np
from scipy.fft import rfft, irfft
from scipy.signal import resample_poly
from math import gcd


def crossings(x, sr, rows, ref, hop):
    """Return only pitch observations in Hz. Missing evidence stays missing."""
    out = np.full((len(rows), 101), np.nan, np.float32)
    if not len(ref) or not len(x):
        return out
    if x.ndim == 2:
        x = x.mean(1)
    rate = 12000
    g = gcd(rate, sr)
    x = resample_poly(x, rate // g, sr // g)
    for i, row in enumerate(rows[:512]):
        if not i:
            continue
        start = row["t_on"]
        t = start + np.arange(-50, 51) / 250
        guide = np.interp(t / hop, np.arange(len(ref)), ref)
        ok = np.isfinite(guide) & (guide >= 85) & (guide < 1500)
        if not ok.any():
            continue
        lag = rate / np.where(ok, guide, 440)
        half = max(150, round(2 * lag.max()))
        centers = np.round(rate * t).astype(int)
        ok &= (centers >= half) & (centers + half <= len(x))
        if not ok.any():
            continue
        a = x[centers[ok, None] + np.arange(-half, half)]
        w = np.hanning(2 * half)

        def ac(v):
            return irfft(abs(rfft(v, 4 * half)) ** 2)[..., :half]

        r = ac((a - a.mean(axis=1, keepdims=True)) * w) / ac(w)
        m = lag[ok, None]
        mask = (np.arange(half) >= m * 0.78) & (np.arange(half) <= m * 1.27)
        j = np.argmax(np.where(mask, r, -np.inf), axis=1)
        k = np.arange(len(j))
        u, v, z = (r[k, j + d] for d in (-1, 0, 1))
        keep = (r[:, 0] > 1e-9) & (v > r[:, 0] * 0.67) & (v > u) & (v > z)
        q = j + 0.5 * (u - z) / np.minimum(u - 2 * v + z, -1e-14)
        out[i, np.flatnonzero(ok)[keep]] = rate / q[keep]
    return out


def corroborate(hz):
    """Estimate actual duration of the middle 20–80 percent of a crossing."""
    raw = np.asarray(hz, float)
    good = np.isfinite(raw) & (raw > 0)
    if good[:29].sum() < 12 or good[-29:].sum() < 12:
        return None
    p = np.full_like(raw, np.nan)
    p[good] = 12 * np.log2(raw[good] / 440)
    a, b = np.nanmedian(p[:29]), np.nanmedian(p[-29:])
    if abs(a - b) < 1.1:
        return None
    u = (p - a) / (b - a)
    t = np.flatnonzero((u > 0.18) & (u < 0.82) & (np.abs(np.arange(len(p)) - 50) < 34))
    # A stationary, pitched middle step cannot be explained by a glide.
    if len(t) >= 15:
        for start in t:
            a = u[start : start + 15]
            if (
                len(a) == 15
                and np.isfinite(a).all()
                and 0.20 < a.mean() < 0.80
                and np.ptp(a) < 0.065
            ):
                return 0.0
    if not len(t):
        return 0.0
    return float(max(map(len, np.split(t, np.flatnonzero(np.diff(t) > 3) + 1))) / 250)
