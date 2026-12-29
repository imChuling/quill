"""Learn a pitch-relative two-band response on T. Work only on synthesized sustain."""

from functools import lru_cache
import json
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, sosfiltfilt


@lru_cache(maxsize=128)
def split(sr, key):
    return butter(6, 2.45 * 440 * 2 ** ((key - 69) / 12), fs=sr, output="sos")


def bands(y, sr, key):
    k = round(0.01 * sr)
    n = len(y) // k
    z = y[: n * k].reshape(n, k)
    low = sosfiltfilt(split(sr, key), y)[: n * k].reshape(n, k)
    high = z - low

    def power(x):
        return gaussian_filter1d(np.einsum("ij,ij->i", x, x) / k, 2.0)

    a, b, e = power(low), power(high), power(z)
    return (
        low.ravel(),
        a,
        b,
        e,
        10 * np.log10((b + 1e-11) / (a + 1e-11)),
        10 * np.log10(e + 1e-11),
    )


def learn(audio, sr, style, *, dynamics=None):
    with np.load(style, allow_pickle=False) as z:
        notes = json.loads(str(z["meta"]))
    if audio.ndim == 2:
        audio = audio.mean(1)
    rows = []
    for v in notes:
        key = round(v["midi"])
        if v["dur"] < 0.72 or not 32 <= key <= 94 or sr < 12000:
            continue
        w = audio[
            max(0, round(v["t_on"] * sr)) : round((v["t_on"] + min(v["dur"], 3)) * sr)
        ]
        if len(w) < 0.7 * sr:
            continue
        *_, c, d = bands(w, sr, key)
        c, d = c[22:-14], d[22:-14]
        ok = (d > max(-64, np.median(d) - 7)) & (c > -52) & (c < 34)
        if ok.sum() < 24:
            continue
        x = d[ok] - np.mean(d[ok])
        z = c[ok] - np.mean(c[ok])
        if x.std() < 0.14:
            continue
        slope = (x @ z) / (x @ x + 0.04 * len(x))
        residual = np.std(z - slope * x)
        rows.append([slope, residual])
        if dynamics is not None:
            # Relative colour on a rising versus falling envelope at equal level.
            h = velocity(d)[ok]
            h -= h.mean()
            h -= x * ((x @ h) / (x @ x + 1e-8))
            if h.std() > .075:
                dynamics.append(float(h @ (z - slope*x) / (h @ h + .05*len(h))))
        if len(rows) == 64:
            break
    if len(rows) < 3:
        return None
    slope, detail = np.median(rows, 0)
    if not np.isfinite([slope, detail]).all():
        return None
    return dict(
        version=1,
        n=len(rows),
        slope=float(np.clip(slope, -1.8, 2.2)),
        detail=float(np.clip(detail, 0.25, 3.5)),
    )


def profile(row):
    if not isinstance(row, dict) or row.get("version") != 1:
        return None
    try:
        a, b, c = map(float, (row["slope"], row["detail"], row["n"]))
    except (KeyError, ValueError, TypeError):
        return None
    if -1.8 <= a <= 2.2 and 0.25 <= b <= 3.5 and 3 <= c <= 64:
        return a, b, c
    return None


def velocity(db):
    return np.tanh(gaussian_filter1d(db, 3., order=1) * 6)


def render(y, sr, key, spec, strength, motion=None):
    if not 32 <= key <= 94 or len(y) < 0.54 * sr or sr < 12000:
        return y
    slope, detail, count = spec
    key = int(round(key))
    low, a, b, e, c, d = bands(y, sr, key)
    # Anchor on a bounded section of this synthesized key, never the
    # duration played. The 860 ms preview crossfades to the long buffer.
    use = slice(21, min(186, len(d) - 5))
    if np.median(d[use]) < -52:
        return y
    x = d - np.mean(d[use])
    z = c - np.mean(c[use])
    current = np.clip((x[use] @ z[use]) / (0.01 * len(x[use]) + x[use] @ x[use]), -3, 3)
    residual = z - current * x
    scale = np.clip(detail / np.sqrt(np.mean(residual[use] ** 2) + 0.04), 0.75, 1.7)
    n = len(c)
    wet = strength * min(1.0, 0.80 + 0.035 * count)
    t = np.arange(n) * round(0.01 * sr) / sr
    wet = (
        wet
        * (1 - 0.6 * np.clip((t - 1.8) / 1.6, 0, 1))
        * np.clip((t - 0.155) / 0.075, 0, 1)
        * np.clip((d + 53) / 15, 0, 1)
        * np.clip((c + 47) / 13, 0, 1)
    )
    # Avoid exaggerating noise or rejecting weak fundamentals.
    wet *= np.clip((32 - c) / 10, 0, 1) * np.clip((n - 1 - np.arange(n)) / 6, 0, 1)
    delta = wet * np.clip(
        (1.1 * slope - 1.15 * current) * x + (scale - 1) * residual, -5, 5
    )
    if motion is not None:
        h = velocity(d)
        h -= h[use].mean()
        h -= x * ((x[use] @ h[use]) / (x[use] @ x[use] + 1e-8))
        actual = h[use] @ residual[use] / (h[use] @ h[use] + .05*len(h[use]))
        delta = np.clip(delta + wet * np.clip((motion-scale*actual)*h, -2., 2.), -5., 5.)
    ratio = np.exp(gaussian_filter1d(delta, 1.3) * (np.log(10) / 20))
    ratio[-1] = 1.0
    # Complementary split. Include the cross term in local power.
    total = a + b * ratio**2 + (e - a - b) * ratio
    gain = np.sqrt((e + 1e-11) / (total + 1e-11))
    k = round(0.01 * sr)
    pos = np.arange(n * k) / k - 0.5
    idx = np.arange(n)
    out = y.copy()
    out[: len(low)] = y[: len(low)] * np.interp(
        pos, idx, gain * ratio
    ) + low * np.interp(pos, idx, gain * (1 - ratio))
    if len(low) < len(out):
        out[len(low) :] *= gain[-1] * ratio[-1]
    return out
