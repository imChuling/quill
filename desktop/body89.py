"""Receiver-only colour in attack, body and decay. No pitch sequence or source audio."""

import numpy as np
from scipy.signal import find_peaks, lfilter

from desktop.capture_response import KEYS, PARTS


def doublet(audio, sr):
    """Require repeatable simultaneous peaks, not one moving F0."""
    width = round(0.88 * sr)
    if len(audio) < width * 3:
        return
    x = np.asarray(audio)
    if x.ndim == 2:
        x = x.mean(axis=1)
    x = x[: width * 60]
    win = np.hanning(width)
    power = np.mean(x[: len(x) // width * width].reshape(-1, width) ** 2, 1)
    pairs = []
    size = 1 << (width * 4 - 1).bit_length()
    for i in np.flatnonzero(power > power.max() * 0.001):
        p = np.abs(np.fft.rfft(x[i * width : (i + 1) * width] * win, size))
        peaks = find_peaks(p, height=0.22 * p.max(), distance=round(2.6 * size / sr))[0]
        if len(peaks) < 2:
            continue
        a, b = sorted(peaks[np.argsort(-p[peaks])[:2]])
        center = (a + b) * 0.5 * sr / size
        gap = (b - a) * sr / size
        if not (100 < center < 2000 and 3.0 < gap < min(12, center * 0.025)):
            continue
        if min(p[a], p[b]) * 0.46 < min(p[a:b]):
            continue
        pairs.append((center, gap, min(p[a], p[b]) / max(p[a], p[b])))
    if len(pairs) < 3:
        return
    x = np.array(pairs)
    v = np.median(x, axis=0)
    use = (abs(x[:, 0] - v[0]) < 1.2) & (abs(x[:, 1] - v[1]) < 0.7)
    if use.sum() < max(3, 0.65 * len(x)):
        return
    f, g, r = np.median(x[use], axis=0)
    return dict(hz=float(f), gap=float(g), ratio=float(r), windows=int(use.sum()))


def capture(obs, audio, sr, free):
    if free:
        pair = doublet(audio, sr)
        return dict(version=1, pair=pair) if pair else None
    if obs is None:
        return
    ids, keys, age, level, weight, db = obs
    rows = []
    for i in np.unique(ids):
        valid = (i == ids) & (level > -16)
        if not valid.any():
            continue
        key = np.median(keys[valid])
        valid &= abs(keys - key) < 0.43
        phases = []
        for lo, hi in [(0, 0.07), (0.075, 0.31), (0.31, 1.6)]:
            use = valid & (age >= lo) & (age <= hi)
            if not use.any():
                phases.append(None)
                continue
            phases.append(np.median(db[use], axis=0))
        if phases[1] is not None:
            body = phases[1]
            rows.append(
                (
                    key,
                    body,
                    *[
                        np.zeros_like(body) if q is None else (q - body).clip(-9, 9)
                        for q in (phases[0], phases[2])
                    ],
                )
            )
    if len(rows) < 5:
        return
    k, body, early, late = map(np.array, zip(*rows))
    if np.ptp(k) < 1.8:
        return
    table = []
    for key in KEYS:
        dist = abs(key - k)
        w = np.exp(-0.5 * (dist / 0.83) ** 2)
        den = w.sum() + 1e-8
        trust = min(1.0, w.sum() / 1.45) * np.exp(-0.5 * (min(dist) / 1.6) ** 2)
        target = w @ body / den
        # Do not revive very weak, unresolved upper partials.
        conf = trust * np.clip((target + 44) / 14, 0, 1)
        table.append([target, conf, w @ early / den, w @ late / den])
    return dict(version=1, table=np.round(table, 4).tolist(), notes=len(k))


class Body:
    def __init__(self, info):
        self.pair = None
        self.table = None
        if not info or info.get("version") != 1:
            return
        pair = info.get("pair")
        if (
            pair
            and 100 < pair.get("hz", 0) < 2000
            and 3 < pair.get("gap", 0) < 12
            and 0 < pair.get("ratio", 0) <= 1
        ):
            self.pair = pair
        if "table" in info:
            import torch

            data = np.asarray(info["table"], np.float32)
            if (
                data.shape == (len(KEYS), 4, PARTS)
                and np.isfinite(data).all()
                and np.max(abs(data)) < 100
            ):
                self.table = torch.from_numpy(data)

    def spectrum(self, key, h, age):
        # Index by the struck key. Vibrato must not sweep the entire colour table.
        if self.table is None or not KEYS[0] <= key <= KEYS[-1]:
            return h
        import torch

        target, trust, early, late = self.table[int(round(key)) - int(KEYS[0])]
        head = torch.exp(-age / 0.070)
        sustain = 1 - torch.exp(-(age - 0.19).clamp_min(0) / 0.32)
        goal = target + early * head + late * sustain
        db = 8.68589 * torch.log(
            (h / h.norm(dim=-1, keepdim=True).clamp_min(1.0e-8)).clamp_min(1.0e-5)
        )
        gain = (goal - db).clamp(-4.0, 4.0) * trust * (0.34 + 0.24 * head)
        return h * torch.exp(gain * 0.11512925)

    def ring(self, y, sr, midi, impact, state91=None, balance=None):
        # Extract the coherent fundamental by complex demodulation. Replace only
        # this component, leaving the transient, noise and higher modes alone.
        if self.pair is None or len(y) < 8:
            return y
        p = self.pair
        hz = 440 * 2 ** ((midi - 69) / 12)
        if not 0.46 < hz / p["hz"] < 2.1:
            return y
        t = np.arange(len(y)) / sr
        if state91 is not None and len(y) <= sr:
            from desktop.joint91 import carrier

            osc = carrier(sr, midi, len(y))
        else:
            osc = np.exp(2j * np.pi * hz * t)
        a = np.exp(-2 * np.pi * min(hz * 0.16, 54) / sr)
        base = lfilter([(1 - a) ** 2], [1, -2 * a, a * a], y * osc.conj()) * osc
        r = min(0.74, p["ratio"]) * 0.91
        # Centre the pair on MIDI pitch. Limit the beat rate when transposed.
        phi = np.pi * p["gap"] * np.sqrt(hz / p["hz"]) * t
        c = (1 + r) / np.sqrt(1 + r * r)
        d = (1 - r) / np.sqrt(1 + r * r)
        u = np.clip((t - 0.012) / 0.072, 0, 1)
        blend = u * u * (3 - 2 * u)
        if state91 is not None:
            from desktop.joint91 import response

            delta = response(p, impact, state91, base, phi, t, balance)
            return (y + 2 * blend * delta).astype(y.dtype)
        delta = base.real * (c * np.cos(phi) - 1) - base.imag * d * np.sin(phi)
        if not impact:
            # A driven resonator stays locked to the forcing frequency.
            # Let only a weak companion mode ring, preserving pressure detail.
            side = 0.12 * r
            delta = side * (base.real * np.cos(2 * phi) - base.imag * np.sin(2 * phi))
        return (y + 2 * blend * delta).astype(y.dtype)
