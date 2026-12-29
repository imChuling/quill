"""Estimate sparse, non-harmonic attack resonances from a single Native take.
Only dimensionless ratios, gains and decay rates leave the capture worker.
"""

import math
import numpy as np


def learn(audio, sr):
    from scipy.signal import find_peaks

    x = np.asarray(audio, dtype=float)
    if x.ndim != 1 or sr < 12000 or len(x) < sr or not np.isfinite(x).all():
        return None
    # Analyse a bounded prefix in small chunks. High-band flux is independent
    # of the pitched note tracker, which can split ringing notes at beats.
    x = x[: int(60 * sr)]
    # Only infer an object-specific bank when one resonator dominates the
    # recording. A high harmonic in a moving melody is not a stable mode.
    width = round(0.08 * sr)
    body = x[: len(x) // width * width].reshape(-1, width)
    spectrum = abs(np.fft.rfft(body * np.hanning(width))) ** 2
    spectrum[:, :9] = 0
    energy = spectrum.sum(1)
    keys = spectrum[energy > energy.max() * 0.003].argmax(1)
    if (
        len(keys) < 6
        or np.mean(abs(keys - np.median(keys)) < 0.05 * np.median(keys)) < 0.8
    ):
        return None
    centre = np.median(keys) * sr / width
    hop = round(0.005 * sr)
    frames = np.lib.stride_tricks.sliding_window_view(x, 4 * hop)[::hop]
    high = np.fft.rfftfreq(4 * hop, 1 / sr)
    mask = (high >= 1500) & (high < 8000)
    taper = np.hanning(4 * hop)
    power = np.concatenate(
        [
            (abs(np.fft.rfft(chunk * taper, axis=1)[:, mask]) ** 2).sum(1)
            for chunk in np.array_split(frames, 1 + len(frames) // 256)
        ]
    )
    db = 10 * np.log10(power + 1.0e-16)
    starts = find_peaks(db[6:] - db[:-6], height=10, distance=42)[0] + 6
    starts = starts[db[starts] >= db.max() - 26]
    starts = np.sort(starts[np.argsort(-db[starts])[:64]]) * hop
    n = round(0.064 * sr)
    window = np.hanning(n)
    size = 1 << (4 * n - 1).bit_length()
    hz = np.fft.rfftfreq(size, 1 / sr)
    observations = []
    for j, start in enumerate(starts):
        if start + round(0.23 * sr) > (
            starts[j + 1] if j + 1 < len(starts) else len(x)
        ):
            continue
        spectra = []
        for age in (0.008, 0.088, 0.158):
            pos = start + round(age * sr)
            spectra.append(abs(np.fft.rfft(x[pos : pos + n] * window, size)))
        a, b, c = spectra
        # A stable dominant pitch and resolved, repeatedly observed side modes
        # are necessary. Ordinary harmonic stacks are left to DDSP.
        low = (hz >= 115) & (hz <= 1900)
        root = hz[np.argmax(a * low)]
        if (
            abs(root / centre - 1) > 0.06
            or abs(hz[np.argmax(b * low)] / root - 1) > 0.045
            or a.max() < 1.0e-6
        ):
            continue
        peaks = find_peaks(a, height=a.max() * 0.025, distance=round(60 * size / sr))[0]
        for k in peaks:
            ratio = hz[k] / root
            if (
                not 1.55 < ratio < 12
                or abs(ratio - round(ratio)) < 0.105
                or hz[k] > 9500
            ):
                continue
            near = abs(hz - hz[k]) < max(21, 0.014 * hz[k])
            amp = np.array([a[k], b[near].max(), c[near].max()])
            if amp[1] < amp[0] * 0.045 or amp[1] > amp[0] * 2:
                continue
            rel = np.array([q[abs(hz - root) < 0.05 * root].max() for q in spectra])
            gains = amp / (rel + 1.0e-12)
            if gains[0] > 0.85 or gains[1] < 0.006:
                continue
            # Loss relative to the body, which already carries the B envelope.
            loss = np.log(gains[0] / max(1.0e-6, gains[2])) / 0.15
            observations.append((int(start), root, ratio, gains[0], loss))

    modes = []
    for _, root, ratio, _, _ in sorted(observations, key=lambda v: -v[3]):
        if any(abs(ratio / m[0] - 1) < 0.045 for m in modes):
            continue
        cluster = [v for v in observations if abs(v[2] / ratio - 1) < 0.023]
        unique = {v[0] for v in cluster}
        if len(unique) < 3:
            continue
        _, roots, ratios, gains, losses = np.asarray(cluster).T
        if np.ptp(roots) / np.median(roots) > 0.08 or np.median(losses) < 0.5:
            continue
        modes.append(
            [
                float(np.median(ratios)),
                float(np.clip(np.mean(np.minimum(gains, 0.45)), 0, 0.38)),
                float(np.clip(np.median(losses), 1.5, 25)),
                len(unique),
            ]
        )
        if len(modes) == 4:
            break
    return dict(version=1, modes=modes) if modes else None


class Bank:
    """Read-only per-timbre bank. Rendering never reads the donor audio."""

    def __init__(self, spec):
        self.modes = []
        if not isinstance(spec, dict) or spec.get("version") != 1:
            return
        rows = spec.get("modes")
        if not isinstance(rows, list):
            return
        for row in rows[:4]:
            if (
                not isinstance(row, list)
                or len(row) != 4
                or not all(type(v) in (float, int) and math.isfinite(v) for v in row)
            ):
                continue
            r, g, d, hits = row
            if (
                1.55 < r < 12
                and abs(round(r) - r) > 0.07
                and 0 < g <= 0.38
                and 1.5 <= d <= 25
                and hits >= 3
            ):
                self.modes.append((r, g, d))

    def mix(self, y, sr, pitch, velocity, strike):
        # Phase is relative to key-down in every asynchronous continuation.
        # Use the MIDI key as the struck body's tuning, not the donor pitch.
        if not self.modes:
            return y
        n = min(len(y), round(0.64 * sr))
        if n < 32:
            return y
        root = 440 * 2 ** ((pitch - 69) / 12)
        t = np.arange(n) / sr
        wave = np.zeros(n)
        for ratio, gain, loss in self.modes:
            f = root * ratio
            if f >= 0.45 * sr:
                continue
            wave += gain * np.sin(2 * np.pi * f * t) * np.exp(-loss * (t - 0.04))
        # Drive from smooth local DDSP power; keep silent passages silent.
        frame = round(0.008 * sr)
        m = n // frame
        if not m:
            return y
        rms = np.sqrt(
            np.mean(y[: m * frame].reshape(m, frame).astype(float) ** 2, axis=1)
        )
        drive = np.interp(t, (np.arange(m) + 0.5) * frame / sr, rms)
        force = (0.80 + 0.20 * np.clip(velocity / 96, 0, 1.3)) * strike
        fade = np.minimum(np.minimum(t / 0.004, 1), np.clip((0.64 - t) / 0.1, 0, 1))
        out = y.copy()
        out[:n] += np.sqrt(2.0) * drive * wave * force * fade
        return out
