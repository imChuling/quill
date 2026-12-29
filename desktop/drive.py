"""Causal keyboard gestures derived solely from a captured behavior bank.

These are level-based proxies, not measurements of bow or breath pressure.
Broad and narrow power windows separate a ringing body from short attacks.
"""

from dataclasses import dataclass, replace

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from desktop.boundary import ramp
from desktop.energy import Energy
from neural.perform import FPS


def _peaks(z, hop, gap, prominence):
    peaks, _ = find_peaks(z, prominence=prominence, distance=max(1, round(gap / hop)))
    return peaks[z[peaks] > np.percentile(z, 85) - 16]


def ring(z, hop, *, positions=None):
    """Estimate the post-attack decay until a substantial renewal of energy."""
    peaks = _peaks(z, hop, 0.35, 7)
    slopes, paths = [], []
    clock = np.arange(0.10, 1.65, 0.04)
    for i in peaks:
        t = clock[i + clock / hop < len(z)]
        if len(t) < 20:
            continue
        x = z[i : i + round(1.7 / hop) + 1]
        y = np.interp(t / hop, np.arange(len(x)), x)
        rise = np.flatnonzero(y - np.minimum.accumulate(y) > 2.5)
        if len(rise):
            y = y[: rise[0]]
            t = t[: len(y)]
        if len(t) < 20:
            continue
        rate, intercept = np.polyfit(t, y, 1)
        err = y - (rate * t + intercept)
        if -65 < rate < -5 and np.std(err) < 2.3 and y[0] - y[-1] > 6:
            if positions is not None:
                positions.append(int(i))
            slopes.append(-rate)
            paths.append(np.interp(clock, t, err - err[0]))
    return peaks, slopes, paths, clock


def pulses(z, hop, onsets, *, positions=None):
    """Require a measured renewal near a different annotated note onset.

    A beating unbroken tone must not create new keyboard attacks. Transfer
    one relative envelope per played note, never the original sequence.
    """
    peaks = _peaks(z, hop, 0.135, 8)
    paths, gaps = [], []
    phase = np.linspace(0, 1, 65)
    for a, b in zip(peaks, peaks[1:]):
        gap = (b - a) * hop
        if not 0.115 < gap < 0.64:
            continue
        j = np.searchsorted(onsets, b * hop, side="right") - 1
        if j < 1 or b * hop - onsets[j] > min(0.16, gap * 0.72):
            continue
        # Reject fast beating within a much longer annotated note.
        if not 0.52 * gap <= onsets[j] - onsets[j - 1] <= 1.65 * gap:
            continue
        dip = a + np.argmin(z[a:b])
        if min(z[a], z[b]) - z[dip] < 7:
            continue
        # Keep the release side of the pulse. Do not replay the next rise.
        u = np.minimum(a + (b - a) * phase, dip)
        paths.append(np.interp(u - a, np.arange(b - a), z[a:b]) - z[a])
        if positions is not None:
            positions.append((j-1, int(a), int(dip)))
        gaps.append(gap)
    return paths, gaps


@dataclass(frozen=True)
class Drive:
    energy: Energy
    kind: str
    count: int
    total: int
    pulse: np.ndarray
    interval: float
    residual: np.ndarray

    @classmethod
    def fit(cls, bank, energy):
        short = energy is None
        if short:
            energy = Energy.fit(bank, allow_short=True)
            if energy is None:
                return None
        ref = bank.reference
        hop = float(ref.level_hop)
        power = 10 ** (np.clip(np.asarray(ref.levels, float), -100, 15) / 10)
        broad = 10 * np.log10(gaussian_filter1d(power, 0.075 / hop))
        narrow = 10 * np.log10(gaussian_filter1d(power, 0.018 / hop))
        peaks, slopes, tails, clock = ring(broad, hop)
        starts = np.sort([m["t_on"] - ref.level_start for m in bank.meta])
        paths, gaps = pulses(narrow, hop, starts)
        age = np.arange(len(energy.body)) / FPS
        residual = np.zeros_like(age)
        pulse = np.zeros(65)
        interval = 0.0
        kind, count, total = "sustain", len(paths), len(starts)
        # Require repeated, consistent evidence on the wider scale before
        # overriding the short-decay estimator (useful for plucked notes).
        if len(slopes) >= max(3, 0.6 * len(peaks)):
            energy = replace(energy, fall=float(np.median(slopes)))
            residual = np.interp(age, clock, np.median(tails, axis=0)).clip(-3, 3)
            residual *= 1 - ramp((age - 1.3) / 0.65)
            kind, count, total = "impact", len(slopes), len(peaks)
        elif energy.fall:
            kind, count, total = "impact", energy.examples, energy.count
        elif len(paths) >= max(4, 0.36 * len(starts)):
            kind = "pulsed"
            pulse = np.clip(np.median(paths, axis=0), -16, 0)
            interval = float(np.median(gaps))
        elif short:
            return None
        return cls(energy, kind, count, total, pulse, interval, residual)

    def apply(self, g, ctl, strength, coupled):
        ctl = self.energy.apply(g, ctl, strength)
        goal = g.boundary.goal
        age = np.arange(len(goal)) / FPS
        amount = np.clip(strength, 0.0, 1.0)
        if self.kind == "impact":
            goal += amount * np.interp(age * FPS, np.arange(len(self.residual)), self.residual)
            # The mixer already imposes the dB/s loss using elapsed time.
            # Let the decoder relax towards a softer operating point too.
            action = 0.85 * np.exp(-age / 0.075) - np.tanh(age * self.energy.fall / 13)
        else:
            if self.kind == "pulsed":
                gap = np.clip(g.boundary.interval, 0.13, 0.75)
                duration = np.sqrt(gap * self.interval)
                peak = max(0.055, min(0.135, 0.3 * duration))
                u = (age - peak) / duration
                curve = np.interp(u, np.linspace(0, 1, len(self.pulse)), self.pulse)
                top = float(np.median(goal[(age >= peak * 0.85) & (age <= peak * 1.25)]))
                # Rearticulate only on incoming keys. Keep a quiet steady
                # component on an unexpectedly long hold.
                mix = 0.78 * ramp(u / 0.24) * amount
                goal += mix * (top + curve - goal)
            contour = gaussian_filter1d(goal, 0.029 * FPS)
            center = np.median(contour[(age >= 0.12) & (age <= 0.23)])
            delay = max(1, round(0.078 * FPS))
            speed = contour - np.pad(contour, (delay, 0), mode="edge")[:-delay]
            action = np.tanh((contour - center) / 8 + 0.33 * np.tanh(speed / 5))
        if coupled:
            onset = 0.082 if g.previous >= 0 and not self.energy.fall else 0.012
            g.force_curve = amount * action * ramp(age / onset)
        return ctl


def decoder_input(drive, g, length):
    """Perturb only the receiver's own loudness input, before its range limit.

    Stay in the native decoder and its learned per-pitch response. Avoid
    doubling an existing rise in the legacy loudness control.
    """
    index = np.arange(length)
    a = np.interp(index, np.arange(len(drive)), drive)
    force = np.interp(index, np.arange(len(g.force_curve)), g.force_curve)
    region = a[round(0.12 * FPS) : round(0.23 * FPS)]
    bias = np.clip(np.median(region) - g.neutral, -0.22, 0.22)
    w = 0.70 * np.abs(force) * ramp(index / (0.10 * FPS))
    return (1 - w) * a + w * (g.neutral + bias) + 0.34 * force
