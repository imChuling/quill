"""Bound DDSP effort separately from the audible excitation envelope.

All arrays describe a single key, estimated at onset. Nothing here sees a
score, the next key-down or release time, source audio, or an instrument ID.
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter1d

from analysis.connection import level_db
from desktop.boundary import ramp


def sensitivity(calibration, pitch):
    return float(np.clip(np.interp(pitch, np.arange(48, 85, 4), calibration[1]), 6, 70))


def bounded(control, center, slope):
    """Keep a small part of the touch in the receiver's own decoder."""
    span = min(0.36, 3.0 / slope)
    return center + span * np.tanh((control - center) / span)


@dataclass(frozen=True)
class Envelope:
    drive: np.ndarray
    relative_db: np.ndarray
    fall: int
    fps: float

    def shape(self, samples, sr):
        # The measured correction operates on already generated audio. No
        # lookahead into the MIDI stream, and no gain boost of silence.
        actual, t = level_db(samples, sr)
        desired = np.interp(t * self.fps, np.arange(len(self.relative_db)), self.relative_db)
        delta = gaussian_filter1d(desired - 18.0 - actual, 1.55, mode="nearest")
        wet = 0.86 * ramp(t / 0.038)
        ceiling = 7.0 * ramp((actual + 55) / 20)
        correction = wet * np.clip(delta, -24.0, ceiling)
        gain = np.exp2(np.interp(np.arange(len(samples)) / sr, t, correction) / 6.0206)
        return samples * gain.astype(samples.dtype)


def loss_curve(reference, quiet):
    """Measure the same decoder at neutral and low effort, on its own grid."""
    def levels(y):
        frames = y[: len(y) // 10 * 10].reshape(10, -1)
        tail = frames[:, frames.shape[1] // 2 :]
        return 10 * np.log10(np.mean(tail**2, axis=1) + 1e-12)

    return np.clip(levels(reference) - levels(quiet), 0, 60)


def prepare(amp, fps, pitch, calibration, pluck, losses=None):
    """Factor the existing live amplitude into a contour and free decay.

    LiveBehavior bakes a nominal exponential into *its own* finite control
    buffer. Undo that known factor exactly once. Put the free decay on the
    engine's elapsed sample clock so a buffer wrap cannot restart a pluck.
    """
    amp = np.asarray(amp, dtype=float)
    if not len(amp) or not np.isfinite(amp).all() or not np.any(amp > 0):
        return None
    db = 20 * np.log10(np.maximum(amp, 1e-6))
    age = np.arange(len(db)) / fps
    fall = 0
    if pluck:
        tau = max(0.16, 0.7 * len(db) / fps)
        db += (20 / np.log(10)) * age / tau
        rate = np.clip((20 / np.log(10)) / tau, 14, 32)
        if losses is not None:
            # Partial relaxation towards a receiver-dependent decay. The
            # soft probe is a relative sensitivity, not a vibration time.
            loss = np.interp(pitch, np.arange(48, 85, 4), losses)
            typical = 14 + 0.35 * np.clip(loss - 10, 0, 40)
            rate = 0.5 * (rate + typical)
        fall = int(round(rate))
    slope = sensitivity(calibration, pitch)
    smooth = gaussian_filter1d(db, max(1, fps * 0.024), mode="nearest")
    effort = smooth - np.minimum(12., fall * age)
    center = 0.10
    drive = bounded(center + effort / slope, center, slope)
    return Envelope(drive, np.clip(db, -42, 3), fall, fps)


@lru_cache(maxsize=24)
def decay(rate, sr):
    # Same sample clock as captured impact gestures. Preserve ordinary key
    # release and legato handoffs instead of installing a second release.
    from desktop.energy import impact_tables

    gain, _ = impact_tables(rate, sr)
    gain.flags.writeable = False
    return gain
