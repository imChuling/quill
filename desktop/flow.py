"""Note-internal excitation proxies from a capture's level and voicing tracks.

No score duration or waveform is consulted on key down. This is a soft
description of observed changes in energy, not inverse physical modelling.
"""

from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from desktop.boundary import ramp
from neural.perform import FPS


@dataclass(frozen=True)
class Motion:
    row: int
    start: float
    db: np.ndarray
    drive: np.ndarray
    activity: float
    level: float


def observe(ref, row, m, duration):
    # Stay clear of the actual note end and the held buffer's loop region.
    end = min(2.65, duration - max(0.10, 0.09 * duration))
    if end < 0.62:
        return
    t = np.arange(round(end * FPS)) / FPS
    start = float(m["t_on"])
    loc = (t + start - ref.level_start) / ref.level_hop
    db = np.interp(loc, np.arange(len(ref.levels)), ref.levels, left=np.nan, right=np.nan)
    j = np.rint((start + t) / ref.pitch_hop).astype(int)
    hz = np.take(ref.hz, j, mode="clip")
    expected = 440 * 2 ** ((m["midi"] - 69) / 12)
    voiced = (j >= 0) & (j < len(ref.hz)) & (hz > 0.927 * expected) & (hz < 1.079 * expected)
    if not np.isfinite(db).all() or voiced[t > 0.10].mean() < 0.88:
        return
    if gaussian_filter1d(voiced.astype(float), 0.025 * FPS)[t > 0.14].min() < 0.18:
        return
    # Smooth in power. Reject separated attacks, clipping of the source
    # window and periodic cancellations before estimating signed motion.
    power = 10 ** (np.clip(db - db.max(), -80, 0) / 10)

    def smooth(window):
        return 10 * np.log10(gaussian_filter1d(power, window * FPS, mode="nearest"))

    fine = smooth(0.016)[t > 0.12]
    lag = round(0.064 * FPS)
    if np.max(fine[lag:] - fine[:-lag]) > 10 or np.ptp(fine) > 23:
        return
    peaks, _ = find_peaks(fine, prominence=2.5, distance=0.11 * FPS)
    if len(peaks) >= 4:
        gaps = np.diff(peaks)
        if gaps.std() < 0.24 * gaps.mean():
            return
    path = smooth(0.068)
    # Only model the interior. Pitch ornaments and attack come from
    # the existing controls. End with zero velocity on sustained keys.
    anchor = int(0.18 * FPS)
    path[:anchor] = path[anchor]
    path = gaussian_filter1d(path, 0.043 * FPS, mode="nearest")
    speed = np.gradient(path) * FPS
    speed *= ramp((t - 0.13) / 0.10) * ramp((t[-1] - t) / 0.13)
    path = np.cumsum(np.clip(speed, -24, 24)) / FPS
    # Scale the entire rise to the available headroom instead of
    # clipping the latter half of a recorded crescendo to a plateau.
    path *= min(1.0, 7 / max(1, path.max()), 14 / max(1, -path.min()))
    activity = float(np.ptp(path))
    if activity < 1.5:
        return
    # Positive and negative parts of this smooth coordinate give support
    # for renewed excitation and relaxation. The remainder is maintenance.
    drive = np.tanh(speed / 12) * ramp((np.abs(speed) - 1.2) / 4)
    drive = gaussian_filter1d(drive, 0.038 * FPS)
    drive *= ramp((t[-1] - t) / 0.08)
    return Motion(row, start, path, drive, activity, float(np.median(db[t > 0.15])))


@dataclass(frozen=True)
class Flow:
    paths: tuple
    ranks: np.ndarray

    @classmethod
    def fit(cls, bank, local):
        r = getattr(bank, "reference", None)
        if (
            local is None
            or "sustain" not in local.profiles
            or not getattr(r, "pitch_hop", 0)
            or not len(getattr(r, "hz", ()))
        ):
            return
        occupied = {e.row for e in local.events if e.kind != "sustain"}
        rows = sorted(range(len(bank.meta)), key=lambda i: bank.meta[i]["t_on"])
        paths = []
        for j, i in enumerate(rows):
            m = bank.meta[i]
            if i in occupied or "midi" not in m:
                continue
            dur = m["dur"]
            if j + 1 < len(rows):
                dur = min(dur, bank.meta[rows[j + 1]]["t_on"] - m["t_on"])
            motion = observe(r, i, m, dur)
            if motion is not None:
                paths.append(motion)
        if not paths:
            return
        levels = np.array([p.level for p in paths])
        ranks = (levels - np.median(levels)) / max(4, np.ptp(levels))
        return cls(tuple(paths), ranks)

    def select(self, row, velocity):
        # Duration here is *recorded support*, never requested MIDI length.
        target = np.clip((velocity - 80) / 58, -0.65, 0.65)

        def cost(j):
            p = self.paths[j]
            return (
                abs(self.ranks[j] - target)
                + 0.48 * max(0, 2 - len(p.db) / FPS)
                - 0.32 * (p.row == row)
                - 0.10 * min(p.activity, 6)
            )

        return self.paths[min(range(len(self.paths)), key=cost)]

    def apply(self, g, row, velocity, strength, coupled):
        if g.local_kind != "sustain" or strength <= 0:
            return
        p = self.select(row, velocity)
        goal = g.boundary.goal
        t = np.arange(len(goal)) / FPS
        if t[-1] < 0.26:
            return
        a = np.minimum(np.arange(len(goal)), len(p.db) - 1)
        amount = float(np.clip(strength, 0, 1))
        weight = amount * ramp((t - 0.135) / 0.145) * (0.80 + 0.17 * ramp((p.activity - 1.5) / 3))
        base = gaussian_filter1d(goal, 0.070 * FPS)
        center = float(np.median(base[(t >= 0.16) & (t <= 0.24)]))
        # Replace only the slow component. No synthetic attack, repeated
        # trajectory, resampling to the next MIDI note, or extra noise.
        goal[:] = np.clip(goal + weight * (center + p.db[a] - base), -48.0, 9.0)
        if coupled:
            # A sustained energy offset is not proportional to bow speed.
            # Transfer changes around the receiver's existing operating point.
            # Center over the saved contour only, never the future MIDI note.
            deviation = p.db[a] - np.mean(p.db)
            delta = 0.26 * p.drive[a] + 0.12 * np.tanh(deviation / 4)
            g.force_curve += weight * delta * (1 - np.abs(g.force_curve))
        g.flow = dict(
            row=p.row,
            start=p.start,
            end=(len(p.db) - 1) / FPS,
            coupled=coupled,
            range_db=round(p.activity, 3),
        )
        g.flow_weight = weight
