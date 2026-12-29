"""Transfer large-scale energy gestures independently of articulation labels.

The recording supplies relative level and timing only. No instrument IDs,
audio samples, score look-ahead or changes to the serialized behavior bank.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from desktop.boundary import ramp
from neural.perform import FPS


def decay_evidence(levels, hop):
    """Identify repeated free decays, even if equal pitches share one label."""
    # Average power rather than log magnitude so a short cancellation
    # between two nearby glass modes does not count as another impact.
    z = 10 * np.log10(
        gaussian_filter1d(10 ** (np.clip(levels, -100, 15) / 10), 0.038 / hop)
    )
    floor = np.percentile(z, 85) - 14
    peaks, _ = find_peaks(z, prominence=8.0, distance=max(1, round(0.21 / hop)))
    candidates, slopes = 0, []
    for i in peaks:
        if i < round(0.04 / hop) or i + round(0.40 / hop) >= len(z):
            continue
        if z[i] < floor:
            continue
        candidates += 1
        before = max(0, i - round(0.18 / hop))
        # Local fast attack followed by a gradual, persistent loss of energy.
        if z[i] - np.min(z[before:i]) < 8:
            continue
        x = np.arange(0.04, 1.30, 0.04)
        x = x[x / hop + i < len(z) - 1]
        y = np.interp(
            x / hop,
            np.arange(min(len(z) - i, round(1.36 / hop))),
            z[i : i + round(1.36 / hop)],
        )
        renewed = np.flatnonzero(y - np.minimum.accumulate(y) > 4.0)
        if len(renewed):
            x, y = x[: renewed[0]], y[: renewed[0]]
        if len(y) < 10:
            continue
        if np.any(y > z[i] + 3):
            continue
        slope = np.dot(x - x.mean(), y - y.mean()) / np.sum((x - x.mean()) ** 2)
        unexplained = np.std(y - slope * x)
        if -65 < slope < -6 and unexplained < 2.4 and y[0] - y[-1] > 6:
            slopes.append(float(-slope))
    return slopes, candidates


@dataclass(frozen=True)
class Energy:
    attack: np.ndarray
    body: np.ndarray
    end: np.ndarray
    fall: float
    examples: int
    count: int

    @classmethod
    def fit(cls, bank, *, allow_short=False):
        ref = getattr(bank, "reference", None)
        if ref is None or getattr(ref, "levels", None) is None:
            return None
        levels = np.asarray(ref.levels, float)
        hop = float(ref.level_hop)
        if (
            not 0.001 <= hop <= 0.05
            or levels.ndim != 1 or len(levels) < 20
            or not np.isfinite(levels).all()
        ):
            return None
        slopes, candidates = decay_evidence(levels, hop)
        fall = (
            float(np.median(slopes))
            if len(slopes) >= 2 and len(slopes) >= 0.5 * candidates
            else 0.0
        )
        attacks, shapes, lengths, endings = [], [], [], []
        smooth = gaussian_filter1d(levels, 0.018 / hop)
        floor = np.percentile(smooth, 85) - 24
        for m in bank.meta:
            start, dur = m["t_on"], m["dur"]
            lo = max(0, round((start - ref.level_start) / hop))
            hi = min(len(smooth), round((start + dur - ref.level_start) / hop))
            x = smooth[lo:hi]
            if dur < (0.115 if allow_short else 0.18) or len(x) < 8 or np.percentile(x, 80) < floor:
                continue
            t = np.arange(len(x)) * hop
            window = x[(t >= 0.055) & (t <= 0.135)]
            if not len(window):
                continue
            ref_db = np.median(window)
            if not np.isfinite(ref_db):
                continue
            attacks.append(np.interp(np.arange(41) / FPS, t, x - ref_db))
            # Capture terminal shape only on falling, well-supported edges.
            # Stop before the next onset. There is no reference key-up time.
            tail = np.interp(t[-1] - np.arange(51)[::-1] / FPS, t, x)
            if tail.max() - tail[-1] >= 5:
                drop = np.maximum.accumulate(tail.max() - tail[np.argmax(tail) :])
                endings.append((len(drop) - 1) / FPS)
            if dur < 0.40:
                continue
            # Normalize macro contours to relative age, keeping their time
            # scale separate from the original pitch and modulation clocks.
            phase = np.linspace(0.035, 0.88, 100)
            curve = np.interp(phase * dur, t, x)
            body = gaussian_filter1d(curve, 2.0)
            shapes.append(np.clip(body - np.median(body[16:33]), -20.0, 10.0))
            lengths.append(dur)
        if not attacks or (not shapes and not fall and not allow_short):
            return None
        attack = np.median(attacks, axis=0)
        frames = round(6.15 * FPS)
        age = np.arange(frames) / FPS
        if shapes:
            normal = np.median(shapes, axis=0)
            typical = float(np.median(lengths))
            # A held key cannot predict the end.
            q = age / np.clip(typical, 0.48, 4.0)
            # A final falling edge often includes the actual release. Ease
            # into a stable level instead of replaying a release and rebound.
            stop = np.median(normal[-16:])
            body = np.interp(q, phase, normal)
            body += (stop - body) * ramp((q - 0.72) / 0.16)
            # Carry repeatable within-note intensity modulation without
            # changing F0. Do not mistake beating for a vibrato label.
            for j in np.argsort(lengths)[::-1]:
                if lengths[j] < 1.3:
                    break
                signal = shapes[j] - gaussian_filter1d(shapes[j], 8)
                turns, _ = find_peaks(signal, prominence=3)
                if len(turns) < 4:
                    continue
                periods = np.diff(turns) * 0.845 * lengths[j] / 99
                period = float(np.median(periods))
                if not 0.16 <= period <= 0.84 or np.std(periods) > 0.23 * period:
                    continue
                a, b = turns[0], turns[-1]
                cycle = signal[a : b + 1].copy()
                cycle -= np.linspace(cycle[0], cycle[-1], len(cycle))
                cycle -= np.mean(cycle)
                path = np.interp(
                    (age / (period * len(periods)) % 1) * (b - a),
                    np.arange(len(cycle)),
                    cycle,
                )
                body = gaussian_filter1d(body, 0.12 * FPS) + np.clip(
                    path, -5.0, 5.0
                ) * ramp(age / 0.14)
                break
        else:
            body = np.zeros(frames)
        # The last envelope window records only a portion of the tail.
        # Use a conservative bound for a MIDI release instead of inferring
        # a physical damping time from note offsets alone.
        end = (
            float(np.clip(np.median(endings) * 1.55, 0.075, 0.30)) if endings else 0.115
        )
        u = np.linspace(0.0, 1.0, max(3, round(end * FPS)))
        release = (1 - ramp(u)) ** 1.45
        return cls(attack, body, release, fall, len(slopes), candidates)

    def apply(self, g, ctl, strength):
        """Keep the existing pitch path and the chosen legato/slide handoff."""
        goal = g.boundary.goal
        # A bank can have a stable envelope even if no note qualified for
        # the fine-pitch sustain model. Cover the whole synthesized buffer.
        if len(ctl[0]) > len(goal):
            goal = np.pad(goal, (0, len(ctl[0]) - len(goal)), mode="edge")
            g.boundary.goal = goal
        t = np.arange(len(goal)) / FPS
        weight = min(1.0, strength)
        body = self.body[: len(t)]
        if len(body) < len(t):
            body = np.pad(body, (0, len(t) - len(body)), mode="edge")
        center = float(
            np.clip(np.median(goal[min(len(goal) - 1, round(0.14 * FPS)) : round(0.28 * FPS)]), -10.0, 4.0)
        )
        # Retain local detail from the selected row, decouple its slow drift.
        slow = gaussian_filter1d(goal, 0.07 * FPS)
        detail = np.clip(goal - slow, -2.0, 2.0)
        if self.fall:
            # The actual decay clock belongs to the voice so sustain-buffer
            # looping and pitch bends cannot restart the impact.
            center = float(np.clip(center, -4.0, 2.0))
            motion = -12.0 * (1 - ramp(t / 0.012))
            g.fall_db_s = self.fall
            g.join = 0.010
            g.break_db = 0.0
        else:
            initial = np.clip(
                np.interp(t * FPS, np.arange(len(self.attack)), self.attack), -18.0, 4.0
            )
            motion = body + initial * (1 - ramp((t - 0.07) / 0.07))
        target = center + np.clip(motion, -15.0, 7.0) + 0.55 * detail
        transition = g.previous >= 0 and not self.fall
        blend = ramp((t - 0.07) / 0.10) if transition else np.ones_like(t)
        goal[:] = np.clip(goal + weight * blend * (target - goal), -48.0, 9.0)
        # A bounded fraction drives the receiver. Amplitude stays calibrated
        # by Boundary.shape after DDSP. No broadband noise is added.
        n = min(len(motion), len(g.db))
        g.db[:n] = np.clip(
            g.db[:n] + weight * blend[:n] * 0.45 * np.clip(motion[:n], -9.0, 5.0),
            -24.0,
            9.0,
        )
        g.energy_release = self.end
        return ctl


def set_release(note, g, sr):
    """Use a bounded damper after key-up. Impacts keep losing energy on hold."""
    curve = g.energy_release
    if hasattr(g, "fall_db_s"):
        note.energy_decay, note.tail = impact_tables(g.fall_db_s, sr)
    else:
        n = round(len(curve) * sr / FPS)
        note.tail = np.interp(
            np.linspace(0, 1, n), np.linspace(0, 1, len(curve)), curve
        ).astype(np.float32)


@lru_cache(maxsize=12)
def impact_tables(rate, sr):
    count = round(min(9.0, 72.0 / rate) * sr)
    t = np.arange(count) / sr
    gain = (10 ** (-t * rate / 20) * (1 - ramp((t - t[-1] + 0.1) / 0.1))).astype(
        np.float32
    )
    # Short release still lets the body ring, without a second attack.
    length = float(np.clip(14 / rate, 0.25, 1.0))
    tail = (1 - ramp(np.linspace(0.0, 1.0, round(length * sr)))) ** 1.5
    return gain, tail.astype(np.float32)
