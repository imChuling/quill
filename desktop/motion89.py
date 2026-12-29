"""Relative effort from the B recording, independent of the receiving spectrum."""

from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy.ndimage import gaussian_filter1d
from desktop.drive import _peaks

# Use elapsed seconds. No future key-up, next key or donor waveform in a plan.
AGES = np.r_[
    0.016, 0.034, 0.055, 0.080, 0.105, 0.130, 0.17, np.arange(0.20, 1.70, 0.025)
]
ANCHOR = 5


class Dynamics:
    def __init__(self, bank, free):
        self.rows = {}
        self.template = {}
        self.strike = None
        ref = getattr(bank, "reference", None)
        if ref is None or not 0.001 <= (getattr(ref, "level_hop", 0) or 0) <= 0.05:
            return
        hop = ref.level_hop
        raw = np.asarray(getattr(ref, "levels", None), float)
        if raw.ndim != 1 or len(raw) < 32 or not np.isfinite(raw).all():
            return
        db = 10 * np.log10(
            gaussian_filter1d(10 ** (raw.clip(-100, 6) / 10), 0.012 / hop)
        )
        floor = np.percentile(db, 85) - 19
        clock = getattr(ref, "level_start", 0) + np.arange(len(db)) * hop
        if free:
            # Use only the short contact region. Natural decay and beating stay on T.
            peaks = _peaks(db, hop, 0.32, 9)
            lags = np.arange(0, 0.09, hop)
            attacks = []
            for i in peaks:
                if i * hop < 0.09:
                    continue
                u = np.interp(clock[i] - lags, clock, db)
                low = np.flatnonzero(u < db[i] - 10)
                if low.size:
                    attacks.append(lags[low[0]])
            if len(attacks) >= 2:
                self.strike = float(np.median(attacks))
            return
        last = -1.0
        for i, n in enumerate(bank.meta):
            if "t_on" not in n or "dur" not in n:
                continue
            start = n["t_on"]
            linked = 0 <= start - last < 0.065 or -0.1 < start - last < 0
            last = start + n["dur"]
            if n["dur"] < 0.22:
                continue
            track = np.interp(start + AGES, clock, db)
            ok = (AGES < n["dur"] - 0.052) & (AGES + start < clock[-1])
            if not ok[ANCHOR] or track[ANCHOR] < floor:
                continue
            ok &= (
                np.minimum.accumulate(np.where(AGES < 0.13, 0.0, track - track[ANCHOR]))
                > -14
            )
            self.rows[i] = (
                linked,
                np.where(ok, (track - track[ANCHOR]).clip(-13, 7), np.nan),
            )
        if len(self.rows) < 4:
            return
        for linked in (False, True):
            allrows = list(self.rows.values())
            a = np.stack([z for _, z in allrows])
            w = np.array([1 if u == linked else 0.24 for u, _ in allrows])
            # Differences over common survivors avoid a jump when short notes end.
            d = np.diff(a, axis=1)
            support = w @ np.isfinite(d)
            delta = (w @ np.nan_to_num(d).clip(-4, 5)) / (support + 0.9)
            med = np.r_[0, np.cumsum(delta)]
            self.template[linked] = med - med[ANCHOR]

    def plan(self, row, linked, impact, amount):
        if impact:
            if self.strike is None:
                return
            return Plan(row, linked, None, float(amount), self.strike)
        if not self.template:
            return
        avg = self.template[linked]
        shape = avg
        if row in self.rows:
            similar, a = self.rows[row]
            # Preserve measured within-note turns. Integrating clipped differences
            # can turn one missed dip into a permanent gain offset. Only back off
            # to a pooled contour when the example actually ends.
            end = np.flatnonzero(np.isfinite(a))[-1]
            weight = np.clip(1 - (AGES - AGES[end]) / 0.22, 0, 1)
            strength = (0.91 if similar == linked else 0.74) * weight
            local = np.interp(AGES, AGES[: end + 1], a[: end + 1])
            shape = avg + strength * (local - avg)
        return Plan(row, linked, shape.clip(-11, 6), float(amount), None)


@lru_cache(maxsize=16)
def clock(sr, n):
    return np.arange(n, dtype=np.float32) / sr


@dataclass(frozen=True)
class Plan:
    row: int
    linked: bool
    target: np.ndarray | None
    amount: float
    strike: float | None

    def apply(self, y, sr):
        if self.amount <= 0 or len(y) < 0.147 * sr:
            return
        if self.strike is not None:
            # Contrast the impact with the first shoulder, never add an impulse.
            t = clock(sr, min(len(y), round(sr * 0.14)))
            gain = np.clip((0.064 - self.strike) * 50, -0.7, 1.8)
            y[: len(t)] *= np.exp(
                (0.115129 * self.amount * gain)
                * (np.exp(-t / 0.024) - 0.36 * np.exp(-t / 0.064))
                * (1 - t / 0.14)
            )
            return
        # Compare the current rendered note, after legacy dynamics, to B in dB.
        # No sample from a previous note is involved. Short and full passes use
        # the same anchors through the overlap of the two buffers.
        last = np.searchsorted(AGES, len(y) / sr - 0.014, side="right")
        if last <= ANCHOR:
            return
        times = AGES[:last]
        step = max(2, round(0.006 * sr))
        frames = y[: len(y) // step * step].reshape(-1, step)
        mean = np.einsum("ij,ij->i", frames, frames) / step
        smooth = gaussian_filter1d(mean, 1.4)
        db = 10 * np.log10(
            1e-12 + np.interp(times * sr / step - 0.5, np.arange(len(mean)), smooth)
        )
        if db[ANCHOR] < -68:
            return
        diff = self.target[:last] - db + db[ANCHOR]
        limit = np.where(times < 0.13, 2.6, 3.7)
        correction = np.clip(diff, -limit, limit) * self.amount
        correction *= np.where(times < 0.13, 0.30 if self.linked else 0.57, 0.76)
        correction *= np.clip((db + 65) / 20, 0, 1)
        t = clock(sr, min(len(y), round(sr * 2.10)))
        y[: len(t)] *= np.interp(
            t, np.r_[0, times, 2.10], np.exp(0.115129 * np.r_[0, correction, 0])
        )
