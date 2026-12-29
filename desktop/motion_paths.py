"""Recorded, time-local motion in B. All detection runs when a take loads."""

from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter1d as smooth
from scipy.signal import find_peaks
from neural.perform import FPS


@dataclass(frozen=True)
class Run:
    start: int
    cents: np.ndarray
    db: np.ndarray
    half: tuple
    agreement: float

    @property
    def rate(self):
        return (len(self.half) - 1) * FPS / (2 * (len(self.cents) - 1))


def paths(fine, ref, levels):
    """Adjacent alternating extrema, split on missing support and pitch steps.

    These are recorded acoustic excursions, not physical gesture labels.
    """
    f, c, d = (np.asarray(x, float) for x in (fine, ref, levels))
    if f.ndim != 1 or f.shape != c.shape or f.shape != d.shape or len(f) < 0.38 * FPS:
        return []
    good = np.isfinite(f) & np.isfinite(c) & np.isfinite(d)
    good[: round(0.055 * FPS)] = False
    good[-round(0.048 * FPS) :] = False
    good[1:] &= (abs(np.diff(f)) < 19) & (abs(np.diff(c)) < 32)
    runs = []
    for lo, hi in np.flatnonzero(np.diff(np.r_[False, good, False])).reshape(-1, 2):
        if hi - lo < 0.27 * FPS:
            continue
        pair = np.stack([f[lo:hi], c[lo:hi]])
        trend = smooth(pair, 0.121 * FPS, axis=1)
        x, y = smooth(pair, 0.009 * FPS, axis=1) - trend
        levels = d[lo:hi]
        ripple = smooth(levels, 0.012 * FPS) - smooth(levels, 0.12 * FPS)
        peaks = sorted(
            (int(k), sign)
            for sign in (-1, 1)
            for k in find_peaks(sign * x, prominence=7, distance=0.083 * FPS)[0]
        )
        group = []

        def finish(points):
            if len(points) < 5:
                return
            a, b = points[0], points[-1]
            ix = slice(a, b + 1)
            periods = np.diff(points)[1:] + np.diff(points)[:-1]
            rate = FPS / np.median(periods)
            if not 1.8 <= rate <= 9.4 or (rate < 3.65 and len(points) < 7):
                return
            if (
                np.max(abs(periods * rate / FPS - 1)) > 0.35
                or np.ptp(trend[0, ix]) > 43
            ):
                return
            u, v = x[ix], y[ix]
            mag = np.linalg.norm(u)
            corr = u @ v / max(1e-9, mag * np.linalg.norm(v))
            if corr < 0.74 or not 0.46 * mag < np.linalg.norm(v) < 1.7 * mag:
                return
            ranges = abs(np.diff(x[points]))
            if not 14 <= np.median(ranges) <= 112 or np.min(ranges) < 0.28 * np.max(
                ranges
            ):
                return
            # Difference from an interpolated midline. Discard tuning offset,
            # never use the source note number to pitch the next note.
            mid = (x[points][1:] + x[points][:-1]) / 2
            centre = np.interp(
                np.arange(a, b + 1), (np.array(points[1:]) + points[:-1]) / 2, mid
            )
            curve = (u - centre).clip(-41, 41)
            # Preserve AM only where the cycle rate has level support.
            z = ripple[ix]
            design = np.column_stack([u, np.gradient(u) * FPS / (2 * np.pi * rate)])
            estimate = design @ np.linalg.lstsq(design, z, rcond=None)[0]
            locked = (
                np.linalg.norm(estimate) > 0.50 * np.linalg.norm(z) and np.std(z) > 0.11
            )
            am = z.clip(-2.5, 2.5) if locked else np.zeros_like(z)
            runs.append(
                Run(lo + a, curve, am, tuple(i - a for i in points), float(corr))
            )

        for k, sign in peaks:
            if group:
                j = group[-1]
                lag = k - j
                if not (
                    0.036 * FPS <= lag <= 0.32 * FPS
                    and sign * x[k] > 3
                    and sign * x[j] < -3
                    and 8 < abs(x[k] - x[j]) < 140
                    and (len(group) < 2 or 0.43 < lag / (j - group[-2]) < 2.35)
                ):
                    finish(group)
                    group = []
            if sign * x[k] > 3:
                group.append(k)
        finish(group)
    return runs


def take_runs(ref, meta, fine):
    if ref is None or fine is None or len(fine) < 0.38 * FPS:
        return []
    if not (
        0.001 <= getattr(ref, "pitch_hop", 0) <= 0.012
        and 0.001 <= getattr(ref, "level_hop", 0) <= 0.05
    ):
        return []
    hz = np.asarray(ref.hz, float).ravel()
    db = np.asarray(ref.levels, float).ravel()
    if min(len(hz), len(db)) < 4:
        return []
    t = meta["t_on"] + np.arange(min(len(fine), int(meta["dur"] * FPS))) / FPS
    coarse = np.interp(
        t / ref.pitch_hop, np.arange(len(hz)), hz, left=np.nan, right=np.nan
    )
    level = np.interp(
        (t - ref.level_start) / ref.level_hop,
        np.arange(len(db)),
        db,
        left=np.nan,
        right=np.nan,
    )
    return paths(
        fine[: len(t)],
        1200 * np.log2(np.where(coarse > 35, coarse, np.nan) / 440),
        level,
    )


from desktop.boundary import ramp
from desktop.held_actions import Credit
from desktop.resonant_actions import occupied


def unpack(values, offsets, n):
    """Read optional ragged offsets without compacting NaNs in unvoiced spans."""
    if (
        values.ndim != 1
        or offsets.shape != (n + 1,)
        or offsets.dtype.kind not in "iu"
        or offsets[0] != 0
        or offsets[-1] != len(values)
        or np.any(offsets[1:] < offsets[:-1])
    ):
        return {}
    return {
        i: values[int(a) : int(b)] for i, (a, b) in enumerate(zip(offsets, offsets[1:]))
    }


class Paths:
    """Context kernel over observed opportunities, anchored to the MIDI key.

    Estimate whether an immediate predecessor contained sustained oscillation.
    When playing, count only actually exposed turns. Don't route interrupted
    notes as if their entire scheduled development had been performed.
    """

    def __init__(self, p):
        h = p.held_actions
        ref = p.bank.reference
        meta = p.bank.meta
        self.runs = {}
        self.edges = {}
        self.before = np.full(len(h.rows), -1)
        self.available = h.lengths >= 0.46
        for j, row in enumerate(h.rows):
            m = meta[row]
            fine = p.long_pitch.get(m["note_idx"], p.fine_pitch.get(row))
            seq = take_runs(ref, m, fine)
            if seq:
                self.runs[j] = seq
            if not j:
                continue
            prev = meta[h.rows[j - 1]]
            if (
                m["note_idx"] != prev["note_idx"] + 1
                or m["t_on"] - prev["t_on"] - prev["dur"] > 0.16
            ):
                continue
            self.before[j] = int(j - 1 in self.runs)
            shape = recovery(ref, m, prev)
            if shape is not None:
                self.edges[j] = shape
        self.active = np.isin(np.arange(len(h.rows)), list(self.runs))
        self.available |= self.active
        self.base = self.active.sum() / max(1, self.available.sum())

    def select(self, q, h):
        w = h.weights(q)
        support = w * np.where(
            self.before < 0,
            1.0,
            np.where(self.before == int(q.last_wave >= 0), 1.35, 0.65),
        )
        prob = float(
            (support @ self.active + 2 * self.base) / (support @ self.available + 2)
        )
        if not self.runs:
            return w, prob, None
        choice = max(
            self.runs,
            key=lambda j: support[j]
            * (0.52 if h.rows[j] == q.last_wave else 1.0)
            * self.runs[j][0].agreement,
        )
        if w[choice] < 0.11 or prob < 0.15:
            return w, prob, None
        return w, prob, choice

    def apply(self, q, p, g, ctl, key, now, amount):
        trace = getattr(g, "held_trace", None)
        if (
            trace is None
            or not amount
            or getattr(g, "fall_db_s", 0)
            or getattr(g, "tech_vibrato", None) is not None
            or ctl[2] != FPS
        ):
            return ctl
        h = p.held_actions
        strength = min(1.0, amount)
        w, prob, j = self.select(q, h)
        hz = ctl[0]
        report = g.path_report = {}
        if (
            self.edges
            and g.previous >= 0
            and not hasattr(g, "tech_slide")
            and "slide" not in trace
            and g.decision.slide is None
            and g.decision.scoop is None
            and not (getattr(g, "linked", None) or {}).get("path_kind")
        ):
            apply_recovery(self.edges, w, h, g, report, strength)
        if j is None:
            return ctl
        # Preserve existing strong templates, whether marked or implicit.
        if occupied(hz):
            return ctl
        row = int(h.rows[j])
        start = self.runs[j][0].start / FPS
        offset = max(0.0, 0.16 - start) + 0.095 * (1 - prob)
        # A run interrupted by the next attack is censored. Debt from a
        # completed turn delays the next entrance, never blocks a later hold.
        offset += 0.39 * max(0.0, -q.balance)
        if "slide" in trace or hasattr(g, "tech_slide") or g.decision.slide is not None:
            offset = max(offset, 0.29 - start)
        hz = hz.copy()
        n = min(len(hz), len(g.boundary.goal))
        nominal = 440 * 2 ** ((key - 69) / 12)
        drive = np.zeros(n, dtype=np.float32)
        prev = getattr(g, "action_drive", None)
        if prev is not None:
            drive[: min(n, len(prev))] = prev[:n]
        spans = []
        for run in self.runs[j]:
            a = run.start + round(offset * FPS)
            b = min(n, a + len(run.cents))
            if b - a < 1.16 * FPS / run.rate:
                continue
            t = np.arange(b - a)
            mask = strength * ramp(t / (0.062 * FPS)) * ramp(t[::-1] / (0.074 * FPS))
            orig = 1200 * np.log2(hz[a:b].astype(float) / nominal)
            centre = smooth(orig, 0.10 * FPS).clip(-9, 9)
            target = (centre + run.cents[: b - a]).clip(-43, 43)
            hz[a:b] = nominal * np.exp2((orig + mask * (target - orig)) / 1200)
            if run.db.any():
                goal = g.boundary.goal[a:b].astype(float)
                ripple = goal - smooth(goal, 0.12 * FPS)
                delta = 1.85 * np.tanh((run.db[: b - a] - ripple) / 1.85) * mask
                g.boundary.goal = g.boundary.goal.copy()
                g.boundary.goal[a:b] = np.clip(goal + delta, -48, 11)
                drive[a:b] = np.clip(drive[a:b] + delta / 5, -1, 1)
            spans.append((a / FPS, b / FPS, run.rate, bool(run.db.any())))
        if not spans:
            return ctl
        g.action_drive = drive
        report.update(row=row, spans=spans, prob=prob)
        begin, _, freq, _ = spans[0]
        old = p.action_credit
        p.action_credit = Credit(now, prob, begin + 1 / freq, q.balance, old.slide, row)
        return (hz, *ctl[1:])


def recovery(ref, m, prev):
    """Relative post-join level path. A trough alone cannot identify tonguing."""
    if (
        min(m["dur"], prev["dur"]) < 0.16
        or not 0.001 <= getattr(ref, "level_hop", 0) <= 0.025
    ):
        return
    db = np.asarray(ref.levels, float).reshape(-1)
    if len(db) < 4:
        return
    time = m["t_on"] + np.arange(round(0.144 * FPS)) / FPS
    x = np.interp(
        (time - ref.level_start) / ref.level_hop,
        np.arange(len(db)),
        db,
        left=np.nan,
        right=np.nan,
    )
    if not np.isfinite(x).all():
        return
    y = smooth(x, 0.009 * FPS)
    refdb = np.mean(y[-9:])
    if abs(refdb - m["level_db"]) > 8 or np.ptp(y) > 26:
        return
    return (y - refdb).clip(-15, 4)


def apply_recovery(edges, w, h, g, report, strength):
    if len(edges) < 3:
        return
    j = max(edges, key=lambda i: w[i])
    if w[j] < 0.3:
        return
    goal = g.boundary.goal
    target = edges[j]
    n = len(target)
    if len(goal) < n:
        return
    t = np.arange(n) / FPS
    # Let the existing attack own the first 20 ms. Adjust only a residual.
    fade = ramp((t - 0.020) / 0.028) * ramp((t[-1] - t) / 0.048)
    residual = target - (goal[:n] - np.mean(goal[n - 9 : n]))
    delta = strength * fade * 2.25 * np.tanh(residual / 3.5)
    g.boundary.goal = goal.copy()
    g.boundary.goal[:n] = np.clip(goal[:n] + delta, -48, 11)
    report.update(join=int(h.rows[j]), correction=float(np.max(abs(delta))))
