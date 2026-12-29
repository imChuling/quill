"""Causal control statistics. No pitch centre, audio samples or instrument labels."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from desktop.support74 import ramp, FPS

# Common within-recording slopes. Refit with tests/breath77_fit.py.
PRIOR = np.array(
    [
        [-0.07530991, 0.02333179, 0.04963779],
        [0.02767234, 0.58791829, 0.06152086],
        [-0.09714324, 0.27088928, -0.01750665],
        [0.13898781, -0.17459378, 0.11759543],
        [-0.03041876, -0.22889288, -0.01080033],
    ]
)


AGES = 0.43 + 0.46 * np.arange(5)
SHIFT = np.array(
    [
        [0.0, 0.0, 0.0],
        [0.00759853, -1.25287916, -0.05132839],
        [-0.05886553, -0.81500085, -0.08960117],
        [-0.09832855, -1.0792696, -0.20917983],
        [-0.01657404, -1.38105855, -0.30945562],
    ]
)


def inputs(step, elapsed, gap):
    fresh = gap >= 1.2 or elapsed <= 0
    v = 0 if fresh else step
    return np.array(
        [
            np.tanh(v / 4),
            np.tanh(abs(v) / 5),
            np.tanh(np.log((0.42 if fresh else max(0.06, elapsed)) / 0.42)),
            np.tanh(max(gap, 0) / 0.15),
            float(abs(v) < 0.55 and not fresh),
        ]
    )


def measure(db):
    """46 observations at 100 Hz. Separate the arch from edge and fine motion."""
    slow = gaussian_filter1d(db, 5)
    fine = db - slow
    # Constants limit single contaminated segments, independently of mic gain.
    return np.array(
        [
            np.log(np.clip(np.std(fine), 0.04, 2)),
            np.clip(slow[-10:].mean() - slow[:10].mean(), -5, 5),
            np.log(np.clip(np.std(slow), 0.12, 3)),
        ]
    )


def adapt(x, y, prior):
    # One row per observed action. Regularize towards the shared relation.
    centre = x.mean(0)
    z = x - centre
    residual = y - z @ prior
    mid = np.median(residual, axis=0)
    err = np.clip(residual - mid, [-0.9, -3, -1], [0.9, 3, 1])
    beta = prior + np.linalg.solve(z.T @ z + 8 * np.eye(z.shape[1]), z.T @ err)
    return centre, mid, beta


def observation(ref, m, prev):
    a = m["t_on"]
    if m["dur"] < 0.80:
        return None
    t = a + 0.20 + np.arange(46) * 0.01
    db = np.interp(
        (t - ref.level_start) / ref.level_hop,
        np.arange(len(ref.levels)),
        ref.levels,
        left=np.nan,
        right=np.nan,
    )
    if (
        not np.isfinite(db).all()
        or np.median(db) < -65
        or np.min(db) < np.median(db) - 9
    ):
        return None
    dt = a - prev["t_on"] if prev else 2.0
    gap = dt - prev["dur"] if prev else 2.0
    x = inputs(m["midi"] - prev["midi"] if prev else 0, dt, gap)
    return x, measure(db)


class Breath:
    """One profile per B. Compose with, never mutate, the legacy planner."""

    ablation = "full"

    def __init__(self, bank, base):
        self.base = base
        self.stats = None
        if len(base.links) < 3:
            return
        obs = []
        for i in base.links:
            pair = observation(
                bank.reference, bank.meta[i], bank.meta[i - 1] if i else None
            )
            if pair is not None:
                obs.append(pair)
        if len(obs) < 3:
            return
        x, y = map(np.stack, zip(*obs))
        self.stats = adapt(x, y, PRIOR)
        self.count = len(x)
        self.simple = np.median(y, axis=0)
        # Confidence of a stable rather than a strongly modulated action.
        self.steady = float(1 - ramp((np.exp(self.simple[0]) - 0.22) / 0.35))
        self.time = base.clock

    def render(self, row, q, gap=2.0):
        result = self.base.render(row, q)
        if result is None or self.stats is None:
            return result
        (path, rows), report = result
        centre, mid, beta = self.stats
        x = inputs(q.step, q.elapsed, gap) if q else inputs(0, 0, 2)
        control = mid + (x - centre) @ beta
        if self.ablation == "neutral":
            control = mid
        if self.ablation == "persist":
            control = self.simple
        depth = float(np.clip(np.exp(control[0]), 0.055, 1.3))
        swell = float(np.clip(np.exp(control[2]), 0.18, 1.8))
        t = self.time[: len(path)]
        join = report["join_s"]
        # The selected first gesture is untouched. Calibrate subsequent observed
        # interiors as a group, without retriggering attacks or copying release.
        wet = ramp((t - join + 0.04) / 0.27)
        # More weight to the B population when the chosen fragment was very flat.
        weight = 0.24 + 0.76 * self.steady
        # Low-band analysis runs at 50 Hz after anti-alias filtering.
        slow = gaussian_filter1d(gaussian_filter1d(path[:, 0], 2)[::5], 0.065 * FPS / 5)
        centreline = gaussian_filter1d(slow, 0.31 * FPS / 5)
        width = np.sqrt(gaussian_filter1d((slow - centreline) ** 2, 0.16 * FPS / 5))
        gain = np.clip(swell / np.maximum(0.22, width), 0.57, 1.9)
        path[:, 0] += (
            wet * weight * np.interp(t, t[::5], (gain - 1) * (slow - centreline))
        )
        path[:, 0] = np.clip(path[:, 0], -6.0, 5.0)
        report["breath"] = dict(
            depth=depth, swell=swell, weight=weight, n=self.count, gap=float(gap)
        )
        return (path, rows), report


def correction(db, t, report):
    """Follow the target's existing motion. No oscillator or additive noise."""
    params = report["breath"]
    age = t - report["join_s"]
    active = ramp((age + 0.02) / 0.24) * ramp((db + 46) / 16)
    slow = gaussian_filter1d(db, 5)
    fine = db - slow
    spread = np.sqrt(gaussian_filter1d(fine**2, 15))
    depth = params["depth"] * np.exp(np.interp(t, AGES, SHIFT[:, 0]))
    mult = np.clip(depth / np.maximum(0.046, spread), 0.64, 3.0)
    # Estimate slower support around the current local level. As the note
    # grows older, take the within-note shift from long training notes.
    broad = slow - gaussian_filter1d(slow, 27)
    size = np.sqrt(gaussian_filter1d(broad**2, 19))
    desired = params["swell"] * np.exp(np.interp(t, AGES, SHIFT[:, 2]))
    adjust = np.clip(desired / np.maximum(0.17, size), 0.68, 1.76)
    # Existing target response is the carrier. Skip silence and near-static tails.
    amp = fine * (mult - 1) * ramp(spread / 0.055)
    amp += broad * (adjust - 1) * ramp(size / 0.2)
    return params["weight"] * active * np.clip(amp, -1.15, 1.15)
