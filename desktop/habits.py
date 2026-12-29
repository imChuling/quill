"""Causal context responses. Fit the local signature once per loaded capture."""
from pathlib import Path
import json

import numpy as np

from desktop.behavior_model import SCALE

# Output dimensions are those of BehaviorModel except duration. IOI and rests
# belong to the musician at the keyboard. Never predict future key-up times.
UNITS = SCALE[:6]
SIZE = 14


def features(cue, previous, lag):
    """Same bounded covariates during capture and live prediction."""
    direction, leap, repeated, pace, gap = cue
    prev = previous[0] if previous is not None else 0.
    accel = previous[3] - pace if previous is not None else 0.
    return np.array([direction, leap, repeated, pace * .5, gap,
                     -prev * direction, max(-1., min(1., accel)), prev,
                     direction * pace * .5, leap * (1. - gap), repeated * pace * .5,
                     lag[0], lag[1], lag[4]])


def signature(m):
    y = m.targets[:, :6] / UNITS
    centered = y - y.mean(0)
    x = np.array([features(c, m.cues[j] if j >= 0 else None,
                           centered[j].clip(-1.5, 1.5) if j >= 0 else np.zeros(6))
                  for c, j in zip(m.cues, m.before)])
    origin = x.mean(0)
    design = x - origin
    # Ridge is in equivalent observations, not units of audio.
    cov = design.T @ design
    theta = np.linalg.solve(cov + np.eye(SIZE)*3., design.T @ centered)
    return theta, design, origin


def read(path):
    try:
        if not path.is_file() or path.stat().st_size > 10000:
            return None
        data = json.loads(path.read_text())
        if data.get('version') != 1:
            return None
        w = np.array(data['reliability'], float)
        if w.shape == (SIZE, 6) and np.all((w >= 0.) & (w <= 1.)):
            return w
    except (OSError, TypeError, AttributeError, KeyError, ValueError, OverflowError, RecursionError):
        pass
    return None


class Habits:
    """Condition the existing gesture sampler on repeatable response directions."""

    @classmethod
    def load(cls, model, response):
        if response is None or len(model.rows) < 7 or np.sum(model.before >= 0) < 4:
            return None
        from neural.neural_take import USER_STYLES_DIR

        w = read(Path(USER_STYLES_DIR).parent / 'habit_map.json')
        return cls(model, response, w) if w is not None and np.any(w) else None

    def __init__(self, m, response, reliability):
        from desktop.receiver import _projection
        for tick in range(13,32):
            _projection(tick)
        self.base = response
        theta, x, self.origin = signature(m)
        # Confidence is specific to the cue AND the action. Only redistribute
        # variation that is supported in the current capture. Suppress the
        # gap cue to keep a player's actual keyboard releases authoritative.
        weight = reliability / (reliability + .12)
        weight[4] *= .30
        weight[9] *= .70
        self.policy = theta * weight * (UNITS / m.spread[:6])
        self.observed = x @ self.policy
        n = len(m.rows)
        self.support = n / (n + 10.)
        self.axes = np.array([1., 1., .35, .5, .7, .35])

    def expected(self, m, cue, last):
        lag = ((last.values[:6] - m.mean[:6]) / UNITS).clip(-1.5, 1.5)
        dx = features(cue, last.cue, lag) - self.origin
        return (dx @ self.policy).clip(-1., 1.)

    def adjust(self, m, cue, last, cost, z, residual):
        z, residual = self.base.adjust(m, cue, last, cost, z, residual)
        target = self.expected(m, cue, last)
        # Prefer a complete recorded trajectory with the right joint
        # response (e.g. a softer re-entry following an accent). The same
        # note can still be selected with a different preceding gesture.
        strength = self.support * self.axes
        mismatch = self.observed - target
        cost += (np.abs(mismatch) @ strength)
        cost -= ((m.z[:, :6].clip(-2, 2) - self.observed) @ (strength * target))
        # Exchange only the context-dependent part. Preserve the sampled
        # innovation, register-independent centre and original micro-motion.
        z[:6] += .95 * strength * target
        residual[:, :6] -= .95 * strength * self.observed
        return z, residual
