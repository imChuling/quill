"""Context-conditioned accents learned from a single B, separate from its T.

The small ridge model is fitted off the MIDI thread. Its targets are changes
in level, not spectral features or absolute source pitches. No future key or
MIDI duration is available to prediction.
"""

from dataclasses import dataclass

import numpy as np

from desktop.boundary import ramp
from desktop.transfer import context

AGES = np.array([0.030, 0.055, 0.080, 0.105, 0.130])
MODE = "label_context"


def cue(step, dt, previous):
    x = context(step, dt, previous)
    # Retain both direction and size. Down a second and down a fifth
    # share direction but need not have the same articulation.
    direction = np.sign(step)
    return np.r_[direction, x[1:], direction * x[3] * 0.55]


@dataclass(frozen=True)
class Example:
    time: float
    register: float
    x: np.ndarray
    y: np.ndarray


def observations(bank):
    ref = getattr(bank, "reference", None)
    if ref is None or getattr(ref, "levels", None) is None:
        return []
    hop = getattr(ref, "level_hop", None)
    origin = getattr(ref, "level_start", None)
    if hop is None or origin is None or not 0.001 <= hop <= 0.025:
        return []
    db = np.asarray(ref.levels, float)
    if db.ndim != 1 or db.size < 15 or not np.isfinite(db).all():
        return []
    notes = sorted(bank.meta, key=lambda r: r["t_on"])
    if len(notes) < 5:
        return []
    at, key, dur = np.array([(m["t_on"], m["midi"], m["dur"]) for m in notes], float).T
    if not np.isfinite([at, key, dur]).all():
        return []
    finish = origin + (len(db) - 1) * hop
    spans = np.minimum(dur, np.diff(at, append=finish))
    positions = at[:, None] + AGES
    shapes = np.interp((positions - origin) / hop, np.arange(db.size), db)
    core = np.median(shapes[:, 1:4], axis=1)
    useful = (
        (spans >= 0.14)
        & (positions[:, 0] >= origin)
        & (positions[:, -1] < finish)
        & (core > np.median(core) - 18.0)
        & (core > -65)
    )
    result = []
    previous = None
    for i in range(1, len(at)):
        dt = at[i] - at[i - 1]
        step = float(round(key[i] - key[i - 1]))
        if not 0.09 <= dt <= 0.78 or abs(step) > 12:
            previous = None
            continue
        x = cue(step, dt, previous)
        previous = (step, dt)
        if not useful[i]:
            continue
        # Reference a local neighbourhood; at a validation boundary the
        # caller truncates the recording BEFORE computing these medians.
        near = core[useful & (abs(at - at[i]) < 1.6)]
        if near.size < 3:
            continue
        accent = np.clip(core[i] - np.median(near), -7, 7)
        shape = np.clip(shapes[i] - core[i], -7, 7)
        result.append(Example(at[i], key[i], x, np.r_[accent, shape]))
    return result


@dataclass(frozen=True)
class Context:
    centre: np.ndarray
    weights: np.ndarray
    mean: np.ndarray
    count: int
    support: np.ndarray
    strength: float

    @classmethod
    def learn(cls, rows):
        if len(rows) < 10:
            return None
        x = np.stack([r.x for r in rows])
        y = np.stack([r.y for r in rows])
        p = np.array([r.register for r in rows])
        centre = x.mean(0)
        pitch = np.clip((p - p.mean()) / max(2.0, p.std()), -2, 2)
        nuisance = np.column_stack([pitch, pitch**2])
        nuisance -= nuisance.mean(0)
        # Stage 1: partial out register on BOTH sides. Never evaluate
        # nuisance coefficients on the destination instrument.
        z = np.column_stack([x - centre, y - y.mean(0)])
        h = nuisance @ np.linalg.solve(nuisance.T @ nuisance + np.eye(2) * 0.25, nuisance.T @ z)
        xr, yr = np.split(z - h, [x.shape[1]], axis=1)
        # Stage 2: shrink noisy or underrepresented contexts. Joint fit of
        # prominence and five early contour samples, robust to isolated cuts.
        reg = 4.0 * np.eye(x.shape[1])

        def solve(weight):
            xt = xr.T * weight
            return np.linalg.solve(xt @ xr + reg, xt @ yr)

        w = solve(1.0)
        residual = np.mean(np.abs(yr - xr @ w), axis=1)
        w = solve(np.minimum(1.0, 2.0 / np.maximum(0.01, residual)))
        rms = float(np.sqrt(np.mean((xr @ w) ** 2)))
        support = np.array([(x[:, 0] == v).sum() for v in (-1, 0, 1)])
        return cls(centre, w, y.mean(0), len(x), support, min(1.0, rms / 0.5))

    def predict(self, step, interval, previous):
        if not 0.09 <= interval <= 0.78 or abs(step) > 12:
            return
        n = self.support[1 + int(np.sign(step))]
        if n < 2 or self.strength < 0.05:
            return
        return (
            (cue(step, interval, previous) - self.centre)
            @ self.weights
            * min(1.0, n / 4.0)
            * self.strength
        )


def apply(player, g, pitch, fps, strength):
    """Move only the local envelope. Do not rewrite pitch/joins, key duration,
    velocity, the receiver's oscillator, release, noise or the sustained body.
    """
    model = getattr(player, "context_model", None)
    history = player.key_history
    prev = getattr(player, "context_history", None)
    player.context_history = None
    if (
        model is None
        or not history
        or not hasattr(g, "boundary")
        or getattr(g, "local_kind", None) not in ("pulsed", "sustain")
        or strength <= 0
        or getattr(g, "fall_db_s", 0.0)
        or not 100 <= fps <= 1000
    ):
        return
    interval = g.now - history[2]
    step = pitch - history[1]
    if not 0.09 <= interval <= 0.78 or abs(step) > 12:
        return
    previous = prev[1:] if prev is not None and prev[0] == history[2] else None
    player.context_history = (g.now, step, interval)
    prediction = model.predict(step, interval, previous)
    if prediction is None:
        return
    level = g.boundary.goal
    n = min(len(level), int(0.265 * fps) + 1)
    if n < 0.15 * fps:
        return
    t = np.arange(n) / fps
    a = level[:n]
    mid = a[round(0.055 * fps) : round(0.105 * fps)]
    anchor = float(np.mean(mid))
    if not np.isfinite(anchor) or anchor < -21.0:
        return
    # The B-only residual has no mean attack or reference level. Leave
    # the initial transient and deep separations intact. Attenuate only
    # the local offset, retaining the receiver's own short time structure.
    accent, shape = prediction[0], prediction[1:]
    amount = min(1.0, strength)
    gate = ramp((t - 0.016) / 0.028) * ramp((0.265 - t) / 0.125) * ramp((a + 30) / 14)
    request = accent + np.interp(t, AGES, shape) - 0.52 * anchor
    delta = amount * gate * 3.8 * np.tanh(request / 3.8)
    a[:] = np.clip(a + delta, -48.0, 11.0)
    g.linked = dict(
        getattr(g, "linked", None) or {},
        context_db=round(float(accent), 5),
        context_shape=shape.round(5).tolist(),
        context_peak=round(float(np.max(abs(delta))), 5),
    )
