"""Transfer a slide-placement prior, never source MIDI or waveform samples."""

import json
import numpy as np
from scipy.special import expit, logit


def eligible(x):
    # Inverse of behavior_model.context's first two bounded coordinates.
    step = np.rint(5 * np.arctanh(np.clip(x[..., 0], -0.999, 0.999)))
    return (abs(step) >= 1) & (abs(step) <= 9) & (x[..., 3] >= np.log2(0.15 / 0.42))


def compatible(x, travel):
    # Reserve a glide for motion into the target, not within-note scoops.
    step = np.rint(5 * np.arctanh(np.clip(x[..., 0], -0.999, 0.999)))
    frac = travel / (100 * np.where(step == 0, 1.0, step))
    return eligible(x) & (frac >= 0.15) & (frac <= 1.35)


def movement(cents):
    return float(np.median(cents[24:40]) - np.median(cents[:3]))


def features(x):
    direction, size, _, pace, prior, leap, _, last = np.moveaxis(np.asarray(x), -1, 0)
    return np.stack(
        [
            np.ones_like(size),
            np.sign(direction),
            size,
            size**2,
            size < 0.22,
            pace,
            last,
            pace**2,
            pace * size,
            prior * direction,
            leap,
            np.abs(pace - last),
        ],
        axis=-1,
    )


def read_prior():
    from neural.neural_take import USER_STYLES_DIR

    f = USER_STYLES_DIR.parent / "slide_context.json"
    try:
        if not f.is_file() or f.stat().st_size > 4000:
            return None
        data = json.loads(f.read_text())
        if not isinstance(data, dict) or data.get("version") != 1:
            return None
        v = np.asarray(data["weights"], float)
        if v.shape == (12,) and np.isfinite(v).all() and np.max(abs(v)) < 15:
            return v
    except (ValueError, KeyError, OSError, TypeError, OverflowError):
        pass
    return None


class SlideMap:
    def __init__(self, x, y, weights):
        ok = eligible(x)
        self.x = x[ok]
        self.y = y[ok].astype(float)
        self.sites = np.flatnonzero(y & ok)
        self.weights = weights
        n = len(self.y)
        prior = (
            expit(features(self.x) @ weights)
            if weights is not None
            else np.full(n, 0.07)
        )
        ref = float(prior.mean()) if n else 0.07
        self.rate = (self.y.sum() + 12 * ref) / (n + 12)
        # A single capture adjusts the intercept of the pooled model.
        self.offset = logit(np.clip(self.rate, 0.001, 0.999)) - logit(
            np.clip(ref, 0.001, 0.999)
        )
        self.residual = self.y - expit(logit(prior.clip(0.001, 0.999)) + self.offset)

    def predict(self, q):
        base = (
            expit(features(q) @ self.weights + self.offset)
            if self.weights is not None
            else self.rate
        )
        dist = (self.x - q) / np.array([0.76, 0.48, 1.0, 0.74, 1.6, 1.4, 2.0, 1.4])
        w = np.exp(-0.5 * np.sum(dist * dist, axis=-1))
        return float(np.clip(base + (w @ self.residual) / (6.0 + w.sum()), 0.001, 0.85))

    @classmethod
    def fit(cls, player):
        policy = player.policy
        m = policy.fit_model
        x = m.x * m.scale
        delta = np.array(
            [movement(player.bank.trajectories[i, 0]) for i in policy.rows]
        )
        return cls(x, (m.labels[:, 1] > 0) & compatible(x, delta), read_prior())

    def select(self, x, w, rows, available, connected, elapsed, step, balance):
        """Rank by held-piece evidence; keep the actual gesture local to B."""
        if (
            not connected
            or not 1 <= abs(step) <= 9
            or elapsed < 0.15
            or not len(self.sites)
        ):
            return 0.0, None
        prob = (
            float(expit(features(x) @ self.weights))
            if self.weights is not None
            else self.predict(x)
        )
        # This is a playing threshold, distinct from a probability forecast.
        # Reduce the gate slightly for frequent sliders. After a slide a
        # bounded refractory term discourages a train of consecutive glides.
        gate = np.clip(0.112 - 0.35 * self.rate, 0.075, 0.105) + 0.16 * max(
            0.0, -balance
        )
        if prob < gate:
            return prob, None
        i = self.sites[int(np.argmax(w[self.sites]))]
        row = int(rows[i])
        return prob, row if row in available else None
