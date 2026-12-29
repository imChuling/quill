"""Shared and recording-specific vibrato statistics. Fit per B, never per T.
Features are defined on a causal MIDI prefix. The target duration, register,
source spectrum, identity and technique instructions are not model inputs.
"""

from dataclasses import dataclass

import numpy as np

from desktop.evolution import AGE

MODE = "label_residual"
AGE_AXIS = (AGE - AGE.mean()) / (AGE[-1] - AGE[0]) * 2
BOUNDS = ((0.0, 35.0), (3.8, 8.2))


def grid(x):
    """Per-age intercept plus common and age-varying context."""
    return np.column_stack(
        (np.eye(len(AGE)), np.broadcast_to(x, (len(AGE), 6)), AGE_AXIS[:, None] * x)
    )


def samples(rows, index):
    x = np.stack([grid(r.x) for r in rows])
    y = np.stack([r.rate if index else r.depth for r in rows])
    keep = np.isfinite(y)
    if index:
        keep &= y > 0
    return x[keep], y[keep], int(np.sum(np.any(keep, axis=1)))


def ridge(x, y, penalty):
    return np.linalg.solve(x.T @ x + np.diag(np.repeat(penalty, [len(AGE), 6, 6])), x.T @ y)


def population(banks, index):
    # Equal weight per reference, remove its intercept before estimating slopes.
    xx = []
    yy = []
    means = []
    for rows in banks:
        if not rows:
            continue
        x, y, n = samples(rows, index)
        if n < 3:
            continue
        s = np.sqrt(len(y))
        xx.append((x - x.mean(0)) / s)
        yy.append((y - y.mean()) / s)
        means.append((x.mean(0), y.mean()))
    w = ridge(np.vstack(xx), np.hstack(yy), (0.8, 2.0, 4.0))
    w[: len(AGE)] += np.mean([b - a @ w for a, b in means])
    return w


@dataclass(frozen=True)
class Channel:
    common: np.ndarray
    offset: float
    local: np.ndarray
    scalar: float
    count: int
    index: int

    @classmethod
    def fit(cls, rows, index, prior):
        x, y, n = samples(rows, index)
        if n < 3:
            return None
        # One note can contribute up to eight overlapping windows.
        # Do not count each window as an independent observation.
        scale = np.sqrt(n / len(y))
        residual = y - x @ prior
        offset = residual.mean() * n / (n + 1.0)
        centered = x - x.mean(0)
        w = ridge(centered * scale, (residual - residual.mean()) * scale, (7.0, 16.0, 32.0))
        w[: len(AGE)] -= x.mean(0) @ w
        return cls(prior, float(offset), w, float(y.mean()), n, index)

    def matrix(self, stage="full"):
        w = self.common.copy()
        if stage != "common":
            w[: len(AGE)] += self.offset
        if stage == "full":
            w += self.local
        if stage == "scalar":
            w[:] = 0.0
            w[: len(AGE)] = self.scalar
        return np.column_stack((w[: len(AGE)], w[8:14] + AGE_AXIS[:, None] * w[14:]))

    def estimate(self, x, stage="full"):
        a = self.matrix(stage)
        return np.clip(a[:, 0] + a[:, 1:] @ x, *BOUNDS[self.index])


@dataclass(frozen=True)
class Signature:
    depth: Channel
    rate: Channel
    maps: np.ndarray
    base: np.ndarray

    @classmethod
    def fit(cls, rows, prior=None):
        if len(rows) < 4:
            return None
        if prior is None:
            from desktop.motion_prior import PRIOR

            prior = np.asarray(PRIOR)
        depth, rate = [Channel.fit(rows, i, prior[i]) for i in range(2)]
        if not depth or not rate:
            return None
        return cls(
            depth,
            rate,
            np.stack([depth.matrix(), rate.matrix()]),
            np.stack([depth.matrix("offset"), rate.matrix("offset")]),
        )

    def predict(self, x, contextual=True):
        maps = self.maps if contextual else self.base
        y = maps[:, :, 0] + maps[:, :, 1:] @ x
        return np.clip(y[0], 0.0, 35.0), np.clip(y[1], 3.8, 8.2)


def contours(signature, model, x, contextual):
    """Constrain predictions to measured B. No new onset, glide or timing change."""
    depth, rate = signature.predict(x, contextual)
    depth = np.clip(depth, model.depth - 5.0, model.depth + 5.0)
    rate = np.clip(rate, model.rate - 0.45, model.rate + 0.45)
    return depth, rate


def amplitude(signal, fps, onset, envelope, overall):
    """Softly calibrate the selected B gesture against its measured range.
    Only inspects the internally generated control, never future MIDI.
    """
    wave = signal[int((onset + 0.13) * fps) : int((onset + 0.79) * fps)]
    if len(wave) < 0.25 * fps or overall >= 25:
        return np.clip((envelope + 4.0) / (overall + 4.0), 0.68, 1.16)
    peak = np.sqrt(2.0 * float(wave @ wave) / len(wave))
    if peak < 4.0 or peak > 45.0:
        return np.clip((envelope + 4.0) / (overall + 4.0), 0.68, 1.16)
    return np.clip((envelope + 5.0) / (0.75 * peak + 0.25 * overall + 5.0), 0.67, 1.22)
