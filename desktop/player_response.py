"""Learn a performance response from one recording. No score lookahead.

The learned map predicts *differences between performers* under a new task.
Its intercept never replaces the donor's centre, nor does the map convey
absolute register, identity, a backing track, or an instrument spectrum.
"""
from pathlib import Path
import json

import numpy as np

from desktop.behavior_model import SCALE

# Each dimension has an offset, a width, a typical step size and a
# response to eight causal cues. The learning code works per dimension.
WIDTH = 11
SHAPES = {"center": (7, WIDTH), "gain": (7, WIDTH, WIDTH), "trust": (7,)}


def cues(x, before):
    """Direction, leap, repetition, pace, space, turn, acceleration and run."""
    prev = x[before]
    ok = before >= 0
    return np.column_stack((x[:, :3], x[:, 3] * .5, x[:, 4],
                            -prev[:, 0]*x[:, 0]*ok,
                            (prev[:, 3]-x[:, 3]).clip(-1., 1.)*ok,
                            prev[:, 0]*ok))


def describe(m):
    q = cues(m.cues, m.before)
    design = q - q.mean(0)
    y = m.targets / SCALE
    centered = y - y.mean(0)
    # Keep the sensitivity to repetitions bounded for sparse phrases.
    ridge = design.T @ design + np.eye(q.shape[1])*2.
    slopes = np.linalg.solve(ridge, design.T @ centered)
    valid = m.before >= 0
    step = abs(y[valid]-y[m.before[valid]]).mean(0) if valid.any() else y.std(0)
    return np.column_stack((y.mean(0), y.std(0), step, slopes.T))


def read_map(path):
    try:
        if not path.is_file() or path.stat().st_size > 48000:
            return None
        data = json.loads(path.read_text())
        if data.get("version") != 1:
            return None
        w = {k: np.asarray(data[k], float) for k in SHAPES}
        if (all(a.shape == SHAPES[k] and np.all(abs(a) < 16) for k,a in w.items())
                and np.all((w["trust"] >= 0) & (w["trust"] <= 1))):
            return w
    except (OSError, ValueError, AttributeError, TypeError, OverflowError, KeyError, RecursionError):
        pass
    return None


def infer(w, signature):
    return np.einsum("ni,nij->nj", signature-w["center"], w["gain"])


class PlayerResponse:
    @classmethod
    def load(cls, model):
        from neural.neural_take import USER_STYLES_DIR

        w = read_map(Path(USER_STYLES_DIR).parent / "player_response.json")
        return cls(model, w) if w is not None else None

    def __init__(self, m, w):
        signature = describe(m)
        shared = infer(w, signature)
        n = len(m.rows)
        self.trust = w["trust"] * n/(n+8.)
        q = cues(m.cues, m.before)
        self.origin = q.mean(0)
        # Keep measured responses on this instrument. Cross-song evidence
        # shapes the direction but cannot replace a local contrast.
        self.slopes = ((.65*signature[:, 3:] + shared[:, 3:].clip(-.5, .5))
                       * (SCALE / m.spread)[:, None])
        self.local = (q-self.origin) @ self.slopes.T
        # Reliability is measured per descriptor across held musical tasks.
        # Prefer matching stable dimensions, even at the cost of a less
        # literal match to the query's interval.
        stable = np.maximum(0., np.diagonal(w["gain"], axis1=1, axis2=2))
        self.salience = stable[:, :3].mean(1).clip(0, .6)
        self.weights = np.array([1., 1., .6, .8, .7, .5, .35]) * (.35+self.salience)

    def adjust(self, m, cue, last, cost, z, residual):
        prev = last.cue
        turn, change, run = (0., 0., 0.) if prev is None else (
            -prev[0]*cue[0], min(1.,max(-1.,prev[3]-cue[3])), prev[0])
        q = np.array([*cue[:3], cue[3]*.5, cue[4], turn, change, run])
        expected = (self.slopes @ (q-self.origin)).clip(-1.4, 1.4)
        # Preserve the shape and spread of the donor. Transfer the
        # difference between the selected and current context only.
        blend = (.36 + .6*self.trust + .32*self.salience).clip(.35, .75)
        cost += .45 * (abs(self.local-expected) @ self.weights)
        return ((1-blend)*z + blend*expected,
                residual*(1-blend) + blend*(m.z-self.local))

