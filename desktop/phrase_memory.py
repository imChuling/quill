"""Optional causal phrase prior. No Torch, disk access or fitting at key-down."""
from pathlib import Path
import zipfile
import zlib

import numpy as np

from desktop.behavior_model import SCALE

HIDDEN = 24
INPUT = 25
SHAPES = dict(ih=(3*HIDDEN, INPUT), hh=(3*HIDDEN, HIDDEN),
              bi=(3*HIDDEN,), bh=(3*HIDDEN,), out=(7, HIDDEN), bias=(7,))


def features(model, cue, previous):
    z = np.zeros(7) if previous is None else (previous-model.mean)/model.spread
    return np.concatenate((cue-model.start, cue, z.clip(-3, 3),
                           [float(previous is not None)],
                           np.log(model.spread/SCALE).clip(-1, 1))).astype(np.float32)


def read_weights(path):
    try:
        if not path.is_file() or path.stat().st_size > 65536:
            return None
        with zipfile.ZipFile(path) as f:
            if (len(f.infolist()) != len(SHAPES)
                    or any(i.file_size > 12000 for i in f.infolist())):
                return None
        with np.load(path, allow_pickle=False) as data:
            w = {key: data[key] for key in SHAPES}
        if all(x.shape == SHAPES[k] and x.dtype == np.float32
               and np.all(np.abs(x) < 16) for k, x in w.items()):
            return w
    except (OSError, KeyError, ValueError, TypeError, EOFError, zlib.error, zipfile.BadZipFile):
        pass
    return None


def step(w, x, hidden):
    h = np.zeros(HIDDEN, np.float32) if hidden is None else hidden
    a = w["ih"] @ x + w["bi"]
    b = w["hh"] @ h + w["bh"]
    n = HIDDEN * 2
    gates = 1 / (1 + np.exp(-(a[:n]+b[:n]).clip(-30, 30)))
    candidate = np.tanh(a[n:] + gates[:HIDDEN]*b[n:])
    state = candidate + gates[HIDDEN:]*(h-candidate)
    return w["out"] @ state + w["bias"], state



class PhraseMemory:
    """Fit recording-specific responses to a shared recurrent representation."""

    @classmethod
    def load(cls, model):
        if model is None or np.count_nonzero(model.before >= 0) < 3:
            return None
        from neural.neural_take import USER_STYLES_DIR

        w = read_weights(Path(USER_STYLES_DIR).parent / "phrase_gru.npz")
        return cls(model, w) if w else None

    def __init__(self, model, weights):
        self.weights = weights
        states, estimates = [], []
        for cue, i in zip(model.cues, model.before):
            prev = model.targets[i] if i >= 0 else None
            h = states[i] if i >= 0 else None
            z, h = step(weights, features(model, cue, prev), h)
            states.append(h)
            estimates.append(z)
        # Adapt the recurrent readout, regularized towards its shared prior.
        # No prior on average level: rely on the capture's own centre.
        h = np.array(states, float)
        self.center = h.mean(0)
        # Short takes support adapting dynamics & separation more than
        # excursion, colour or duration. Keep those close to the prior.
        amount = np.array([1., 1., .15, .15, .75, .15, .15])
        self.bias = np.mean(estimates, 0) * amount
        self.keys = h - self.center
        residual = (model.z - estimates).clip(-2.5, 2.5)
        self.adapter = np.linalg.solve(
            self.keys.T @ self.keys + np.eye(HIDDEN)*6, self.keys.T @ residual) * amount
        self.innovation = (model.z - (np.array(estimates) - self.bias
                                     + self.keys @ self.adapter)).clip(-2, 2)
        # The size of *changes* matters in addition to the range of accents.
        valid = model.before >= 0
        jumps = model.z[valid] - model.z[model.before[valid]]
        self.travel = np.mean(np.abs(jumps).clip(0, 3), 0)

    def response(self, model, cue, prev, hidden):
        prior, state = step(self.weights, features(model, cue, prev), hidden)
        key = state - self.center
        z = prior - self.bias + key @ self.adapter
        return z.clip(-1.8, 1.8), state

    def choose(self, m, cue, last, walk, cost):
        z, h = self.response(m, cue, last.values, last.memory)
        cost += 0.14 * np.sum((self.keys - (h - self.center))**2, axis=1)
        # Match the donor's short-run accent/connection changes. Retain
        # a complete measured innovation, including vibrato and attack.
        w = np.array([1., 1., .3, .35, .45, .2, .15])
        diff = np.abs(m.z - m.z[walk[0]])
        recent = np.abs(np.diff(m.z[walk[:5]], axis=0)).sum(0)
        due = (min(len(walk), 5)*self.travel - recent).clip(0, 2.5)
        cost += .22 * (abs(diff-due) @ w)
        cost += .16 * (((m.z-z)**2) @ w)
        return z, h
