"""One-take articulation transfer for the native keyboard.

A fit belongs to B and only predicts a relative separation. The receiving
voice supplies the depth scale. No input from the next key or the source gap.
"""
from dataclasses import dataclass
import json

import numpy as np
from scipy.stats import rankdata

from desktop.boundary import ramp

KNOTS = np.array([.10, .25, .50, .75, .90])


def predictors(now, previous=None):
    direction, leap, repeat, pace = now[:4]
    turn = change = 0.
    if previous is not None:
        turn = -direction * previous[0]
        change = min(1., max(-1., pace - previous[3]))
    return np.array([direction, leap, repeat, pace, change, turn, repeat*pace, leap*pace])


@dataclass(frozen=True)
class Interpretation:
    centre: np.ndarray
    weights: np.ndarray
    depths: np.ndarray
    count: int

    @classmethod
    def fit(cls, model):
        if model is None:
            return None
        return cls.estimate(model.cues, model.before, model.targets[:, 1])

    @classmethod
    def estimate(cls, cues, before, depth):
        n = len(depth)
        if n < 5 or not np.isfinite(depth).all() or not np.isfinite(cues[:, :4]).all():
            return None
        scale = np.quantile(depth, KNOTS)
        if scale[-1] - scale[0] < 1.:
            return None
        features = np.stack([predictors(c, cues[j] if j >= 0 else None)
                             for c, j in zip(cues, before)])
        centre = features.mean(0)
        x = features - centre
        y = (rankdata(depth) - .5) / n - .5
        # A prior of three observations per direction protects short captures.
        w = np.linalg.solve(x.T @ x + 3. * np.eye(x.shape[1]), x.T @ y)
        return cls(centre, w, scale, n)

    def predict(self, cue, previous=None):
        x = predictors(cue, previous) - self.centre
        return float(np.clip(.5 + x @ self.weights, .10, .90))


def capture_scale(audio, sr, style):
    """Only five robust quantiles are retained in T. No note sequence."""
    from analysis.connection import boundary_dips

    with np.load(style, allow_pickle=False) as data:
        rows = json.loads(str(data["meta"]))
    if len(rows) < 6:
        return None
    spans = [(r["t_on"], r["t_on"] + r["dur"]) for r in rows]
    valid = [b["note_idx"] == a["note_idx"] + 1 and min(a["dur"], b["dur"]) >= .12
             and .05 <= b["t_on"] - a["t_on"] <= 2.5
             and b["t_on"] - a["t_on"] - a["dur"] < .35
             for a, b in zip(rows, rows[1:])]
    mono = np.asarray(audio)
    if mono.ndim == 2:
        mono = mono.mean(axis=1)
    dips = boundary_dips(mono, sr, spans)
    d = dips[np.isfinite(dips) & np.asarray(valid)]
    if len(d) < 5:
        return None
    return np.quantile(d.clip(0, 34), KNOTS).tolist()


def read_scale(values):
    if not isinstance(values, list) or len(values) != len(KNOTS):
        return None
    if not all(type(x) in (int, float) and 0 <= x <= 34 for x in values):
        return None
    return np.asarray(values) if min(np.diff(values)) >= 0 else None


@dataclass(frozen=True)
class Target:
    rank: float
    depth: float
    strength: float
    adapted: bool
    centre: float

    def realize(self, audio, sr, join):
        """Use the decoded attack itself to estimate how much control remains.

        Never boost a near-silent transient. End before the DDSP worker's
        overlap. This is the incoming voice, not the final two-voice mixture.
        """
        lo = round(join * sr)
        hi = lo + round(.021 * sr)
        body = audio[round(.080 * sr):round(.101 * sr)]
        if not len(body) or lo < 0 or hi >= len(audio):
            return
        early = audio[lo:hi]
        power = float(early @ early) / len(early)
        if power < 1.e-6:
            return
        baseline = float(body @ body) / len(body)
        if baseline < 1.e-6 or not np.isfinite(power + baseline):
            return
        dip = 10. * np.log10(baseline / power)
        # Smooth attack-only residual. Preserve body, release, noise generator
        # and the original pitch and oscillator phase.
        # Limit the constant term separately. A large receiver offset
        # otherwise pins every onset to the same gain ceiling.
        bias = 2.5 * np.tanh((dip - self.centre) / 2.5)
        delta = np.clip((bias + self.centre - self.depth) * self.strength, -8., 4.)
        t = np.arange(min(len(audio), round(.092 * sr))) / sr
        window = ramp(t / .012) * (1. - ramp((t - join - .012) / .054))
        part = audio[:len(t)]
        if delta > 0.:
            # Leave peak headroom in the presence of a sharp bow transient.
            delta = min(delta, max(0., 20. * np.log10(.90 / max(np.max(abs(part)), 1.e-6))))
        part *= np.exp2(delta * window / 6.0206)


def request(model, cue, previous, scale, strength):
    if model is None or cue is None or strength <= 0:
        return None
    u = model.predict(cue, previous)
    # Don't let a different recording's global level overwrite phrasing.
    # Uncalibrated timbres use the donor scale and remain explicitly flagged.
    levels = model.depths if scale is None else .65 * scale + .35 * model.depths
    # Ridge predicts a conditional mean, narrower than individual gestures.
    # Restore contrast around the middle without stretching a flat take.
    span = min(12., float(levels[-1] - levels[0]))
    relative = .5 * span * np.tanh(5. * (u - .5))
    depth = np.clip(levels[2] + relative, 0., 34.)
    return Target(u, float(depth), float(min(strength, 1.)), scale is not None,
                  float(levels[2]))

