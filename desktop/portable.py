"""Conditional boundary behaviour for joined keys. Only relative MIDI history enters x.

The shared within-take slope is optional. Its intercept is never transferred.
A take supplies its own level and a regularised departure from the shared law.
"""

from dataclasses import dataclass
import json
import math
import numpy as np


def features(cue, last=None):
    direction, leap, repeat, pace = cue[:4]
    speed = math.tanh(pace)
    if last is None:
        turn = change = run = 0.0
    else:
        turn = -direction * last[0]
        change = math.tanh(pace - last[3])
        run = last[2]
    return np.array(
        [
            direction,
            leap,
            repeat,
            speed,
            change,
            turn,
            repeat * speed,
            leap * speed,
            run,
            repeat * run,
            abs(speed),
            abs(change),
            math.tanh((leap - 0.36) * 5),
        ]
    )


SIZE = 13


def design(cues, before):
    return np.stack(
        [features(c, cues[j] if j >= 0 else None) for c, j in zip(cues, before)]
    )


def observe(depth):
    # A probability of a deep valley and the expected depth in natural units.
    return np.column_stack((depth >= 10.0, np.clip(depth, 0.0, 34.0)))


def shared(examples):
    """Fit on development recordings only. Centre independently per recording."""
    gram = np.eye(SIZE) * 25.0
    cov = np.zeros((SIZE, 2))
    for x, depth in examples:
        y = observe(depth)
        z = x - x.mean(0)
        gram += z.T @ z
        cov += z.T @ (y - y.mean(0))
    return np.linalg.solve(gram, cov)


def read_prior(path):
    try:
        if path.is_file() and path.stat().st_size < 8192:
            data = json.loads(path.read_text())
            w = np.asarray(data["weights"], float)
            if (
                data["schema"] == "boundary64-1"
                and w.shape == (SIZE, 2)
                and np.isfinite(w).all()
                and np.max(abs(w)) <= 12
            ):
                return w
    except (OSError, TypeError, KeyError, ValueError, OverflowError, RecursionError):
        pass
    return None


@dataclass(frozen=True)
class Transfer:
    origin: np.ndarray
    baseline: np.ndarray
    weights: np.ndarray
    samples: int
    spread: float
    pooled: bool

    @classmethod
    def estimate(cls, x, depth, prior=None, penalty=4.0):
        if len(depth) < 6 or not (np.isfinite(depth).all() and np.isfinite(x).all()):
            return None
        y = observe(depth)
        centre = x.mean(0)
        z = x - centre
        w = np.zeros((SIZE, 2)) if prior is None else prior
        residual = y - y.mean(0) - z @ w
        correction = np.linalg.solve(z.T @ z + penalty * np.eye(SIZE), z.T @ residual)
        return cls(
            centre,
            y.mean(0),
            w + correction,
            len(depth),
            float(y[:, 1].std()),
            prior is not None,
        )

    @classmethod
    def load(cls, model):
        if model is None or len(model.rows) < 6:
            return None
        from neural import neural_take

        prior = read_prior(neural_take.USER_STYLES_DIR.parent / "boundary64.json")
        return cls.estimate(
            design(model.cues, model.before), model.targets[:, 1], prior
        )

    def forecast(self, x):
        pred = self.baseline + (x - self.origin) @ self.weights
        return np.clip(pred, [0.0, 0.0], [1.0, 34.0])


@dataclass(frozen=True)
class BoundaryPlan:
    probability: float
    depth: float
    strength: float

    def realize(self, audio, sr, join, gesture=None, fps=250, *, restrike=False):
        """Closed-loop attack trim after DDSP, before the existing handover.

        Measure the incoming voice only. At low confidence leave more of the
        native transient. Keep the body, pitch, duration and noise source.
        """
        begin = round(join * sr)
        end = round(0.125 * sr)
        if begin < 0 or begin > round(0.032 * sr) or len(audio) < end:
            return 0.0
        part = audio[:end]
        early = part[begin : begin + round(0.020 * sr)]
        body = part[round(0.083 * sr) : end]
        a, b = float(early @ early) / len(early), float(body @ body) / len(body)
        if min(a, b) < 1.0e-6 or not np.isfinite(a + b):
            return 0.0
        # Estimate relative mid-note levels from the already scheduled
        # controls. Neither a future note-off nor a later buffer is used.
        offset = 0.0
        if gesture is not None:
            goal = gesture.boundary.goal
            if len(goal) >= round(0.30 * fps):
                ref = np.median(goal[round(0.16 * fps) : round(0.30 * fps)])
                local = np.median(goal[round(0.083 * fps) : round(0.125 * fps)])
                offset = np.clip(ref - local, -3.0, 3.0) + 0.5 * np.clip(
                    getattr(gesture, "prior_db", ref) - ref, -6.0, 6.0
                )
        err = 10.0 * math.log10(b / a) + offset - self.depth
        if not math.isfinite(err):
            return 0.0
        err = math.copysign(max(0.0, abs(err) - 0.8), err)
        headroom = max(
            0.0, 20 * math.log10(0.86 / max(1.0e-6, float(np.max(abs(part)))))
        )
        # A separate excitation keeps its leading breath or bow onset. Never
        # raise that noisy transient to manufacture a smoother connection.
        if restrike:
            # A hard cutoff collapses strong re-articulations to one depth.
            if getattr(gesture, "held_restrike", False):
                # Keep the first 12 dB of a measured break, then soften the knee.
                gain = (max(-12., min(0., err)) + 10.*math.tanh(min(0., err+12.)/10.))*self.strength
            else:
                gain = 15.0 * math.tanh(min(err, 0.0) / 15.0) * self.strength
        else:
            gain = min(headroom, 3.5, max(-9.0, err)) * self.strength
        t = np.arange(end) / sr
        start = np.clip(t / 0.009, 0.0, 1.0)
        fall = np.clip((t - join - 0.018) / 0.067, 0.0, 1.0)
        weight = start * start * (3 - 2 * start) * (1 - fall * fall * (3 - 2 * fall))
        part *= np.exp2(weight * gain / 6.020599913)
        return float(gain)


def plan(player, pitch, previous, now, strength):
    """Read the physical inter-onset time before legacy retrieval compresses it."""
    from desktop.behavior_model import context

    model = getattr(player, "portable", None)
    last = getattr(player, "portable_cue", None)
    player.portable_cue = None
    if (
        model is None
        or player.envelope != "sustain"
        or previous < 0
        or player.last_on is None
        or player.last_pitch != previous
        or not 0.07 <= now - player.last_on <= 2.5
        or strength <= 0.0
    ):
        return None
    cue = context(pitch - previous, now - player.last_on, 0.0)
    player.portable_cue = cue
    p, depth = model.forecast(features(cue, last))
    # Compress extremes into the reproducible range of an overlapping attack.
    amount = (
        min(1.0, strength)
        * min(1.0, model.samples / 12.0)
        * (0.72 + 0.28 * abs(2 * p - 1))
    )
    return BoundaryPlan(float(p), float(min(depth, 26.0)), float(amount))
