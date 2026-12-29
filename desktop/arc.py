"""Causal multi-note phrasing. Only B is indexed, only T renders.

Encode the same pitch and onset prefix at capture and at play time.
Do not use the target note's duration, phrase end, or absolute register.
"""

import numpy as np
from desktop.boundary import ramp
from neural.perform import FPS

MODE = "label_arc"


def advance(state, step, dt):
    # Leaky pitch displacement, path length, elapsed support, pace and turns.
    # Bounded in time so playing tempo, not the number of events, sets memory.
    dt = max(0.055, dt)
    decay = np.exp(-dt / 1.65)
    move = float(np.clip(step, -9.0, 9.0))
    old = state if state is not None else np.zeros(6)
    turn = float(old[5] * move < -0.55)
    age = min(old[2] + dt, 5.0)
    state = np.array(
        [
            old[0] * decay + move,
            old[1] * decay + abs(move),
            age,
            old[3] * decay + 1.0,
            old[4] * decay + turn,
            move,
        ]
    )
    rel = np.log2(dt * state[3] / max(0.1, 1.65 * (1 - np.exp(-age / 1.65))))
    return state, np.array(
        [
            np.tanh(state[0] / 5.0),
            np.tanh(state[1] / 10.0),
            np.tanh(age / 1.8),
            np.clip(rel, -1.0, 1.0),
            np.tanh(state[4] / 2.0),
        ]
    )


class Arc:
    """Take-specific contextual neighbourhoods and dynamics of adjacent gestures."""

    @classmethod
    def fit(cls, bank, nav):
        lookup = {r: i for i, r in enumerate(bank.rows)}
        history = np.zeros((len(bank.rows), 5))
        previous = np.full(len(bank.rows), -1, int)
        state = None
        pitches = np.rint(nav.pitch)
        for i in range(1, len(nav.rows)):
            dt = nav.time[i] - nav.time[i - 1]
            if not 0.055 <= dt <= 2.6:
                state = None
                continue
            state, h = advance(state, pitches[i] - pitches[i - 1], dt)
            j = lookup.get(nav.rows[i])
            if j is None:
                continue
            history[j] = h
            if dt <= 1.5:
                previous[j] = lookup.get(nav.rows[i - 1], -1)
        return cls(history, previous)

    def __init__(self, history, previous):
        self.history = history
        self.previous = previous
        self.reset()

    def reset(self):
        self.state = self.motion = self.cue = None
        self.level = self.change = self.carry = 0.0

    def predict(self, bank, cue, h, velocity, motion=None):
        base = bank.distribution(None, velocity, False)
        if cue is None:
            return base
        local = bank.distribution(cue, velocity, True)
        # Broader match over several notes. Shrink if no close precedents.
        d = ((self.history - h) * [1.45, 0.86, 0.8, 0.72, 0.95]) ** 2
        w = (
            np.exp(-d.sum(axis=1) - 0.35 * ((bank.x - cue) ** 2).sum(axis=1))
            * bank.base
        )
        # We only ever condition on the model's own previous motion at play time.
        good = self.previous >= 0
        if motion is not None and good.sum() >= 5:
            e = bank.z[self.previous[good]] - motion
            adjacency = np.exp(-np.minimum(20.0, (e * e).sum(axis=1)) / 7.0)
            w[good] *= np.clip(
                (0.25 + adjacency) / (0.25 + adjacency.mean()), 0.42, 1.7
            )
        # Five effective local examples protect the short-context model
        # when this take has very few similar phrase prefixes.
        return (w + 5.0 * local) / (w.sum() + 5.0)

    def listen(self, bank, step, dt, cue, velocity):
        self.carry = self.level
        if cue is None:
            self.reset()
            return bank.distribution(None, velocity, False)
        self.state, self.cue = advance(self.state, step, dt)
        return self.predict(bank, cue, self.cue, velocity, self.motion)

    def commit(self, bank, w, chosen, dt):
        mean = w @ bank.z
        last = mean if self.motion is None else self.motion
        a = np.exp(-dt / 0.94)
        self.motion = 0.52 * bank.z[chosen] + 0.48 * (a * last + (1 - a) * mean)
        # Retain the take's own relative dynamics. Separate a phrase-scale
        # course from the local wiggles already carried by Continuity.
        centre = bank.distribution(None, 86, False) @ bank.y
        delta = w @ bank.y - centre
        accent = bank.y[chosen, 5] - centre[5]
        self.level = float(
            np.clip(a * self.carry + (1 - a) * (delta[5] + 0.4 * accent), -2.1, 2.1)
        )
        self.change = float(
            np.clip(
                0.26 * delta[4] + 0.09 * (bank.y[chosen, 4] - centre[4]), -0.85, 0.85
            )
        )

    def apply(self, g):
        # Slow pressure follows B, but the receiving T defines the spectral
        # response through the existing continuous excitation map.
        n = min(len(g.boundary.goal), len(g.flow_weight), len(g.force_curve))
        t = np.arange(n) / FPS
        u = ramp((t - 0.04) / 0.31)
        trend = (
            self.carry
            + u * (self.level - self.carry)
            + self.change * ramp((t - 0.19) / 0.54)
        )
        gain = g.flow_weight[:n] * (1 - ramp((t - g.linked["end"] + 0.01) / 0.21))
        move = gain * 1.8 * np.tanh(trend / 1.8)
        g.boundary.goal[:n] = np.clip(g.boundary.goal[:n] + move, -48.0, 9.0)
        force = g.force_curve[:n]
        force += 0.085 * move * np.maximum(0.0, 1 - abs(force))
        g.linked["arc_db"] = [
            round(v, 4) for v in (self.carry, self.level, self.change)
        ]
