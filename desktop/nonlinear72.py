"""Pitch-, touch- and phase-conditioned response for Native DDSP.

All coefficient tables belong to the receiver. No source labels, note
durations or future key events enter the transfer function.
"""

from dataclasses import dataclass
import numpy as np
from desktop.boundary import ramp
from desktop.acoustics import GRID, FPS
from desktop.sequence70 import slow


@dataclass(frozen=True)
class State:
    touch: float
    within: float
    held: float
    support: float


class Receiver:
    """Cache local power-weighted slope contrasts at load, before key down."""

    def __init__(self, info):
        self.table = None
        self.local = True
        surface = info.get("continuous")
        if not surface:
            return
        beta = np.asarray(surface["beta"], float)[:, :6]
        power = np.power(10.0, np.asarray(surface["body"], float)[:, :6] / 10.0)
        trust = np.asarray(surface["trust"], float)[:, :6]
        if beta.shape != (len(GRID), 6, 6) or not np.isfinite(beta).all():
            return

        def band(start, end):
            w = power[:, start:end]
            w = w / np.maximum(1e-12, w.sum(axis=1, keepdims=True))
            return (w[:, :, None] * beta[:, start:end]).sum(axis=1), (
                w * trust[:, start:end]
            ).sum(axis=1)

        high, h = band(2, 6)
        low, l = band(0, 2)
        diff = high - low
        self.table = np.stack([diff[:, 1], diff[:, 3], np.sqrt(h * l)], axis=1)
        self.average = np.average(self.table, axis=0, weights=self.table[:, 2] + 0.01)

    def key(self, pitch, velocity):
        if self.table is None:
            return State(0.0, 0.0, 0.0, 0.0)
        i = int(np.clip(round(pitch) - GRID[0], 0, len(GRID) - 1))
        w, h, c = self.table[i] if self.local else self.average
        return State(
            float(np.tanh((velocity - 88) / 31)),
            float(np.tanh(w / 5)),
            float(np.tanh(h / 4)),
            float(np.sqrt(np.clip(c, 0, 1))),
        )


def level(goal, plan, state):
    """Match relative, slow dynamics without adding a second waveform pass."""
    target, amount, enabled, _ = plan
    n = min(len(goal), len(target.weight))
    if not enabled or n <= 40:
        return goal
    raw = goal[:n]
    slow_db = slow(raw, 0.043)
    anchor = raw[20:32].mean()
    move = target.level[:n]
    # Softer strikes have more headroom for a crescendo. Narrow responses
    # stay bounded. Keep fast pulses and the existing release untouched.
    compression = 0.08 * state.support * state.within * state.touch
    aim = move * (1.10 - compression * np.tanh(move / 4))
    residual = anchor + aim - slow_db
    limit = 5.2 - 0.55 * state.touch
    extra = limit * np.tanh(residual / limit) * amount * target.weight[:n]
    extra = np.minimum(extra, 3.65 * ramp((raw + 27) / 12))
    result = goal.copy()
    result[:n] = np.where(target.weight[:n] > 0, (raw + extra).clip(-48, 11), raw)
    return result


def differential(target, state, actual, response, gate, n):
    """Predict nonlinear upper/lower movement and correct remaining error.

    Response near a spectral null or extrapolated register is less reliable.
    Saturation limits large mismatches, without creating missing partials.
    """
    db = target.level[:n]
    motion = target.colour[:n]
    late = 1 - np.exp(-np.maximum(np.arange(n) / FPS - 0.16, 0) / 0.34)
    sensitivity = (
        1 - 0.55 * state.support
    ) * response + 0.55 * state.support * state.within
    # A smooth saturating input-output curve about the current MIDI touch.
    bias = 0.58 * state.touch
    predicted = 6 * sensitivity * (np.tanh(bias + db / 6) - np.tanh(bias))
    predicted += state.support * state.held * late
    desired = motion + 0.19 * np.tanh((predicted - motion) / 3) * 3
    trust = np.minimum(1.0, gate * 1.25)
    limit = 5.6 - 0.45 * state.touch * sensitivity
    return limit * np.tanh((desired - actual) / limit) * trust
