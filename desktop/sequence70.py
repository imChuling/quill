"""Causal note transitions and within-take relative energy/colour trajectories.
All donor-only statistics and curve interpolation are cached at style load.
"""

from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter1d
from desktop.boundary import ramp
from desktop.choice69 import Choice
from desktop.effort68 import FPS


def slow(x, seconds):
    return gaussian_filter1d(x, float(FPS) * seconds, mode="nearest")


def balance_path(colour, start, n):
    """Remove absolute timbre. Mask dropouts and fade band edges before smoothing."""
    out = np.zeros(n, np.float32)
    if colour is None or len(colour) < 2 or n < 52:
        return out
    time = np.arange(n) / FPS
    v = np.interp(
        (start + time) * 100, np.arange(len(colour)), colour, left=np.nan, right=np.nan
    )
    valid = np.isfinite(v)
    anchor = v[valid & (time >= 0.08) & (time < 0.15)]
    if len(anchor) < 0.04 * FPS or valid.mean() < 0.72:
        return out
    x = np.where(valid, v - np.median(anchor), 0.0).clip(-8, 8)
    support = slow(valid.astype(float), 0.050)
    y = slow(x, 0.050) / np.maximum(0.45, support)
    return (ramp((support - 0.56) / 0.37) * ramp((time - 0.105) / 0.09) * y).astype(
        np.float32
    )


def template(curves, limit=1.6):
    """Smooth robust trajectory, supported by at least three independent rows.
    Never fill a held tail by looping the preceding waveform."""
    n = min(int(FPS * limit), max(map(len, curves), default=0))
    if not n:
        return np.zeros(0, np.float32)
    matrix = np.full((len(curves), n), np.nan, np.float32)
    for i, x in enumerate(curves):
        matrix[i, : min(n, len(x))] = x[:n]
    stop = int((np.isfinite(matrix).sum(0) >= 3).sum())
    if stop < 0.42 * FPS:
        return np.zeros(0, np.float32)
    return slow(np.nanmedian(matrix[:, :stop], axis=0), 0.042).astype(np.float32)


def descriptor(x, span):
    j = max(1, min(len(x), round(span * FPS)))
    return np.array([x[j - 1] / 3, (x[j - 1] - x[max(0, j - round(0.15 * FPS))]) / 2])


@dataclass(frozen=True)
class Body:
    motion: np.ndarray
    balance: np.ndarray
    weight: np.ndarray
    end: float


def body(c, colour, prior):
    n = max(len(prior), len(c.level))
    t = np.arange(n) / FPS
    # For short exemplars taper into a supported common development. For
    # long ones preserve the measured deviations after support falls away.
    base = (
        np.pad(prior, (0, n - len(prior)), mode="edge") if len(prior) else np.zeros(n)
    )
    individual = np.pad(c.level, (0, n - len(c.level)), mode="edge")
    own = ramp((c.end - t) / 0.15)
    group = ramp((len(prior) / FPS - t) / 0.15)
    weight = group * (1 - 0.50 * own)
    goal = individual * (1 - weight) + weight * base
    # Smooth only the macro development. The existing renderer carries FM and pulses.
    x = slow(goal, 0.028)
    edge = max(c.end, len(prior) / FPS)
    mask = ramp((t - 0.125) / 0.105) * ramp((edge - t) / 0.165)
    colour = np.pad(colour, (0, n - len(colour))) * own
    return Body(
        x.astype(np.float32), colour.astype(np.float32), mask.astype(np.float32), edge
    )


class Sequence(Choice):
    def __init__(self, base, choice, meta, colour):
        super().__init__(base, choice.beta, set(choice.rows))
        self.transitions = True
        self.colour = True
        self.develop = True
        self.prior = template(
            [self.items[i].level for i in self.rows if self.items[i].end >= 0.55]
        )
        self.body = {}
        self.predecessors = np.zeros((len(self.rows), 2))
        self.known = np.zeros(len(self.rows), bool)
        self.support = np.minimum(1, self.end / 0.88)
        accepted = set(self.rows)
        for j, i in enumerate(self.rows):
            c = self.items[i]
            self.body[i] = body(
                c, balance_path(colour, meta[i]["t_on"], len(c.level)), self.prior
            )
            if i - 1 not in accepted:
                continue
            diff = meta[i]["t_on"] - meta[i - 1]["t_on"]
            prev = self.items[i - 1]
            if 0.2 < diff < prev.end + 0.40:
                self.known[j] = True
                self.predecessors[j] = descriptor(prev.level, diff)
        self.links = int(self.known.sum())

    def reset(self):
        super().reset()
        self.last = None
        self.last_row = None
        self.transition_used = False

    def settle(self, elapsed):
        self.last = None
        self.last_row = None
        if self.pending is not None:
            k, due = self.pending
            row = self.rows[self.active[k]]
            if elapsed >= due + 0.10:
                curve = self.body[row]
                self.last = descriptor(curve.motion, min(elapsed, curve.end))
                self.last_row = row
        super().settle(elapsed)

    def score(self, cue):
        near, p, evidence = super().score(cue)
        self.transition_used = False
        if not self.transitions:
            return near, p, evidence
        # Relative predecessor level and its last 150 ms direction, independent
        # of absolute pitch, T and future MIDI. Missing links remain neutral.
        weight = 0.50 * (self.support - 0.75)
        if self.last is not None and self.links >= 2:
            delta = self.predecessors - self.last
            quality = np.exp(-0.5 * np.sum(delta * delta, axis=1))
            weight += np.where(self.known, 0.95 * (quality - 0.4), 0)
            self.transition_used = True
        return np.maximum(0, near + weight), p, evidence

    def apply(self, q, g, amount):
        old = getattr(getattr(g, "boundary", None), "goal", None)
        if old is None:
            return
        super().apply(q, g, amount)
        report = getattr(g, "effort_report", None)
        if not report or self.pending is None:
            return
        row = report["row"]
        c = self.body[row]
        n = min(len(c.weight), len(old))
        if n < 40 or not np.all(np.isfinite(old[:n])):
            return
        current = g.boundary.goal[:n]
        strength = min(1.0, amount)
        w = c.weight[:n] * strength
        anchor = float(old[20:32].mean())
        if self.develop:
            # Correct the slow residual only. Keep existing rapid fluctuations
            # and leave at least 125 ms of onset entirely under the original T.
            error = anchor + c.motion[:n] - slow(current, 0.047)
            extra = w * (0.65 if report["locked"] else 0.88) * 4 * np.tanh(error / 4)
            # Respect the original silence gate and avoid raising a weak tail.
            extra = np.maximum(
                -4.5 - (current - old[:n]),
                np.minimum(
                    extra, 3.15 * ramp((old[:n] + 30) / 10) - (current - old[:n])
                ),
            )
            current[:] = np.where(w > 0, np.clip(current + extra, -48.0, 11.0), current)
        drive = g.action_drive
        if len(drive) < n:
            drive = np.pad(drive, (0, n - len(drive)))
        if self.colour:
            drive[:n] = np.where(
                w > 0,
                np.clip(drive[:n] + 0.55 * w * np.tanh(c.balance[:n] / 4.0), -1.0, 1.0),
                drive[:n],
            )
        g.action_drive = drive
        g.sequence_report = dict(
            row=row,
            predecessor=self.last_row,
            linked=self.transition_used,
            span=c.end,
            colour_peak=(
                float(np.max(np.abs(c.balance[:n] * w))) if self.colour else 0.0
            ),
            total_db=float(np.max(np.abs(current - old[:n]))),
        )
