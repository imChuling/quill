"""Observed runs, sequential retrieval and supported sustain development.

All entries on the behavior side use relative pitch or energy. The separate
receiver memory below only carries T's own response over connected keys.
"""

import numpy as np
from scipy.ndimage import median_filter, gaussian_filter1d

from desktop.boundary import ramp
from desktop.gesture_clock import AGE, GestureClock

MODE = "label_sequence"


def runs(hz, hop):
    """Non-repeating connected motion. Test the approach as well as the shelf.

    Require three distinct centres spanning a minor third, with fast crossings
    and quiet interiors. A wide sinusoidal excursion usually fails both.
    """
    if not 0.001 <= hop <= 0.012 or len(hz) < 12:
        return []
    p = 69 + 12 * np.log2(np.maximum(np.asarray(hz), 1.0) / 440)
    p = median_filter(np.where(np.isfinite(p), p, -90.0), 3)
    bins = np.rint(p)
    cuts = np.r_[0, np.flatnonzero(np.diff(bins)) + 1, len(p)]
    shelves = []
    for i in np.flatnonzero((np.diff(cuts) * hop >= 0.034) & (bins[cuts[:-1]] >= 20)):
        a, b = cuts[i : i + 2]
        n = b - a
        v = p[a + n // 5 : b - n // 5]
        k = np.median(v)
        if (
            np.ptp(v) < 0.49
            and np.count_nonzero(abs(v - k) <= 0.135) * hop >= 0.032
            and abs(k - bins[a]) <= 0.29
        ):
            shelves.append((a, b, k))
    found = []
    for j in range(1, len(shelves) - 1):
        a, b, c = shelves[j - 1 : j + 2]
        x, y, z = a[2], b[2], c[2]
        if not (
            max(x, y, z) - min(x, y, z) >= 2.8 and min(abs(y - x), abs(z - y), abs(z - x)) >= 0.76
        ):
            continue
        if (y - x) * (z - y) < 0 and abs(z - x) < 1.35:
            continue
        if max(abs(y - x), abs(z - y)) > 7.2 or max(b[0] - a[1], c[0] - b[1]) * hop > 0.034:
            continue
        start = (a[1] + b[0]) * 0.5 * hop
        end = (b[1] + c[0]) * 0.5 * hop
        if not (0.046 <= end - start <= 0.166 and 0.042 <= start - a[0] * hop <= 0.27):
            continue
        if min(p[a[1] - 1 : c[0] + 1]) < min(x, y, z) - 0.5:
            continue
        if max(p[a[1] - 1 : c[0] + 1]) > max(x, y, z) + 0.5:
            continue
        # Exclude smooth glissandi walking through semitone bins.
        if (
            min(np.max(abs(np.diff(p[u[1] - 2 : v[0] + 2]))) / hop for u, v in ((a, b), (b, c)))
            < 24
        ):
            continue
        found.append((float(start), float(end), float(y), float(y - x)))
    return found


class SequenceClock(GestureClock):
    def __init__(self, moves, bodies):
        super().__init__(sorted(moves, key=lambda m: m.start), bodies)
        self.reset()
        self.follow = {}
        self.incoming = {}
        for a, b in zip(self.moves, self.moves[1:]):
            if abs(b.start - a.start - a.duration) < 0.025:
                self.follow[a.start] = b
                self.incoming[b.start] = a
        self.support = None
        # Cross-note shrinkage, using only observed stable frames. A short
        # note neither votes with a repeated last value nor imputes silence.
        curves = [b.curve for b in bodies.values() if len(b.curve) >= 58]
        if len(curves) >= 3:
            n = sorted(map(len, curves))[-3]
            matrix = np.full((len(curves), n), np.nan)
            for j, c in enumerate(curves):
                matrix[j, : min(n, len(c))] = c[:n]
            centre = np.nanmedian(matrix, axis=0)
            scatter = np.nanmedian(abs(matrix - centre), axis=0)
            self.support = (
                gaussian_filter1d(centre, 5.0, mode="nearest"),
                gaussian_filter1d(scatter, 5.0, mode="nearest"),
            )

    def reset(self):
        self.last = self.when = self.carry = None
        self.previous_step = self.pending = None
        self.continued = False

    def begin(self, g):
        # key_history is committed by the preceding MIDI render. An
        # intervening manual articulation or an unrelated mode breaks it.
        history = g.player.key_history
        if (
            not history
            or self.when is None
            or self.when != history[2]
            or not 0 < g.now - self.when < 0.48
        ):
            self.reset()
        self.when = g.now
        self.pending, self.last = self.last, None

    def choose(self, delta, interval, velocity):
        self.continued = False
        base = super().choose(delta, interval, velocity)
        successor = self.follow.get(self.pending)
        previous = self.previous_step if self.pending is not None else None
        self.previous_step = delta
        if base is None:
            return
        # For a second rapid step, prefer a source with the same incoming
        # direction. This distinguishes runs from two-key alternation.
        if previous and delta:
            options = [
                m
                for m in self.fast[int(np.sign(delta))]
                if m.start in self.incoming
                and self.incoming[m.start].step * previous > 0
                and 0.44 * interval <= m.duration <= 1.8 * interval
            ]
            if options:
                base = min(
                    options,
                    key=lambda m: (
                        abs(m.duration - interval) * 7
                        + 0.12 * abs(m.step - delta)
                        + 0.08 * abs(self.incoming[m.start].step - previous)
                        + 0.11 * abs(m.accent - (velocity - 82) * 0.08)
                    ),
                )
        # Local timing and direction have priority over walking the donor.
        if (
            successor is not None
            and np.sign(successor.step) == np.sign(delta)
            and abs(successor.step - delta) <= 3.5
            and abs(successor.duration - interval) <= abs(base.duration - interval) + 0.042
            and abs(successor.accent - (velocity - 82) * 0.08)
            <= abs(base.accent - (velocity - 82) * 0.08) + 3.0
        ):
            self.continued = True
            return successor
        return base

    def develop(self, t, old, fps, body, change, link):
        self.last = link.get("fast_at")
        if self.last is not None and self.continued:
            link["continued"] = True
        if body is None:
            return
        # A population median can erase a real crescendo. Only increase the
        # correction when the matched note provides evidence in that direction.
        base = gaussian_filter1d(old + change, 0.04 * fps, mode="nearest")
        rel = base - np.mean(base[(t >= 0.14) & (t < 0.22)])
        target = np.interp(t, AGE[: len(body.curve)], body.curve)
        error = target - rel
        weight = 0.23 if link.get("body_paired") else 0.13
        if self.support is not None:
            centre, scatter = self.support
            grid = AGE[: len(centre)]
            ensemble = np.interp(t, grid, centre) - rel
            spread = np.interp(t, grid, scatter)
            agree = ramp((error * ensemble) / (1.0 + spread**2))
            weight += 0.4 * agree * ramp((grid[-1] - t) / 0.13)
        mask = ramp((t - 0.25) / 0.14) * ramp((body.duration - t) / 0.12)
        shift = mask * weight * 2.6 * np.tanh(error / 2.6)
        # Never lift the end of a released source or a deep valley.
        shift *= ramp((base + 33.0) / 12.0)
        change += shift
        link["body_refine_db"] = round(float(np.max(abs(shift))), 4)


def carry(g, trained):
    """Smooth T's existing partial correction over a connected transition.

    No pitch history from the donor, raw waveform, or previous decoder state
    is copied. Consume only the frame reached on the last MIDI note.
    """
    clock = getattr(g, "clock", None)
    if not isinstance(clock, SequenceClock):
        return
    last = clock.carry
    clock.carry = None
    phase = getattr(g, "phase_response", None)
    if phase is None or not getattr(g, "linked", None):
        return
    from desktop.acoustics import FPS

    if last is not None and g.previous >= 0 and last[0] is trained:
        age = g.now - last[1]
        k = round(age * FPS)
        prev = last[2]
        if 0.045 <= age <= 0.46 and k < len(prev) and prev.shape[1:] == phase.shape[1:]:
            n = min(round(0.13 * FPS), len(phase))
            x = np.arange(n) / FPS
            # No additional attack. Limit the change of every partial.
            blend = 0.55 * np.exp(-x / 0.038) * (1 - ramp((x - 0.08) / 0.05))
            amount = phase.new_tensor(blend[:, None])
            delta = amount * (prev[k] - phase[:n]).clamp(-1.6, 1.6)
            phase = phase.clone()
            phase[:n] = (phase[:n] + delta).clamp(-3.0, 3.0)
            g.phase_response = phase
            g.linked["carried_db"] = round(float(delta.abs().max()), 4)
    clock.carry = (trained, g.now, phase)
