"""Detect resolved pitch steps and model their connected dynamics on B load.

The stored note list and original modes are immutable inputs. A change here
does not trigger a MIDI note and does not infer physical playing gestures.
"""

import numpy as np
from scipy.ndimage import median_filter
from desktop.sequence_clock import SequenceClock

MODE = "label_chain"


def steps(hz, hop):
    """Pairs of abrupt transitions enclosing an observed pitch shelf.

    Fit overlapping windows on both sides, including non-tempered centres.
    Use local change concentration to reject glides and rounded extrema.
    Require a compatible next transition in the *recording*, not on MIDI.
    """
    if not 0.001 <= hop <= 0.012 or len(hz) < 20:
        return []
    raw = np.asarray(hz, float)
    p = 69 + 12 * np.log2(np.maximum(1.0, raw) / 440.0)
    valid = np.isfinite(p) & (p > 20) & (p < 112)
    y = median_filter(np.where(valid, p, -100.0), 3)
    n, gap = max(3, round(0.019 / hop)), max(1, round(0.011 / hop))
    w = n + gap
    if len(y) <= 2 * w:
        return []
    pairs = np.lib.stride_tricks.sliding_window_view(y, w * 2)
    left, right = pairs[:, :n], pairs[:, -n:]
    a, b = np.median(left, axis=1), np.median(right, axis=1)
    distance = abs(b - a)
    spread = np.maximum(np.ptp(left, axis=1), np.ptp(right, axis=1))
    middle = pairs[:, n - 1 : -n + 1]
    jump = abs(middle[:, -1] - middle[:, 0])
    central = abs(pairs[:, w + gap - 1] - pairs[:, w - gap])
    good = (
        (distance >= 0.78)
        & (distance <= 7.4)
        & (spread <= 0.425)
        & (jump > 0.62 * distance)
        & (central > 0.49 * distance)
        & (np.min(middle, axis=1) >= np.minimum(a, b) - 0.35)
        & (np.max(middle, axis=1) <= np.maximum(a, b) + 0.35)
        & (np.min(pairs, axis=1) > 20)
    )
    options = np.flatnonzero(good)
    quality = (central + jump) / np.maximum(distance, 0.5) - spread
    events = []
    for ids in np.split(options, np.flatnonzero(np.diff(options) * hop > 0.032) + 1):
        if len(ids):
            k = ids[np.argmax(quality[ids])]
            events.append((k + w, float(a[k]), float(b[k])))
    output = []
    for (i, x, u), (j, v, z) in zip(events, events[1:]):
        if not (0.043 <= (j - i) * hop <= 0.248 and abs(u - v) <= 0.39):
            continue
        core = y[i + gap : j - gap]
        pitch = float(np.median(core))
        if (
            np.ptp(core) > 0.66
            or not np.all(valid[i:j])
            or np.mean(abs(core - pitch) < 0.22) < 0.80
        ):
            continue
        # A single narrow reversal is ambiguous with a broad vibrato.
        if abs(x - z) < 0.65 and min(abs(x - pitch), abs(z - pitch)) < 1.48:
            continue
        output.append((float(i * hop), float(j * hop), pitch, pitch - x))
    # Two or more consecutive steps must share the same centres at the seam.
    # Keep regular two-centre ornaments in the specialised turn detector.
    chains = []
    for event in output:
        i, j, u, step = event
        if not chains or i != chains[-1][-1][1]:
            chains.append([])
        chains[-1].append(event)
    clean = []
    for group in chains:
        if len(group) < 2:
            i, j, pitch, step = group[0]
            a, b = round(i / hop), round(j / hop)
            left = y[max(0, a - w - gap) : a - gap]
            right = y[b + gap : b + w + gap]
            if min(len(left), len(right)) < w or max(np.ptp(left), np.ptp(right)) > 0.37:
                continue
            x, z = float(np.median(left)), float(np.median(right))
            if (
                max(
                    abs(abs(x - pitch) - round(abs(x - pitch))),
                    abs(abs(z - pitch) - round(abs(z - pitch))),
                )
                <= 0.24
                and min(abs(x - pitch), abs(z - pitch)) >= 0.78
                and max(x, z, pitch) - min(x, z, pitch) > 2.30
                and abs(z - x) > 0.78
            ):
                clean.extend(group)
            continue
        notes = [group[0][2] - group[0][3]] + [q[2] for q in group]
        if np.ptp(notes) < 2.8 or not any(
            min(x - min(notes), max(notes) - x) > 0.68 for x in notes
        ):
            continue
        clean.extend(group)
    return [
        q
        for k, q in enumerate(clean)
        if (k and q[0] - clean[k - 1][0] <= 1.45)
        or (k + 1 < len(clean) and clean[k + 1][0] - q[0] <= 1.45)
    ]


def returns(hz, hop):
    """Brief return to the same pitch after a resolved excursion.

    For an asymmetric ornament the two sides stay near the same centre
    longer than the excursion. Reject rounded, isolated or missing peaks.
    """
    if len(hz) < 24 or not 0.001 <= hop <= 0.012:
        return []
    from scipy.signal import find_peaks

    p = 69 + 12 * np.log2(np.maximum(np.asarray(hz, float), 1.0) / 440)
    p = median_filter(np.where(np.isfinite(p), p, -100.0), 3)
    result = []
    for sign in [-1, 1]:
        y = sign * p
        for idx in find_peaks(y, prominence=1.08, distance=max(1, int(0.10 / hop)))[0]:
            if not 22 < p[idx] < 110:
                continue
            # Measure residence on both sides of the excursion.
            start = max(0, idx - round(0.122 / hop))
            end = min(len(y), idx + round(0.122 / hop) + 1)
            a = np.flatnonzero(y[start:idx] <= y[idx] - 0.83)
            b = np.flatnonzero(y[idx:end] <= y[idx] - 0.83)
            if not a.size or not b.size:
                continue
            i, j = start + a[-1], idx + b[0]
            if not 0.026 <= (j - i) * hop <= 0.13 or np.min(p[i : j + 1]) < 22:
                continue
            n = max(3, round(0.049 / hop))
            left = y[max(0, i - n) : i]
            right = y[j + 1 : j + 1 + n]
            if min(len(left), len(right)) < n or max(np.ptp(left), np.ptp(right)) > 0.46:
                continue
            u, v = np.median(left), np.median(right)
            if abs(u - v) > 0.35:
                continue
            base = (u + v) / 2
            amp = y[idx] - base
            if not 1.13 <= amp <= 5.2:
                continue
            high = np.flatnonzero(y[i : j + 1] > base + amp * 0.5)
            if not high.size:
                continue
            x, z = i + high[0], i + high[-1] + 1
            if not 0.034 <= (z - x) * hop <= 0.135:
                continue
            if np.count_nonzero(y[x:z] > y[idx] - 0.24) * hop < 0.016:
                continue
            w = max(1, round(0.010 / hop))
            if x - w < 0 or z + w > len(y):
                continue
            if min(y[x + w - 1] - y[x - w], y[z - w] - y[z + w - 1]) < amp * 0.52:
                continue
            if min(abs(y[x - 1] - y[x]), abs(y[z - 1] - y[z])) / hop < 27:
                continue
            result.append(
                (float((x - 0.5) * hop), float((z - 0.5) * hop), float(p[idx]), float(sign * amp))
            )
    result.sort()
    times = np.array([q[0] for q in result])
    matches = []
    for q in result:
        i, j = np.searchsorted(times, [q[0] - 1.3, q[0] + 1.3])
        support = sum(abs(v[2] - q[2]) < 0.38 and abs(v[3] - q[3]) < 0.43 for v in result[i:j])
        if support >= 3:
            matches.append(q)
    return matches


class ActionChain(SequenceClock):
    """A read-only source index and one player's causal contour state."""

    detached_energy = True

    @classmethod
    def fit(cls, ref, level, centre, prior, bodies):
        from desktop.gesture_clock import fast_moves

        h = ref.pitch_hop
        edges = steps(ref.hz, h) + returns(ref.hz, h)
        additions = fast_moves(ref.hz, h, level, centre, edges=edges)
        # An existing event owns its neighbourhood, including both edges
        # of short turns. Do not give duplicates extra weight.
        ordered = sorted(prior, key=lambda m: m.start)
        starts = np.asarray([m.start for m in ordered])
        fresh = []
        for m in sorted(additions, key=lambda m: m.start):
            k = np.searchsorted(starts, m.start)
            if any(abs(m.start - u.start) <= 0.032 for u in ordered[max(0, k - 1) : k + 1]):
                continue
            if fresh and m.start - fresh[-1].start < 0.035:
                continue
            fresh.append(m)
        moves = ordered + fresh
        if not moves and not bodies:
            return None
        return cls(moves, bodies, level, tuple(fresh))

    def __init__(self, moves, bodies, level, added=()):
        super().__init__(moves, bodies)
        self.added = added
        self.by_start = {m.start: m for m in self.moves}
        self.evidence = {}
        # Keep relative prominence, never the gain of the recording. A
        # local reference compensates for slow level changes in a phrase.
        if len(self.moves) < 3:
            return
        at = np.array([m.start for m in self.moves])
        dur = np.array([m.duration for m in self.moves])
        core = np.median(level(at[:, None] + dur[:, None] * np.linspace(0.36, 0.68, 7)), axis=1)
        for i, m in enumerate(self.moves):
            lo, hi = np.searchsorted(at, [m.start - 1.15, m.start + 1.15])
            near = core[lo:hi]
            if len(near) < 3 or not np.all(np.isfinite(near)):
                continue
            rel = float(core[i] - np.median(near))
            before = self.incoming.get(m.start)
            # Contrast is reliable only for neighbouring observations. The
            # previous duration of an isolated fast move may be unknown.
            diff = float(core[i] - core[i - 1]) if before is not None else None
            self.evidence[m.start] = (rel, diff)

    def reset(self):
        super().reset()
        self.previous_level = None

    def begin(self, g):
        super().begin(g)
        if self.pending is None or g.previous < 0:
            self.previous_level = None

    def choose(self, delta, interval, velocity):
        base = super().choose(delta, interval, velocity)
        if base is None or self.continued or not delta:
            return base
        # Prefer the start of a supported contour over an isolated
        # observation when more than one action fits. No future MIDI.
        if self.pending is not None or base.start in self.follow:
            return base

        def cost(m):
            return (
                10 * abs(m.duration - interval)
                + 0.10 * abs(m.step - delta)
                + 0.14 * abs(m.accent - (velocity - 82) * 0.08)
            )

        group = self.fast[int(np.sign(delta))]
        best = min(
            (m for m in group if m.start in self.follow and m.start in self.evidence),
            key=cost,
            default=None,
        )
        if best is not None and cost(best) <= cost(base) + 0.32:
            return best
        return base

    def develop(self, t, old, fps, body, change, link):
        super().develop(t, old, fps, body, change, link)
        previous, self.previous_level = self.previous_level, None
        if self.last not in self.evidence or link.get("fast_kind") != "turn":
            return
        from desktop.boundary import ramp
        from desktop.gesture_clock import PHASE

        m = self.by_start[self.last]
        rel, diff = self.evidence[self.last]
        # Place the next accent relative to the level actually commanded
        # on the last key. Stop carrying as soon as the source path breaks.
        desired = rel
        if previous is not None and self.continued and diff is not None:
            desired = 0.38 * rel + 0.62 * (previous + diff)
        desired = float(np.clip(desired, -6.0, 5.0))
        span = float(np.clip(link["fast_span"], 0.085, 0.235))
        n = min(len(t), int(1.65 * span * fps) + 1)
        phase = t[:n] / span
        target = desired + np.interp(phase, PHASE, m.curve)
        existing = change[:n]
        # Do not flatten an articulated silence, manufacture a second
        # transient, or sustain the last sample of a rapid move.
        wet = (
            ramp((t[:n] - 0.014) / 0.023)
            * ramp((1.6 - phase) / 0.67)
            * ramp((old[:n] + 29.0) / 13.0)
        )
        if link.get("detached_energy"):
            wet *= 0.65 * ramp((t[:n] - 0.035) / 0.023)
        correction = 3.5 * np.tanh((target - old[:n]) / 3.5)
        existing += 0.84 * wet * (correction - existing)
        mid = (phase >= 0.38) & (phase <= 0.68)
        if mid.any():
            self.previous_level = float(np.median((old[:n] + np.clip(existing, -3.5, 3.5))[mid]))
        link.update(
            chain_level_db=round(desired, 4),
            chain_rel_db=round(rel, 4),
            chain_span=span,
            chain_delta_db=None if diff is None else round(diff, 4),
        )
