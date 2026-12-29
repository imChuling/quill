"""Source-local fast moves and slow effort, indexed on B load.

A change of fingering is not evidence of a new attack. A MIDI key stays
the only trigger. Both the pitch centre and its absolute spectrum stay out
of the controls given to the receiving instrument.
"""

from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import find_peaks

from desktop.boundary import ramp

MODE = "label_gesture"
PHASE = np.linspace(0.0, 1.0, 21)
AGE = np.arange(0.0, 1.801, 0.01)


@dataclass(frozen=True)
class Move:
    start: float
    duration: float
    midi: float
    step: float
    dip: float
    accent: float
    curve: np.ndarray
    kind: str
    approach: np.ndarray


def turns(hz, hop):
    """Short alternating plateaus. Require multiple reversals with two centres."""
    if len(hz) < 25 or not 0.001 <= hop <= 0.012:
        return []
    pitch = 69 + 12 * np.log2(np.maximum(1.0, np.asarray(hz)) / 440)
    voiced = np.isfinite(pitch) & (pitch > 20.0) & (pitch < 110.0)
    p = median_filter(np.where(voiced, pitch, -100.0), size=3)
    gap = max(2, round(0.09 / hop))
    hi = find_peaks(p, distance=gap, prominence=1.23)[0]
    lo = find_peaks(-p, distance=gap, prominence=1.23)[0]
    peaks = np.sort(np.r_[hi, lo])
    if len(peaks) < 5:
        return []
    # At least two full alternations, not a single scoop, portamento
    # or expressive overshoot. Check pitch residence at both extremes.
    a = np.lib.stride_tricks.sliding_window_view(peaks, 5)
    centres = p[a]
    spans = np.diff(a) * hop
    step = np.diff(centres)
    missing = np.r_[0, np.cumsum(~voiced)]
    mask = (
        (spans.min(1) >= 0.043)
        & (spans.max(1) <= 0.153)
        & (np.ptp(centres[:, ::2], axis=1) < 0.47)
        & (np.ptp(centres[:, 1::2], axis=1) < 0.47)
        & (np.min(abs(step), axis=1) > 1.42)
        & (np.max(abs(step), axis=1) < 7.4)
        & (missing[a[:, -1] + 1] == missing[a[:, 0]])
    )
    interior = np.unique(a[mask, 1:-1])
    if not len(interior):
        return []
    result = []
    for k in np.searchsorted(peaks, interior):
        left, i, right = peaks[k - 1 : k + 2]
        if (p[left] - p[i]) * (p[right] - p[i]) <= 0:
            continue

        # The centres are observed, not rounded score pitches.
        def crossing(x, y):
            progress = (p[x : y + 1] - p[x]) / (p[y] - p[x])
            j = np.argmax(progress >= 0.5)
            return (
                x
                + j
                - 1
                + (0.5 - progress[j - 1]) / max(1.0e-6, progress[j] - progress[j - 1])
            ) * hop

        start, stop = crossing(left, i), crossing(i, right)
        if not 0.045 <= stop - start <= 0.16:
            continue
        plateau = p[int(np.ceil(start / hop)) : int(np.ceil(stop / hop))]
        if np.count_nonzero(abs(plateau - p[i]) < 0.26) * hop < 0.016:
            continue
        result.append((float(start), float(stop), float(p[i]), float(p[i] - p[left])))
    if not result:
        return []
    # A sine-like wide vibrato also has recurring extrema. Assess the full
    # sequence: same separation, stable pitch shelves, contiguous moving keys.
    x = np.asarray(result)
    split = (x[1:, 0] - x[:-1, 1] > 0.019) | (x[1:, 3] * x[:-1, 3] >= 0)
    clean = []
    for ids in np.split(np.arange(len(x)), np.nonzero(split)[0] + 1):
        if len(ids) < 8 or np.std(abs(x[ids, 3])) > 0.14:
            continue
        u = x[ids]
        t = u[:, 0, None] + PHASE[1:-1] * (u[:, 1] - u[:, 0])[:, None]
        pos = t / hop
        j = pos.astype(int)
        y = p[j] + (pos - j) * (p[j + 1] - p[j])
        shelf = 1.0 + 2.0 * (y - u[:, 2, None]) / u[:, 3, None]
        if np.mean(shelf) >= 0.735:
            clean.extend(result[k] for k in ids)
    return clean


def fast_moves(pitch, hop, level, centre, pulses=(), *, edges=None):
    """Compute short relative energy templates without changing the stored notes."""
    events = []
    if edges is None:
        edges = turns(pitch, hop) + list(pulses)
    for a, b, key, step in edges:
        z = level(a + (b - a) * PHASE)
        if not np.isfinite(z).all() or np.median(z) < centre - 22.0:
            continue
        core = float(np.median(z[7:15]))
        prev = level(a - (b - a) * PHASE[6:14])
        if not np.isfinite(prev).all():
            continue
        dip = max(0.0, min(np.median(prev), core) - z[:6].min())
        position = (a + (b - a) * PHASE) / hop
        hz = np.asarray(pitch)
        j = position.astype(int).clip(0, len(hz)-2)
        f = hz[j] + (position-j).clip(0.,1.)*(hz[j+1]-hz[j])
        residual = np.zeros_like(PHASE)
        if step and np.all(np.isfinite(f) & (f > 20)):
            midi = 69 + 12 * np.log2(f / 440.0)
            residual = np.minimum.accumulate(np.clip((key - midi) / step, 0.0, 0.5))
        events.append(
            Move(
                a,
                b - a,
                key,
                step,
                float(dip),
                float(core - np.median(prev)),
                np.clip(z - core, -12.0, 6.0),
                "turn" if step else "pulse",
                residual,
            )
        )
    return events


def renewals(hz, hop, db, start, dt):
    """Only same-pitch pulse trains with well-separated double-sided valleys."""
    if not 0.001 <= dt <= 0.012 or len(db) < 15:
        return []
    i = find_peaks(-db, distance=max(1, round(0.06 / dt)), prominence=6.0)[0]
    size = max(2, round(0.078 / dt))
    i = [
        k
        for k in i
        if min(db[max(0, k - size) : k + 1].max(), db[k : k + size + 1].max())
        >= db[k] + 6.0
    ]
    if len(i) < 3:
        return []
    pitch = 69 + 12 * np.log2(np.maximum(hz, 1.0) / 440.0)
    items = []
    for j in i:
        a = start + j * dt
        idx = np.rint(
            (a + np.r_[-0.055, -0.042, -0.029, 0.030, 0.042, 0.055]) / hop
        ).astype(int)
        if idx.min() < 0 or idx.max() >= len(pitch):
            continue
        v = pitch[idx]
        if not np.isfinite(v).all() or v.min() < 22 or np.ptp(v) > 0.52:
            continue
        items.append((a, float(np.median(v))))
    out = []
    for left, middle, right in zip(items, items[1:], items[2:]):
        a, k = middle
        d = right[0] - a
        if (
            0.06 <= d <= 0.21
            and 0.06 <= a - left[0] <= 0.21
            and max(abs(k - left[1]), abs(k - right[1])) < 0.45
        ):
            out.append((a, a + d, k, 0.0))
    return out


@dataclass(frozen=True)
class Body:
    start: float
    duration: float
    curve: np.ndarray


class GestureClock:
    """A B-only bank. All segmentation and smoothing finish before MIDI."""

    def __init__(self, moves, bodies):
        self.moves = tuple(moves)
        self.bodies = bodies
        # Bound retrieval time independently of the length of a take.
        self.fast = {}
        for direction in (-1, 0, 1):
            group = [m for m in moves if np.sign(m.step) == direction]
            if not group:
                continue
            order = sorted(group, key=lambda m: m.accent)
            self.fast[direction] = tuple(
                order[i]
                for i in np.linspace(0, len(order) - 1, min(len(order), 32))
                .round()
                .astype(int)
            )
        self.slow = tuple(sorted(bodies.values(), key=lambda x: -x.duration)[:8])

    @classmethod
    def fit(cls, bank, local, *, include_sequence=False, include_chain=False):
        if local is None or not set(local.profiles).intersection(("pulsed", "sustain")):
            return
        # Level-only takes remain playable with the existing drive model.
        ref = getattr(bank, "reference", None)
        if any(
            getattr(ref, key, None) is None
            for key in ("hz", "pitch_hop", "levels", "level_hop", "level_start")
        ):
            return
        h, dt = ref.pitch_hop, ref.level_hop
        if not (
            0.001 <= h <= 0.012
            and 0.001 <= dt <= 0.025
            and len(ref.hz) > 12
            and len(ref.levels) > 12
        ):
            return
        z = np.asarray(ref.levels, float)
        if not np.isfinite(z).all():
            return
        db = 10 * np.log10(
            gaussian_filter1d(10 ** (z.clip(-95, 12) / 10), 0.006 / dt, mode="nearest")
        )

        def level(t):
            pos = (t - ref.level_start) / dt
            i = pos.astype(int).clip(0, len(db) - 2)
            return db[i] + (pos - i).clip(0, 1) * (db[i + 1] - db[i])

        centre = float(np.median(db))
        moves = fast_moves(
            ref.hz, h, level, centre, renewals(ref.hz, h, db, ref.level_start, dt)
        )
        bodies = {}
        impacts = {e.row for e in local.events if e.kind == "impact"}
        rows = sorted(enumerate(bank.meta), key=lambda pair: pair[1]["t_on"])
        for j, (row, m) in enumerate(rows):
            if row in impacts:
                continue
            a = m["t_on"]
            stop = rows[j + 1][1]["t_on"] if j + 1 < len(rows) else len(ref.hz) * h
            limit = min(
                stop - a - 0.05, m["dur"] - 0.05, len(ref.hz) * h - a - 0.01, AGE[-1]
            )
            if limit < 0.44:
                continue
            t = AGE[AGE <= limit]
            v = np.asarray(ref.hz)[
                np.rint((a + t) / h).astype(int).clip(0, len(ref.hz) - 1)
            ]
            pitch = 69 + 12 * np.log2(np.maximum(1.0, v) / 440)
            valid = (abs(pitch - m["midi"]) < 0.86) & np.isfinite(pitch)
            y = level(a + t)
            # Terminate on pitch departure, a deep separation or release.
            anchor = np.median(y[14:22])
            if not np.all(valid[14:22]) or anchor < -55:
                continue
            bad = (~valid | (y < anchor - 12.0)) & (t > 0.21)
            n = np.flatnonzero(bad[1:] & bad[:-1])
            if len(n):
                y = y[: n[0]]
            if len(y) < 44:
                continue
            smooth = gaussian_filter1d(y, 4.0, mode="nearest")
            curve = np.clip(smooth - np.mean(smooth[14:22]), -9.0, 6.0)
            bodies[row] = Body(float(a), float(AGE[len(y) - 1]), curve)
        clock = cls(moves, bodies) if moves or bodies else None
        if not include_sequence:
            return clock
        from desktop.sequence_clock import runs, SequenceClock

        extra = fast_moves(ref.hz, h, level, centre, edges=runs(ref.hz, h))
        extra = [m for m in extra if all(abs(m.start - old.start) > .032 for old in moves)]
        sequence = SequenceClock(moves + extra, bodies) if clock or extra else None
        if include_chain:
            from desktop.action_chain import ActionChain
            return clock, sequence, ActionChain.fit(ref, level, centre, moves + extra, bodies)
        return clock, sequence

    def choose(self, delta, interval, velocity):
        group = self.fast.get(int(np.sign(delta)), ())
        if not group or not 0.05 <= interval < 0.255 or abs(delta) > 7:
            return
        accent = (velocity - 82.0) * 0.08
        return min(
            group,
            key=lambda m: abs(m.duration - interval) * 10
            + 0.10 * abs(m.step - delta)
            + 0.14 * abs(m.accent - accent),
        )


def project(clock, g, pitch, velocity, fps, strength, decision):
    """Only observed past IOIs are available. Never schedule an extra note."""
    if (
        clock is None
        or strength <= 0
        or getattr(g, "fall_db_s", 0.0)
        or getattr(g, "local_kind", None) not in ("pulsed", "sustain")
        or not hasattr(g, "boundary")
        or not 100 <= fps <= 1000
    ):
        return False
    goal = g.boundary.goal
    if len(goal) < 0.35 * fps or not np.isfinite(goal).all():
        return False
    t = np.arange(min(len(goal), round(2.0 * fps))) / fps
    old = goal[: len(t)]
    link = dict(getattr(g, "linked", None) or {})
    change = np.zeros_like(t)
    interval = g.boundary.interval
    # Explicitly separate alternating keys from a repeated, released key.
    last = getattr(g, "prior_pitch", g.previous) if g.previous < 0 else g.previous
    step = pitch - last
    move = clock.choose(step, interval, velocity) if last >= 0 else None
    # A detached, automatically selected pulsed gesture can still carry
    # relative dynamics. Never join its oscillators or copy a bend.
    detached = (g.previous < 0 and g.local_kind == "pulsed"
                and move is not None and move.kind == "turn"
                and getattr(clock, "detached_energy", False))
    if (
        move is not None
        and (g.previous >= 0 or move.kind == "pulse" or detached)
        and decision.slide is None
        and decision.scoop is None
    ):
        span = np.clip(interval, move.duration * 0.84, move.duration * 1.8)
        phase = t / span
        keep = ramp((t - 0.010) / 0.020) * (1.0 - ramp((phase - 0.8) / 0.65))
        ref = np.median(old[(phase >= 0.35) & (phase <= 0.72)])
        if ref > -32 and np.isfinite(ref):
            target = np.interp(phase, PHASE, move.curve)
            residual = target - (old - ref)
            if detached:
                # The release/attack gap belongs to the key articulation.
                keep *= .62 * ramp((t - .035) / .023)
                link["detached_energy"] = True
            change += keep * (
                3.2 * np.tanh(residual / 3.2) + 1.9 * np.tanh(move.accent / 3.5)
            )
            if move.kind == "turn" and g.previous >= 0:
                g.fast_approach = move.approach
            link.update(
                fast_at=move.start,
                fast_kind=move.kind,
                fast_span=float(span),
                fast_step=move.step,
                fast_dip=move.dip,
                fast_duration=move.duration,
            )
    # A short source cannot tell us how a held MIDI key will develop.
    # Stop extending an intermittent fall beyond its measured support.
    body = clock.bodies.get(link.get("unified_row", link.get("row")))
    if body is None and clock.slow and g.local_kind == "sustain":
        # Match the early trajectory already selected on B. Do not use the
        # identity or spectral response of T to choose a continuing motion.
        query = np.interp(AGE[15:34], t, old)
        query -= np.mean(query[:7])
        body = min(
            clock.slow,
            key=lambda b: np.mean(abs(b.curve[15:34] - query))
            + 0.55 * (1.5 - min(1.5, b.duration)),
        )
    if body is not None:
        aligned = link.get("unified_at") == body.start
        wet = (0.78 if aligned else 0.33) * ramp(
            (t - (0.21 if aligned else 0.34)) / 0.17
        )
        wet *= 1.0 - ramp((t - body.duration + 0.09) / 0.27)
        rel = np.interp(t, AGE[: len(body.curve)], body.curve)
        base = gaussian_filter1d(old, 0.04 * fps, mode="nearest")
        offset = base - np.mean(base[(t >= 0.14) & (t < 0.22)])
        change += 4.0 * wet * np.tanh((rel - offset) / 4.0)
        link.update(body_at=body.start, body_until=body.duration, body_paired=aligned)
    elif g.local_kind == "pulsed" and link.get("renewal", 0.0) > 0.45:
        # Reduce over-damping on a held key; no attack, no artificial pulse.
        pre = np.mean(old[(t >= 0.065) & (t < 0.105)])
        smooth = gaussian_filter1d(old, 0.036 * fps, mode="nearest")
        tail = ramp((t - 0.139) / 0.146) * np.tanh(
            np.maximum(0.0, pre - smooth - 4.0) / 6.0
        )
        change += 2.8 * tail
        link["hold_relief"] = True
    if hasattr(clock, "develop"):
        clock.develop(t, old, fps, body, change, link)
    # Leave a smooth seam if the held-key engine extends this control.
    if len(goal) > len(t):
        change *= 1.0 - ramp((t - 1.7) / 0.28)
    change = np.minimum(change, 3.5 * ramp((old + 36.0) / 15.0))
    if "fast_at" not in link and not np.any(np.abs(change) > 1.0e-5):
        return False
    old[:] = np.clip(old + min(1.0, strength) * change.clip(-3.5, 3.5), -48.0, 9.0)
    if not getattr(g, "linked", None):
        # This match only describes energy. It must not become a pitch
        # lookup, even when it appears inside a connected phrase.
        link["level_only"] = True
    g.linked = link
    link["clock_db"] = round(float(min(1.,strength)*min(3.5,np.max(abs(change)))), 4)
    return True


def receiver(g, trained, fps):
    """On short T takes lacking the 180 ms model, borrow only the local
    within-register level and onset slopes. Never extrapolate a late slope."""
    acoustic = getattr(trained, "acoustic", None)
    if (
        acoustic is None
        or getattr(trained, "continuous", None) is None
        or getattr(trained, "phase_slopes", None) is not None
        or not hasattr(g, "identity_drive")
        or not getattr(g, "linked", None)
    ):
        return
    import torch
    from desktop.acoustics import FPS, PARTS

    beta = acoustic.beta
    if tuple(beta.shape) != (3, PARTS):
        return
    n = len(g.force_curve)
    t = np.arange(max(2, round(n * FPS / fps))) / FPS
    # The decoder will apply its register/partial support mask too.
    effort = np.interp(t, np.arange(n) / fps, g.force_curve)
    drive = torch.tensor(effort[:, None], dtype=beta.dtype)
    hit = np.exp(-t / 0.065) * (0.32 if g.previous >= 0 else 0.65)
    transient = torch.tensor(hit[:, None], dtype=beta.dtype)
    effect = 0.42 * drive * beta[0] + transient * beta[1]
    g.phase_response = 1.4 * torch.tanh(effect / 1.4)
    g.linked["short_response"] = True


def approach(g, ctl, key, strength):
    """Transfer only the settling fraction. Preserve slides and played pitch."""
    nominal = 440.0 * 2 ** ((key - 69.0) / 12)
    x = np.asarray(ctl[0])
    n = min(len(x), round(0.065 * ctl[2]))
    if n < 4 or not np.all(np.isfinite(x[:n]) & (x[:n] > 0)):
        return ctl
    before = 1200 * np.log2(x[:n] / nominal)
    if np.max(abs(before)) > 36:
        return ctl
    time = np.arange(n) / ctl[2]
    ratio = np.interp(time / g.linked["fast_span"], PHASE, g.fast_approach)
    target = np.clip(-100 * (key - g.previous) * ratio, -35.0, 35.0)
    w = (1 - ramp((time - 0.021) / 0.038)) * 0.74 * min(1.0, strength)
    change = w * (target - before)
    if not np.any(abs(change) > 0.01):
        return ctl
    hz = x.copy()
    hz[:n] = nominal * np.exp2((before + change) / 1200)
    g.linked["settling_cents"] = float(np.max(abs(change)))
    return (hz, *ctl[1:])
