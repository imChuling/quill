"""Continuous events in a captured reference, indexed independently of note cuts.

An observed connection can have a distinct time from either indexed note.
The index belongs to B. Receiver calibration and key state are read only
after selection. No original audio or next-key access during playback.
"""

from dataclasses import dataclass, replace
from copy import copy
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import find_peaks
from desktop.evidence import Connection, Evidence
from desktop.boundary import ramp
from desktop.transfer import Transfer
from neural.perform import FPS

MODE = "label_motion"


@dataclass(frozen=True)
class Event(Connection):
    time: float
    source: float
    target: float
    confidence: float
    width: float


def crossing(p, db, t, hop):
    """Separate step, voiced connection and supported distributed motion."""
    if len(t) < 20 or not np.all(np.isfinite(p) & np.isfinite(db)):
        return
    left = t < -0.074
    right = t > 0.074
    if min(sum(left), sum(right)) < 3:
        return
    if np.any(p[abs(t) < 0.102] < 0):
        return
    lo, hi = np.median(p[left]), np.median(p[right])
    delta = hi - lo
    if not 0.68 <= abs(delta) <= 6.45:
        return
    if max(np.median(abs(p[left] - lo)), np.median(abs(p[right] - hi))) > 0.23:
        return
    mid = abs(t) < 0.082
    k = int(np.argmin(np.where(mid, db, np.inf)))
    post = np.median(db[right])
    depth = max(0.0, 0.5 * (np.median(db[left]) + post) - db[k])
    if depth > 12 or abs(post - np.median(db[left])) > 14:
        return
    hit = np.flatnonzero((t >= t[k]) & (db >= post - 1.8))
    rise = float(np.clip(t[hit[0]] - t[k] if len(hit) else 0.06, 0.026, 0.105))
    # Centre the path by pitch, allowing the energy minimum to occur
    # earlier or later. Robustly estimate progress between two plateaus.
    z = (p - lo) / delta
    ix = np.flatnonzero((z[:-1] < 0.5) & (z[1:] >= 0.5))
    if not len(ix):
        return
    q = ix[np.argmin(abs(t[ix]))]
    centre = float(t[q] + hop * (0.5 - z[q]) / (z[q + 1] - z[q]))
    if abs(centre) > 0.065:
        return
    before = np.flatnonzero((t < centre) & (z < 0.10))
    after = np.flatnonzero((t > centre) & (z > 0.90))
    if not len(before) or not len(after):
        return
    i = max(0, before[-1] - 1)
    j = min(len(t), after[0] + 2)
    a = z[i:j]
    back = np.maximum(-np.diff(a), 0).sum()
    if back > 0.35 or np.max(abs(z[mid] - 0.5)) > 0.98:
        return
    width = (j - i - 1) * hop
    inner = np.count_nonzero((a > 0.18) & (a < 0.82)) * hop
    span = None
    # Relative motion matters for quiet semitone bends. For larger leaps
    # demand a longer passage through the centre. A single large jump
    # is insufficient even if the pitch estimator smears both endpoints.
    short = abs(delta) < 1.42
    need = 0.026 if short else 0.049
    # Ambiguous neighbouring pitch centres have little reliable interior.
    # Keep the softer connection but defer portamento to explicit labels.
    settled = max(abs(lo - round(lo)), abs(hi - round(hi))) <= 0.28
    anchored = abs(round(hi) - round(lo)) >= 1
    broad = inner >= 0.057 and np.max(np.diff(a)) < 0.18
    score = float(np.clip(inner / (need * 1.7), 0, 1) * (1 - min(0.8, back)))
    if (
        anchored
        and (settled or broad)
        and need <= inner
        and 0.042 <= width <= 0.223
        and back < 0.17
        and np.max(np.diff(a)) < (0.31 if short else 0.215)
        and depth <= 9.0
        and np.ptp(p[left]) < 0.62
        and np.ptp(p[right]) < 0.62
    ):
        # Fit only the monotone component. Smooth the ends and preserve
        # the relative speed profile instead of imposing a linear sweep.
        path = gaussian_filter1d(np.maximum.accumulate(a.clip(0, 1)), 0.67)
        path = (path - path[0]) / (path[-1] - path[0])
        span = 1 - np.interp(
            np.linspace(0, 1, round(width * FPS) + 1),
            np.linspace(0, 1, len(path)),
            path,
        )
    return float(lo), float(hi), centre, float(depth), rise, span, score, float(width)


def events(ref, c):
    """Scan overlapping plateaus, including shifts inside one merged label."""
    hop = ref.pitch_hop
    if not 0.001 <= hop <= 0.012 or len(ref.hz) < 0.30 / hop:
        return []
    pitch = 69 + 12 * np.log2(np.maximum(1.0, np.nan_to_num(ref.hz, nan=0.0)) / 440)
    pitch[pitch < 18] = -100
    side = round(0.066 / hop)
    clean = median_filter(pitch, 3)
    diff = abs(clean[2 * side :] - clean[: -2 * side])
    contrast = gaussian_filter1d(np.where(diff < 7, diff, 0), 0.019 / hop)
    candidates = (
        find_peaks(contrast, height=0.51, distance=round(0.126 / hop))[0] + side
    )
    # Add metadata seeds for slow transitions or fast runs, without
    # requiring either side to have a trustworthy note segmentation.
    seeds = list(candidates)
    for t in c.nav.time:
        x = round(t / hop)
        a = np.searchsorted(candidates, x - 0.052 / hop)
        if a == len(candidates) or candidates[a] > x + 0.052 / hop:
            seeds.append(x)
    out = []
    half = round(0.139 / hop)
    levels = np.arange(len(ref.levels))
    for x in sorted(seeds):
        if x < half or x + half >= len(pitch):
            continue
        t = np.arange(-half, half + 1) * hop
        db = np.interp(
            (x * hop + t - ref.level_start) / ref.level_hop, levels, ref.levels
        )
        result = crossing(pitch[x - half : x + half + 1], db, t, hop)
        if result is None:
            continue
        lo, hi, offset, depth, rise, span, conf, width = result
        at = x * hop + offset
        k = int(np.searchsorted(c.nav.time, at))
        choices = range(max(0, k - 2), min(k + 2, len(c.nav.time)))
        n = min(
            choices,
            key=lambda n: abs(c.nav.time[n] - at)
            + 0.048 * min(4, abs(c.nav.pitch[n] - hi)),
        )
        if abs(c.nav.time[n] - at) > 0.65:
            continue
        # row is a provenance pointer, not the event time.
        prev = np.searchsorted(c.nav.time, at - 0.105) - 1
        if prev < 0:
            continue
        elapsed = at - c.nav.time[prev]
        if out and at - out[-1].time < 0.115:
            continue
        if out:
            elapsed = min(elapsed, at - out[-1].time)
        if not 0.115 <= elapsed <= 3.5:
            continue
        out.append(
            Event(
                int(c.nav.rows[n]),
                hi - lo,
                float(elapsed),
                depth,
                rise,
                span,
                float(at),
                lo,
                hi,
                conf,
                width,
            )
        )
    return out


def recover(path, ref):
    """Restore only the missing peaks of coherent vibrato on a saved path."""
    n = len(path.cents)
    if n < 0.5 * FPS:
        return path
    t = np.arange(n) / FPS
    hz = np.interp((t + path.start) / ref.pitch_hop, np.arange(len(ref.hz)), ref.hz)
    if not np.all(np.isfinite(hz) & (hz > 45)):
        return path
    raw = 1200 * np.log2(hz / np.median(hz))
    x = gaussian_filter1d(raw, 0.009 * FPS)
    slow = gaussian_filter1d(x, 0.072 * FPS)
    wave = x - slow
    # Require recurrence locally. No generated oscillation, extrapolated
    # phase or uniform deepening of straight tones.
    body = wave[round(0.115 * FPS) :]
    if np.std(body) < 8 or np.max(abs(np.diff(body))) > 26:
        return path
    scores = []
    for lag in range(round(FPS / 8.8), min(round(FPS / 3.6), len(body) // 2)):
        a, b = body[:-lag], body[lag:]
        scores.append((a @ b) / max(1.0, np.linalg.norm(a) * np.linalg.norm(b)))
    if not scores or max(scores) < 0.64:
        return path
    saved = path.cents
    missing = x - np.median(x) - saved
    # Repair saturation at a cycle extremum, never substitute an attack,
    # long drift or transition as a new source of pitch movement.
    weight = (
        ramp((t - 0.09) / 0.086)
        * ramp((t[-1] - t) / 0.078)
        * ramp((abs(saved) - 25) / 12)
    )
    weight *= ramp((missing * np.sign(wave)) / 8) * ramp((abs(wave) - 14) / 21)
    change = weight * 9 * np.tanh(missing / 14)
    if np.max(abs(change)) < 0.4:
        return path
    return replace(path, cents=saved + gaussian_filter1d(change, 0.009 * FPS))


class Motion(Evidence):
    """Use continuous events for boundaries and the existing Arc for body selection."""

    def __init__(self, p):
        base = p.evidence
        c = self.router = copy(base.router)
        c.nav = type(c.nav)(c.meta, c.nav.rows.tolist())
        self.wide = base.wide
        self.edges = events(p.bank.reference, c)
        self.slides = [e for e in self.edges if e.span is not None]
        from desktop.fidelity import refine
        refine(self, p)
        from desktop.continuous_actions import compile_bank, evolving
        compile_bank(self, p.bank.reference)
        self.runs = {
            row: run for row, turn in self.turns.items()
            if (run := evolving(p.fine_pitch[row], turn)) is not None
        }
        c.contours = {
            i: recover(path, p.bank.reference) for i, path in c.contours.items()
        }
        self.restored = {
            i for i, v in c.contours.items() if v is not base.router.contours[i]
        }
        if self.restored:
            c.prepare_holds()
        self.model = Transfer.fit(c)
        # Precompute descriptors. Only a vector lookup remains at key-down.
        self.steps = np.array([e.step for e in self.edges])
        self.intervals = np.array([e.elapsed for e in self.edges])
        self.stamps = np.array([e.time for e in self.edges])
        self.quality = np.array(
            [e.confidence if e.span is not None else 0 for e in self.edges]
        )
        self.reset()

    def reset(self):
        super().reset()
        self.average = None
        self.previous_event = None
        self.credit = 0.36
        self.prior_goal = None

    def choose(self, p, mode, key, velocity, now):
        from desktop.arc import MODE as ARC

        fresh = (
            p.last_on is None
            or p.last_pitch is None
            or (p.last_off is not None and now - p.last_off >= 1.2)
        )
        if fresh:
            self.reset()
        from desktop.continuous_actions import MODE as CONTINUOUS
        from desktop.action_contours import MODE as ARTICULATION
        articulated = mode == ARTICULATION
        if articulated != getattr(self, "articulated", False):
            self.prior_goal = self.previous_event = None
        self.articulated = articulated
        extras = self.additional if articulated else getattr(self, "extra", ())
        continuous = articulated or mode == CONTINUOUS
        if (not continuous and mode != 'label_fidelity') or continuous != getattr(self, "continuous", False):
            self.prior_goal = None
        self.continuous = continuous
        self.fidelity = continuous or mode == "label_fidelity"
        self.selected = None
        self.now = now
        row = (
            self.model.choose(p, ARC, key, velocity, now)
            if self.model
            else self.router.choose(p, mode, key, velocity, now)
        )
        if fresh or not (self.edges or (continuous and extras)):
            return row
        dt = now - p.last_on
        step = key - p.last_pitch
        if (
            not step
            or not 0.126 <= dt <= 2.8
            or (p.last_off is not None and now - p.last_off > 0.025)
        ):
            self.previous_event = None
            return row
        # Learn how often this B actually slides under similar conditions.
        # A transition from the selected body, or its immediate predecessor,
        # deserves preference but cannot defeat the interval and timing gates.
        distance = np.abs(self.steps - step) / 1.12 + 0.80 * np.abs(
            np.log2(dt / self.intervals)
        )
        keep = (self.steps * step > 0) & (distance <= 1.47)
        if not keep.any():
            if continuous:
                from desktop.continuous_actions import fallback
                self.selected = fallback(self, step, dt, row)
            self.previous_event = self.selected.time if self.selected else None
            return row
        near = np.exp(-1.45 * distance**2) * keep
        coherent = np.exp(-np.abs(self.stamps - self.router.meta[row]["t_on"]) / 0.155)
        if self.previous_event is not None:
            coherent += np.exp(-np.abs(self.stamps - self.previous_event - dt) / 0.15)
        weights = near * (1 + 0.8 * coherent)
        eligible = (self.quality > 0) & keep & (np.abs(self.steps - step) <= 1.05)
        prob = float(weights @ eligible / (0.32 + weights.sum()))
        self.credit = min(1.22, self.credit + prob)
        slide = (
            eligible.any()
            and (self.last_slide is None or now - self.last_slide > 0.52)
            and (self.credit >= 0.81 or prob > 0.53)
        )
        score = distance - 0.29 * coherent
        if slide:
            score = np.where(eligible, score - 0.24 * self.quality, np.inf)
        else:
            score = np.where(keep, score, np.inf)
        event = self.edges[int(np.argmin(score))]
        if continuous and extras and not slide and (articulated or np.min(distance[keep]) > 0.58):
            from desktop.continuous_actions import fallback
            candidate = fallback(self, step, dt, row)
            if candidate is not None:
                error = abs(step-candidate.step) + 0.85 * abs(np.log2(dt/candidate.elapsed))
                # For a rapid figure, a closely timed reciprocal step can
                # beat a slower anchor with an exact semitone count.
                rapid = (articulated and dt <= .28 and candidate.confidence >= .60
                         and any(candidate.time == s.time for s in self.steps_only)
                         and abs(candidate.step-step) <= .45
                         and abs(np.log2(dt/candidate.elapsed)) < .38
                         and abs(np.log2(dt/event.elapsed)) > .24 + abs(np.log2(dt/candidate.elapsed)))
                if rapid or (np.min(distance[keep]) > .58 and error + .22 < np.min(distance[keep])):
                    event = candidate
        if self.fidelity and slide and event.time in self.shoulders:
            event = replace(event, span=self.shoulders[event.time])
        if continuous and slide and event.time in self.paths:
            event = replace(event, span=self.paths[event.time])
        self.selected = event if slide else replace(event, span=None)
        self.previous_event = event.time
        return row

    def apply(self, g, ctl, key, strength, row, decision, scale=None):
        out = super().apply(g, ctl, key, strength, row, decision)
        prior, self.prior_goal = self.prior_goal, None
        if not hasattr(g, "linked") or g.local_kind != "sustain" or strength <= 0:
            return out
        entry = g.linked
        if getattr(self, "fidelity", False) and not decision.manual:
            g.fidelity_join = hasattr(g, "tech_join")
            if g.fidelity_join and prior is not None:
                then, levels = prior
                elapsed = round((self.now - then) * FPS)
                if 0.12 * FPS < elapsed <= len(levels):
                    g.prior_db = float(np.median(levels[elapsed//4:3*elapsed//4]))
            self.prior_goal = self.now, g.boundary.goal
            if entry.get("voiced_slide") is not None:
                entry["shoulders"] = self.selected.time in self.shoulders
                if self.continuous:
                    entry["aligned"] = self.selected.time in self.paths
            if self.continuous:
                from desktop.continuous_actions import phrasing
                phrasing(self, g, strength)
                if self.articulated:
                    from desktop.action_contours import articulate
                    articulate(self, g, strength, prior)
        event = self.selected
        entry["restored"] = row in self.restored
        if entry["voiced_slide"] is not None:
            self.credit = max(0.0, self.credit - 1.0)
        if entry["voiced_slide"] is not None or entry["voiced_join"] is not None:
            entry["motion_at"] = event.time
            entry["motion_step"] = event.step
        if self.model is None or not hasattr(g, "flow_weight"):
            return out
        goal = g.boundary.goal
        n = min(len(g.flow_weight), len(goal), len(g.force_curve))
        t = np.arange(n) / FPS
        sample = goal[round(0.15 * FPS) : min(n, round(0.32 * FPS))]
        if len(sample) < 5:
            return out
        # Dampen outsize accent changes when the selected envelope disagrees
        # with the multi-note trend. Never condition on a future key release.
        level = float(np.median(sample))
        if self.average is None:
            self.average = level
        intent = self.model.arc.level if self.model.arc is not None else 0.0
        excess = level - self.average - intent
        adjust = -float(
            np.clip(0.45 * (excess - np.clip(excess, -3.0, 3.0)), -1.8, 1.8)
        )
        self.average += 0.32 * np.clip(level + adjust - self.average, -5.0, 5.0)
        weight = g.flow_weight[:n]
        curve = adjust * weight * ramp((t - 0.085) / 0.142)
        if entry["voiced_join"] is not None:
            # Adapt only after selection. The receiver's own captured dip
            # quantiles describe its attack range, never the source identity.
            correction = 0.0
            if scale is not None:
                correction = float(
                    np.clip(0.21 * (scale[1] - event.depth), -1.25, 1.25)
                )
            entry["receiver_db"] = correction
            width = event.rise
            release = ramp((t - 0.012) / 0.014) * (1 - ramp((t - 0.032) / width))
            curve -= correction * release
            g.join = float(np.clip(g.join - 0.0008 * correction, 0.014, 0.026))
            # Incoming effort follows the measured release. Spectral change
            # uses T's existing partial response map, not a copied donor EQ.
            recovery = np.exp(-(((t - 0.035 - width) / max(0.025, width)) ** 2))
            g.force_curve[:n] += (
                (0.075 * recovery - 0.09 * release)
                * min(1.0, event.depth / 7)
                * min(1.0, strength)
                * (1 - abs(g.force_curve[:n]))
            )
        entry["phrase_adjust"] = round(adjust, 4)
        goal[:n] = np.clip(goal[:n] + curve, -48.0, 9.0)
        return out
