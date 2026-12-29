"""Causal indexing and synchronized gesture transfer for recorded Solo banks.

A row is an observation, not an inferred physical action or MIDI duration.
Keep the time axes of the captured pitch drift and level fluctuations together.
"""

from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from desktop.boundary import ramp
from neural.perform import FPS

from desktop.transfer import MODES as TRANSFER_MODES

MODES = TRANSFER_MODES + ("label_factor61", "label_intent60", "label_grace60", "label_shape59", "label_course", "label_residual", "label_residual_context", "label_stable", "label_contour56", "label_evolution", "label_context", "label_chain", "label_sequence", "label_gesture", "label_unified", "label_articulation", "label_continuous", "label_fidelity", "label_response", "label_identity", "label_motion", "label_evidence", "label_link", "label_track", "label_order", "label_lift", "label_contour")


class Navigator:
    """Online matching over intervals, prior onset spacing and relative touch.

    Keep hypotheses at all possible positions rather than committing each
    subsequent attack to the nearest neighbour of a single previous choice.
    """

    def __init__(self, rows, indices):
        self.rows = np.array(indices, dtype=int)
        self.pitch = np.array([rows[i]["midi"] for i in indices])
        self.time = np.array([rows[i]["t_on"] for i in indices])
        level = np.array([rows[i]["level_db"] for i in indices])
        self.level = (level - np.median(level)).clip(-10, 10)
        # Recent source offsets, ready before any key is played.
        j = np.arange(len(indices))[:, None] - np.arange(1, 9)
        self.span = np.where(j >= 0, self.time[:, None] - self.time[j.clip(min=0)], np.inf)
        self.leap = self.pitch[:, None] - self.pitch[j.clip(min=0)]
        self.reset()

    def recall(self, step, elapsed):
        # Re-anchor the recent phrase at every candidate. Additional or
        # missing detections do not shift all older offsets by one row.
        self.history = [(step, elapsed)] + [(a + step, b + elapsed) for a, b in self.history[:4]]
        support = np.zeros(len(self.rows))
        for i, (leap, span) in enumerate(self.history):
            dist = ((self.leap - leap) / 0.78) ** 2 + (
                (self.span - span) / (0.048 + 0.18 * span)
            ) ** 2
            support += np.exp(-0.5 * dist.min(axis=1)) / (1 + 0.2 * i)
        return support

    def reset(self):
        self.history = []
        self.cost = None
        self.pos = -1

    def advance(self, mode, step, elapsed, velocity, first=None):
        if elapsed is None:
            self.reset()
        if mode == "label_order":
            self.pos = (self.pos + 1) % len(self.rows)
            return int(self.rows[self.pos])
        touch = np.minimum(abs(self.level - (velocity - 80) / 7) / 7, 1.5)
        if self.cost is None:
            self.cost = 0.32 * touch
            self.pos = int(np.argmin(self.cost))
            if first is not None and np.any(self.rows == first):
                self.pos = int(np.flatnonzero(self.rows == first)[0])
        else:
            # Insertion, ordinary progression, or missed/spurious boundaries.
            cost = self.cost + 2.45
            for jump, penalty in ((1, 0.0), (2, 1.10), (3, 1.72)):
                if jump >= len(self.rows):
                    break
                size = self.pitch[jump:] - self.pitch[:-jump]
                time = self.time[jump:] - self.time[:-jump]
                interval = np.minimum(abs(step - size) / 1.4, 2.1)
                rhythm = np.minimum(abs(np.log2(np.maximum(time, 0.04) / max(elapsed, 0.04))), 1.7)
                local = interval + 0.82 * rhythm + 0.20 * touch[jump:]
                if mode in ("nearest", "sticky"):
                    cost[jump:] = local
                    break
                cost[jump:] = np.minimum(cost[jump:], 0.84 * self.cost[:-jump] + local + penalty)
            if mode in ("nearest", "sticky") and len(cost) > 1:
                cost[0] = np.inf
            cost = np.minimum(cost, 3.1 + 0.45 * touch)
            cost -= cost.min()
            # Soft continuity only. Strong matching elsewhere can still win.
            preference = np.zeros_like(cost)
            preference[self.pos] = 0.85
            preference[(self.pos + 1) % len(cost)] = -0.36
            if mode == "nearest":
                preference[:] = 0.0
            if mode == "label_track":
                preference -= 1.65 * self.recall(step, elapsed)
            self.pos = int(np.argmin(cost + preference))
            self.cost = cost
        return int(self.rows[self.pos])


@dataclass(frozen=True)
class Contour:
    row: int
    start: float
    cents: np.ndarray
    level: np.ndarray
    effort: np.ndarray
    fine_end: float


def extract(ref, row, m, duration, fine=None, *, verify=None):
    """Fine autocorrelation when reliable, with the longer reference as guard."""
    end = min(2.65, duration - min(0.12, max(0.038, duration * 0.096)))
    if end < 0.155:
        return
    t = np.arange(round(end * FPS)) / FPS
    start = float(m["t_on"])
    x = t + start
    hz = np.interp(x / ref.pitch_hop, np.arange(len(ref.hz)), ref.hz, left=np.nan, right=np.nan)
    db = np.interp((x - ref.level_start) / ref.level_hop, np.arange(len(ref.levels)), ref.levels)
    nominal = 440 * 2 ** ((m["midi"] - 69) / 12)
    confidence = verify(hz, nominal, db, fine) if verify else None
    if verify is not None and confidence is None:
        return
    if confidence is not None:
        good = np.isfinite(hz) & (hz > nominal * 0.91) & (hz < nominal * 1.10)
    else:
        good = np.isfinite(hz) & (hz > nominal * 0.962) & (hz < nominal * 1.04)
    if not np.isfinite(db).all() or np.mean(good[t > 0.048]) < 0.74:
        return
    # Ignore a new attack or a sustained pitch step inside a merged label.
    supported = gaussian_filter1d(good.astype(float), 0.018 * FPS)
    smooth = gaussian_filter1d(db, 0.012 * FPS)
    lag = round(0.048 * FPS)
    restart = np.r_[np.zeros(lag), smooth[lag:] - smooth[:-lag]]
    cut = np.flatnonzero((t > 0.13) & ((supported < 0.22) | (restart > 11.5)))
    if len(cut):
        n = max(0, cut[0] - lag)
        if n < 0.155 * FPS:
            return
        t, hz, good, smooth = [v[:n] for v in (t, hz, good, smooth)]
    if good.sum() < 0.55 * len(t):
        return
    # Strong regular amplitude cycling can be a beating resonator. Preserve
    # its existing rendering rather than attributing it to repeated effort.
    peaks, _ = find_peaks(smooth[t > 0.1], prominence=3.5, distance=0.10 * FPS)
    if confidence is None and len(peaks) >= 4 and np.std(np.diff(peaks)) < 0.24 * np.mean(np.diff(peaks)):
        return
    coarse = 1200 * np.log2(np.interp(t, t[good], hz[good]) / nominal)
    coarse = gaussian_filter1d(coarse, 0.008 * FPS)
    cents = coarse.copy()
    stop = 0.0
    if fine is not None:
        n = min(len(fine), len(t))
        if n >= 24 and np.isfinite(fine[:n]).all():
            detail = np.asarray(fine[:n], dtype=float)
            delta = coarse[:n] - detail
            offset = np.median(delta)
            # A questionable sub-period, octave jump or interpolated gap
            # is not evidence for a new vibrato turn.
            quality = 1 - ramp((abs(delta - offset) - 7) / 16)
            quality = gaussian_filter1d(quality * good[:n], 0.009 * FPS)
            stop = float(t[n - 1])
            if n < len(t):
                quality *= ramp((stop - t[:n]) / 0.060)
            cents[:n] += quality * (offset - delta)
    center = np.median(cents[int(len(t) * 0.2) : int(len(t) * 0.85)])
    if confidence is None:
        cents = np.clip(cents - center, -35, 35)
    else:
        slow = gaussian_filter1d(cents - center, 0.080 * FPS)
        motion = cents - center - slow
        cents = np.clip(slow, -24, 24) + (0.60 + 0.23 * confidence) * 85 * np.tanh(motion / 85)
    # Work in dB on the same clock as pitch. Preserve small waves without
    # transferring floor dips or key-off. Do not transplant the source EQ.
    macro = gaussian_filter1d(smooth, 0.033 * FPS)
    small = np.clip(smooth - macro, -2.2, 2.2)
    base = np.median(macro[(t >= 0.085) & (t <= 0.18)])
    macro -= base
    macro *= min(1, 7 / max(1, macro.max()), 14 / max(1, -macro.min()))
    db = macro + 0.78 * small
    effort = 0.19 * np.tanh(np.gradient(macro) * FPS / 16) + 0.11 * np.tanh(
        (macro - np.mean(macro)) / 4
    )
    return Contour(row, start, cents, db, effort, stop)


def sustained_support(paths):
    # A global decay fit can bridge several distinct notes. Require repeated
    # counterevidence within single voiced notes before vetoing that fit.
    bodies = [p.level for p in paths if len(p.level) >= 0.55 * FPS]
    if len(bodies) < 4:
        return False
    held = 0
    for x in bodies:
        a = int(0.10 * FPS)
        b = int(0.23 * FPS)
        loss = np.median(x[a:b]) - np.median(x[-b:-a])
        held += int(loss < 2.5 and np.ptp(x[a:-a]) < 12)
    return held >= 0.70 * len(bodies)


class Linked:
    @classmethod
    def fit(cls, player):
        r = player.bank.reference
        if (
            player.local_drive is None
            or not getattr(r, "pitch_hop", 0)
            or not len(getattr(r, "hz", ()))
            or not len(getattr(r, "levels", ()))
        ):
            return
        order = player.phrase.order
        meta = player.bank.meta
        valid = [
            i
            for i in order
            if i not in player.phrase.quiet
            and i not in player.phrase.lead_in
            and "midi" in meta[i]
            and meta[i]["dur"] >= 0.075
        ]
        if not valid:
            return
        contours = {}
        for j, i in enumerate(valid):
            m = meta[i]
            end = m["dur"]
            if j + 1 < len(valid):
                end = min(end, meta[valid[j + 1]]["t_on"] - m["t_on"])
            path = extract(r, i, m, end, player.fine_pitch.get(i))
            if path is not None:
                contours[i] = path
        if not contours:
            return
        obj = cls()
        obj.recovery = None
        if "sustain" not in player.local_drive.profiles:
            from dataclasses import replace

            # Preserve true free decays, including fallback plucked sources.
            energy = getattr(player, "energy", None)
            if (
                player.local_drive.summary() != {"impact": 0}
                or energy is None
                or energy.fall
                or not sustained_support(contours.values())
            ):
                return
            old = player.local_drive.profiles["impact"]
            obj.recovery = replace(old, energy=energy, kind="sustain")
        obj.contours = contours
        obj.outgoing = {i: player.phrase.edges.get(j, (10.0,))[0] for i, j in zip(order, order[1:])}
        obj.nav = Navigator(meta, valid)
        return obj

    def anchor(self, p, velocity, row=-1):
        if p.flow:
            pick = p.flow.select(row, velocity).row
            if pick in self.contours:
                return pick
        target = np.clip((velocity - 80) / 7, -8, 8)
        candidates = [j for j in self.nav.rows if j in self.contours]
        center = np.median([p.bank.meta[j]["level_db"] for j in candidates])

        def cost(j):
            c = self.contours[j]
            return abs(p.bank.meta[j]["level_db"] - center - target) / 8 + max(
                0, 1.1 - len(c.level) / FPS
            )

        return int(min(candidates, key=cost))

    def choose(self, p, mode, key, velocity, now):
        fresh = p.last_on is None or (p.last_off is not None and now - p.last_off >= 1.2)
        first = self.anchor(p, velocity) if fresh else None
        return self.nav.advance(
            "label_track" if mode == "label_lift" else mode,
            0 if fresh else key - p.last_pitch,
            None if fresh else now - p.last_on,
            velocity,
            first,
        )

    def damp(self, g, row, strength):
        """Prepare a bounded key-up damper from the recorded outgoing edge.

        Only the release path reads this curve. We never infer when the
        current note ends or cut the sustain before an actual key/pedal up.
        """
        if g.local_kind == "impact" or row not in self.outgoing or strength <= 0:
            return
        depth = np.clip(self.outgoing[row], 2, 22)
        t = np.arange(round(0.22 * FPS) + 1) / FPS
        loss = (6 + 0.9 * depth) * (1 - np.exp(-((t / 0.041) ** 1.45))) + 72 * t
        tail = 10 ** (-loss / 20) * (1 - ramp((t - 0.165) / 0.055))
        original = np.interp(
            np.arange(len(t)), np.arange(len(g.energy_release)), g.energy_release, right=0
        )
        g.energy_release = original + min(1.0, strength) * (tail - original)

    def apply(self, g, ctl, key, strength, row, decision):
        path = self.contours.get(row)
        if g.local_kind == "sustain" and hasattr(self, "extended"):
            path = self.extended.get(row, path)
        if path is None or strength <= 0 or ctl[2] != FPS or g.local_kind == "impact":
            return ctl
        goal = g.boundary.goal
        t = np.arange(len(goal)) / FPS
        end = (len(path.level) - 1) / FPS
        # Preserve the existing slide/legato handoff. Only actual key events
        # can renew a pulsed note. Do not sustain an inferred short release.
        if g.local_kind == "pulsed":
            end = min(end, 0.23)
        start = 0.036 if g.previous < 0 else 0.098
        if decision.slide is not None:
            start = max(start, decision.travel + 0.045)
        if decision.scoop is not None:
            start = max(start, 0.155)
        if end < start + 0.090 or t[-1] < 0.20:
            return ctl
        gain = min(1.0, float(strength))
        weight = gain * ramp((t - start) / 0.062)
        duration = round(end * FPS)
        a = np.minimum(np.arange(len(t)), duration)
        # For brief examples fall back to the original sustain. Longer
        # observations settle on their own last supported energy.
        if end < 0.58 or g.local_kind == "pulsed":
            weight *= 1 - ramp((t - end) / 0.15)
        base = gaussian_filter1d(goal, 0.039 * FPS)
        center = np.median(base[(t >= 0.115) & (t <= 0.19)])
        target = center + path.level[a]
        goal[:] = np.clip(goal + weight * 0.96 * (target - goal), -48.0, 9.0)
        g.flow_weight = weight
        g.force_curve += weight * path.effort[a] * (1 - abs(g.force_curve))
        f = ctl[0].copy()
        n = min(len(t), len(f))
        w = weight[:n] * (1 - ramp((t[:n] - end + 0.045) / 0.125))
        nominal = 440 * 2 ** ((key - 69) / 12)
        dry = 1200 * np.log2(f[:n] / nominal)
        cents = dry + w * (path.cents[a[:n]] - dry)
        f[:n] = nominal * np.exp2(cents / 1200)
        g.linked = dict(
            row=int(row), start=path.start, end=end, fine_end=path.fine_end, entry=start
        )
        return (f, *ctl[1:])
