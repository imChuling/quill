"""Optional Solo index for wide, corroborated bends and voiced transitions.

The index is derived at bank load. The playback state never sees a waveform,
the source score position, the receiver name or a future key event.
"""

from copy import copy
from dataclasses import dataclass, replace

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from desktop.linked import extract
from desktop.transfer import Transfer
from neural.perform import FPS

MODE = "label_evidence"


def oscillation(hz, nominal, level, fine):
    """Find at least two returning cycles. Reject isolated bends and note steps."""
    n = len(hz)
    if n < 0.36 * FPS or not np.isfinite(level).all():
        return
    raw = 1200 * np.log2(np.maximum(1.0, hz) / nominal)
    valid = np.isfinite(raw) & (abs(raw) < 172)
    start = round(0.056 * FPS)
    if valid[start:].mean() < 0.78:
        return
    idx = np.flatnonzero(valid)
    if np.max(np.diff(idx)) > 0.055 * FPS:
        return
    x = np.interp(np.arange(n), idx, raw[idx])
    x = gaussian_filter1d(x, 0.007 * FPS)
    # Re-centre locally. Cross-check the saved full-take tracker against the
    # independently windowed autocorrelation where available.
    body = x[start:]
    if np.percentile(body, 92) - np.percentile(body, 8) < 57:
        return
    core = level[start:]
    if np.percentile(core, 85) - np.percentile(core, 8) > 17:
        return
    wave = body - gaussian_filter1d(body, 0.082 * FPS)
    turns = []
    for sign in (1.0, -1.0):
        peaks = find_peaks(sign * wave, prominence=24, distance=0.088 * FPS)[0]
        turns.extend((int(k), sign) for k in peaks)
    turns.sort()
    best = 0.0
    for offset in range(len(turns) - 3):
        sub = turns[offset : offset + 4]
        times = np.array([a for a, s in sub])
        steps = np.diff(times)
        if any(a[1] == b[1] for a, b in zip(sub, sub[1:])):
            continue
        if steps.min() < 0.037 * FPS or steps.max() > 0.185 * FPS:
            continue
        period = (times[-1] - times[0]) * 2.0 / 3.0
        if not 3.25 <= FPS / period <= 9.4:
            continue
        if np.max(steps) / np.min(steps) > 2.25:
            continue
        left = max(0, times[0] - int(period * 0.35))
        right = min(len(body), times[-1] + int(period * 0.35))
        segment = wave[left:right]
        lag = int(round(period))
        u, v = segment[:-lag], segment[lag:]
        if len(u) < 0.62 * lag:
            continue
        sim = (u @ v) / max(1.0, np.linalg.norm(u) * np.linalg.norm(v))
        if sim < 0.51:
            continue
        if min(abs(np.diff(wave[times]))) < 39:
            continue
        # An abrupt staircase is a trill or a tracker jump, not vibrato.
        if np.max(abs(np.diff(segment))) > 0.26 * np.ptp(segment) or np.max(
            abs(np.diff(raw[start + left : start + right]))
        ) > 0.51 * np.ptp(segment):
            continue
        best = max(best, float(sim))
    if best <= 0:
        return
    confidence = best
    if fine is not None and len(fine) >= 0.28 * FPS:
        count = min(n, len(fine))
        a = wave[: count - start]
        b = np.asarray(fine[start:count], dtype=float)
        if not np.isfinite(b).all():
            return
        b = b - gaussian_filter1d(b, 0.082 * FPS)
        corr = (a @ b) / max(1.0, np.linalg.norm(a) * np.linalg.norm(b))
        if corr < 0.56:
            return
        confidence = (best + float(corr)) * 0.5
    elif best < 0.78 or valid[start:].mean() < 0.9:
        return
    return confidence


@dataclass(frozen=True)
class Connection:
    row: int
    step: float
    elapsed: float
    depth: float
    rise: float
    span: np.ndarray | None


def transition(ref, prev, row, m):
    """Evidence on both sides of a boundary. Never bridge unvoiced frames."""
    at = m["t_on"]
    gap = at - prev["t_on"] - prev["dur"]
    elapsed = at - prev["t_on"]
    step = m["midi"] - prev["midi"]
    if not (
        -0.06 <= gap <= 0.065
        and 0.21 <= elapsed <= 2.5
        and m["dur"] >= 0.19
        and 0.7 <= abs(step) <= 6.4
    ):
        return
    hop = ref.pitch_hop
    idx = np.arange(
        max(0, int((at - 0.169) / hop)), min(len(ref.hz), int((at + 0.167) / hop))
    )
    if len(idx) < 15:
        return
    t = idx * hop - at
    f = ref.hz[idx]
    if not np.all(np.isfinite(f) & (f > 45)):
        return
    p = 69 + 12 * np.log2(f / 440)
    left = p[t < -0.09]
    right = p[t > 0.09]
    if min(len(left), len(right)) < 3:
        return
    lo, hi = np.median(left), np.median(right)
    if max(abs(lo - prev["midi"]), abs(hi - m["midi"])) > 0.48:
        return
    if abs(hi - lo) < 0.68 or (hi - lo) * step <= 0:
        return
    db = np.interp(
        (idx * hop - ref.level_start) / ref.level_hop,
        np.arange(len(ref.levels)),
        ref.levels,
    )
    if not np.isfinite(db).all():
        return
    mid = np.abs(t) < 0.083
    k = np.argmin(np.where(mid, db, np.inf))
    depth = max(0.0, 0.5 * (np.median(db[t < -0.09]) + np.median(db[t > 0.09])) - db[k])
    if depth > 10.0:
        return
    hit = np.flatnonzero((t >= t[k]) & (db >= np.median(db[t > 0.09]) - 1.8))
    rise = float(np.clip(t[hit[0]] - t[k] if len(hit) else 0.06, 0.026, 0.105))
    pos = (p - lo) / (hi - lo)
    span = None
    through = np.flatnonzero((pos > 0.12) & (pos < 0.88) & (abs(t) < 0.118))
    if len(through) >= 5 and max(np.diff(through)) <= 2:
        i = max(0, through[0] - 2)
        j = min(len(t), through[-1] + 3)
        a = pos[i:j]
        duration = (j - i - 1) * hop
        if (
            0.078 <= duration <= 0.2
            and np.count_nonzero((a > 0.20) & (a < 0.80)) * hop >= 0.048
            and a[0] < 0.19
            and a[-1] > 0.81
            and np.max(abs(np.diff(a))) < 0.34
            and np.maximum(0, -np.diff(a)).sum() < 0.18
            and np.max(abs(np.r_[left - lo, right - hi])) < 0.39
        ):
            z = gaussian_filter1d(np.maximum.accumulate(a), 0.75)
            span = 1 - np.interp(
                np.linspace(0, 1, round(duration * FPS) + 1),
                np.linspace(0, 1, len(z)),
                (z - z[0]) / (z[-1] - z[0]),
            )
    return Connection(int(row), float(step), float(elapsed), float(depth), rise, span)


class Evidence:
    def __init__(self, p):
        c = copy(p.continuity)
        c.contours = dict(c.contours)
        c.nav = type(c.nav)(c.meta, c.nav.rows.tolist())
        ref = p.bank.reference
        self.wide = {}
        self.edges = []
        rows = c.nav.rows
        for j, row in enumerate(rows):
            m = c.meta[row]
            if (
                j
                and row not in c.parents
                and "note_idx" in c.meta[rows[j - 1]]
                and m.get("note_idx", -1) == c.meta[rows[j - 1]].get("note_idx", -1) + 1
            ):
                edge = transition(ref, c.meta[rows[j - 1]], row, m)
                if edge is not None:
                    self.edges.append(edge)
            if row in c.parents:
                continue
            dur = m["dur"]
            if j + 1 < len(rows):
                dur = min(dur, c.nav.time[j + 1] - c.nav.time[j])
            if dur < 0.39:
                continue
            path = extract(ref, row, m, dur, p.fine_pitch.get(row), verify=oscillation)
            if path is not None and len(path.level) >= 0.32 * FPS:
                self.wide[int(row)] = path
                c.contours[row] = path
        if self.wide:
            c.prepare_holds()
        self.router = c
        self.model = Transfer.fit(c)
        self.slides = [e for e in self.edges if e.span is not None]
        self.reset()

    def reset(self):
        self.last_slide = None
        self.selected = None
        if self.model:
            self.model.reset()

    def choose(self, p, mode, key, velocity, now):
        from desktop.arc import MODE as ARC

        fresh = p.last_on is None or (
            p.last_off is not None and now - p.last_off >= 1.2
        )
        if fresh:
            self.reset()
        self.selected = None
        if (
            not fresh
            and p.last_pitch is not None
            and (p.last_off is None or now - p.last_off <= 0.035)
        ):
            step = key - p.last_pitch
            dt = now - p.last_on

            def cost(e):
                return abs(step - e.step) / 1.2 + abs(
                    np.log2(max(0.055, dt) / e.elapsed)
                )

            if self.edges and step and dt >= 0.14:
                pool = (
                    self.slides
                    if self.slides
                    and (self.last_slide is None or now - self.last_slide > 0.85)
                    else self.edges
                )
                e = min(pool, key=cost)
                if e.step * step > 0 and cost(e) < 1.15:
                    self.selected = e if pool is self.slides else replace(e, span=None)
                else:
                    e = min(self.edges, key=cost)
                    if e.step * step > 0 and cost(e) < 1.15:
                        self.selected = replace(e, span=None)
        self.now = now
        if self.model:
            return self.model.choose(p, ARC, key, velocity, now)
        return self.router.choose(p, mode, key, velocity, now)

    def apply(self, g, ctl, key, strength, row, decision):
        from desktop.techniques import Connected, Slide, render_slide

        e = self.selected
        join = slide = None
        if decision.slide is not None:
            self.last_slide = self.now
        if (
            e
            and g.previous >= 0
            and g.previous != key
            and g.local_kind == "sustain"
            and strength > 0
            and not decision.manual
            and decision.scoop is None
        ):
            if decision.join is None:
                g.separation = Connected(e.depth, e.rise, min(strength, 1.0))
                g.separation.plan(g, ctl[2])
                join = e.row
                g.tech_join = (e.row, e.depth, e.rise)
            if e.span is not None and decision.slide is None:
                slide = e.row
                travel = (len(e.span) - 1) / FPS
                s = Slide(e.row, e.span, np.zeros_like(e.span), travel)
                ctl = render_slide(g, ctl, key, strength, s, travel)
                decision = replace(decision, slide=e.row, travel=travel)
                self.last_slide = self.now
        ctl = self.router.apply(g, ctl, key, strength, row, decision)
        if self.model:
            ctl = self.model.realize(g, ctl, self.router, row)
        if hasattr(g, "linked"):
            g.linked["wide"] = row in self.wide
            g.linked.update(voiced_join=join, voiced_slide=slide)
        return ctl
