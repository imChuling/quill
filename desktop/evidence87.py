"""Source-only observation and causal scheduling for Native Solo.

An alternative inventory for the existing technique renderer. No lookahead,
target spectrum, instrument names or label files are available to the fit.
"""

from copy import copy
from dataclasses import replace
import numpy as np
from scipy.ndimage import gaussian_filter1d
from desktop.decision82 import features
from desktop.technique81 import Join
from desktop.techniques import Slide, Wave
from desktop.trajectory86 import Trajectory, paths, cycles, FPS


def measured(row, raw):
    """Estimate extent from local turning points before the bandpass and cap."""
    seq = cycles(row, raw, wide=True)
    if not seq:
        # A note can begin halfway through a period. Also test falling crossings;
        # their successors are searched in a separate phase class.
        neg = cycles(row, -np.asarray(raw, float), wide=True)
        seq = tuple(replace(c, values=-c.values, slope=-c.slope) for c in neg)
    if not seq:
        return ()
    x = np.asarray(raw, float)
    result = []
    for c in seq:
        a, n = c.start, len(c.values)
        u = gaussian_filter1d(x[a : a + n + 1], 0.004 * FPS)
        v = u - np.linspace(u[0], u[-1], len(u))
        excursion = np.ptp(v) / 2
        if np.max(np.abs(np.diff(u))) > 23 or np.max(abs(v)) > 136:
            return ()
        # Preserve weak/strong cycles rather than applying the bank average.
        # Limit compensation for tracker error and very wide pitch excursions.
        scale = min(48 / max(abs(c.values)), np.clip(excursion / c.depth, 0.92, 1.28))
        result.append(
            replace(
                c,
                values=c.values * scale,
                depth=float(c.depth * scale),
                slope=float(c.slope * scale),
            )
        )
    return tuple(result)


def boundary(ref, at, step, elapsed, duration, row):
    """Confirm connected energy and measure a crossing between stable plateaux.

    The connection may be much shorter than a portamento. A reattack with a
    deep valley is explicit negative evidence. Missing measurements abstain.
    """
    if not (0.65 <= abs(step) <= 12 and min(elapsed, duration) >= 0.14):
        return
    times = at + np.arange(-0.115, 0.116, 0.005)
    idx = (times - ref.level_start) / ref.level_hop
    if idx[0] < 0 or idx[-1] >= len(ref.levels):
        return
    lo, hi = int(idx[0]), min(len(ref.levels), int(idx[-1]) + 2)
    db = np.interp(idx - lo, np.arange(hi - lo), ref.levels[lo:hi])
    if not np.isfinite(db).all():
        return
    left, right = np.median(db[:9]), np.median(db[-9:])
    if min(left, right) < -65:
        return
    j = int(9 + np.argmin(db[9:-9]))
    gap = max(0.0, float(min(left, right) - db[j]))
    if gap > 9:
        return False
    h = ref.pitch_hop
    k = round(at / h)
    radius = round(min(0.255, 0.78 * elapsed, 0.78 * duration) / h)
    if radius < 7 or k < radius or k + radius >= len(ref.hz):
        return
    z = ref.hz[k - radius : k + radius + 1]
    valid = np.isfinite(z) & (z > 0)
    if not valid.all():
        return
    q = 12 * np.log2(z / 440)
    m = max(3, round(0.038 / h))
    a, b = np.median(q[:m]), np.median(q[-m:])
    if abs(b - a - step) > 1.0 or (b - a) * step <= 0:
        return
    rise = np.flatnonzero(db[j:] >= (db[j] + right) / 2)
    rise = float(np.clip(0.005 * rise[0] if len(rise) else 0.055, 0.012, 0.07))
    item = Join(row, step, elapsed, gap, rise)
    if not 1.25 <= abs(b - a) <= 9.5:
        return item
    u = (q - a) / (b - a)
    if max(np.ptp(u[:m]), np.ptp(u[-m:])) > 0.42:
        return item
    f = gaussian_filter1d(u, 0.007 / h)
    centers = np.flatnonzero((f[:-1] < 0.5) & (f[1:] >= 0.5))
    if len(centers) != 1 or abs(centers[0] - radius) * h > 0.105:
        return item
    mid = centers[0]
    left = np.flatnonzero(f[: mid + 1] <= 0.10)
    right = np.flatnonzero(f[mid + 1 :] >= 0.90)
    if not len(left) or not len(right):
        return item
    i, j = left[-1], mid + 1 + right[0]
    width = (j - i) * h
    if not 0.052 <= width <= 0.345:
        return item
    part = f[i : j + 1]
    if np.sum(abs(np.diff(part))) > 1.20 or np.max(abs(np.diff(u[i : j + 1]))) > 0.34:
        return item
    # An intermediate sustained pitch is evidence for an ornament or step.
    mono = np.maximum.accumulate(part)
    dt = np.diff(np.interp(np.linspace(0.14, 0.86, 7), mono, np.arange(len(part))) * h)
    if dt.max() > min(0.078, 0.47 * width):
        return item
    length = float(np.clip(width * 1.23, 0.066, 0.32))
    span = np.interp(
        np.linspace(0, 1, round(length * FPS) + 1), np.linspace(0, 1, len(part)), mono
    )
    span = 1 - (span - span[0]) / (span[-1] - span[0])
    return replace(item, glide=Slide(row, span, np.zeros_like(span), length))


class Evidence(Trajectory):
    """Fit once per B. Reuse the 0.86 execution path and its bounded continuation."""

    def __init__(self, p):
        self.profile = copy(p.profile83)
        joins = self.profile.joins = dict(self.profile.joins)
        self.breaks = set(self.profile.breaks)
        self.chains = {}
        self.starts = {}
        self.waves = {}
        self.items = p.decision82.items
        ref = p.bank.reference
        for o in self.items:
            i = o.row
            if o.edge and ref is not None:
                event = boundary(
                    ref,
                    p.bank.meta[i]["t_on"],
                    o.x[0] * o.x[1],
                    0.42 * 2 ** o.x[2],
                    o.duration,
                    i,
                )
                if event is False:
                    self.breaks.add(i)
                    joins.pop(i, None)
                elif event and i not in self.breaks:
                    joins[i] = event
            c = measured(i, p.long_pitch.get(i, ()))
            if not c and ref is not None and o.duration >= 0.38:
                # Extended-range backup when the per-note fine tracker drops out.
                t = (
                    p.bank.meta[i]["t_on"]
                    + np.arange(int(min(4, o.duration) * FPS)) / FPS
                )
                u = t / ref.pitch_hop
                l = max(0, int(u[0]))
                h = min(len(ref.hz), int(u[-1]) + 2)
                if h > l:
                    z = np.interp(
                        u, np.arange(l, h), ref.hz[l:h], left=np.nan, right=np.nan
                    )
                    alt = measured(i, 1200 * np.log2(np.where(z > 0, z, np.nan) / 440))
                    if alt and np.median([a.depth for a in alt]) >= 13:
                        c = alt
            if not c:
                continue
            # New candidates need repeated, coherent motion. Original supported
            # cycles retain their own onset, even if a second attack is late.
            if i not in self.profile.waves and (
                np.median([z.depth for z in c]) < (12 if len(c) == 2 else 8)
            ):
                continue
            self.chains[i] = c
            period = float(np.median([len(z.values) for z in c]))
            delay = max(0.085, (c[0].start - 0.42 * period) / FPS)
            self.starts[i] = delay
            self.waves[i] = Wave(
                i, np.concatenate([z.values for z in c]), c[-1].values, FPS / period
            )
        self.paths = {}
        for positive in (False, True):
            self.paths.update(
                paths(
                    {
                        i: c
                        for i, c in self.chains.items()
                        if bool(c[0].slope >= 0) == positive
                    }
                )
            )
        from desktop.crossings87 import corroborate

        self.widths = {}
        if hasattr(p, "crossings87"):
            for i, j in list(joins.items()):
                if j.glide is None:
                    continue
                width = corroborate(p.crossings87[i])
                self.widths[i] = width
                if width is not None and width < max(0.020, 0.17 * j.glide.duration):
                    joins[i] = replace(j, glide=None)
        self.slides = {
            i: j
            for i, j in joins.items()
            if j.glide is not None and i not in self.breaks
        }
        self.profile.slides = self.slides
        self.ids = np.array([o.row for o in self.items], int)
        self.X = np.array([o.x for o in self.items], float).reshape(-1, 5)
        self.dur = np.array([o.duration for o in self.items])
        self.delay = np.array([self.starts.get(i, 10.0) for i in self.ids])
        self.exposure = []
        for age in (0.16, 0.24, 0.34, 0.48, 0.68, 0.92, 1.2):
            risk = self.dur >= max(0.38, age + 0.08)
            active = risk & (self.delay <= age)
            if active.sum() >= 2:
                self.exposure.append(
                    (
                        age,
                        np.flatnonzero(risk),
                        np.flatnonzero(active),
                        float(active.sum() / risk.sum()),
                    )
                )
        self.edge = np.array([o.edge for o in self.items], bool)
        self.join = np.isin(self.ids, list(joins)) & self.edge
        self.glide = np.isin(self.ids, list(self.slides)) & self.join
        self.steps = self.X[:, 0] * self.X[:, 1]
        self.observed = self.join | np.isin(self.ids, list(self.breaks))

    def choose(self, d, selected):
        # Already resolved before rendering. Don't vote a second time.
        return None

    def weights(self, d):
        x = features(d["step"], d["elapsed"], d["past"])
        delta = (self.X - x) / [1.22, 1.02, 0.69, 1.48, 4.0]
        return np.exp(-0.5 * np.einsum("ij,ij->i", delta, delta))

    def transition(self, d, w):
        step = d["step"]
        if (
            not d["joined"]
            or not 1 <= abs(step) <= 9
            or not 0.14 <= d["elapsed"] <= 2.0
        ):
            return
        similar = (np.abs(self.steps - step) <= 1.35) & (self.steps * step > 0)
        match = similar & self.join
        if not match.any():
            return
        total = w[self.observed].sum()
        support = w[match].sum() / (total + 0.32)
        best = int(np.argmax(w * match))
        if w[best] < 0.29 or support < 0.36:
            return
        pos = match & self.glide
        share = w[pos].sum() / (0.50 + w[self.edge].sum())
        if pos.any() and abs(step) <= 7:
            k = int(np.argmax(w * pos))
            if w[k] >= 0.36 and (share >= 0.36 or (k == best and share >= 0.125)):
                return self.slides[self.ids[k]], float(share)
        return replace(self.profile.joins[self.ids[best]], glide=None), float(share)

    def hold(self, w):
        # Compare at-risk donors only. A short note ending before age t is
        # censored, not a counterexample to late vibrato.
        for age, risk, active, prior in self.exposure:
            support = w[risk].sum()
            prob = (w[active].sum() + 1.5 * prior) / (support + 1.5)
            if prob < 0.51 or (support < 0.42 and prior < 0.7):
                continue
            k = int(active[np.argmax(w[active])])
            return int(self.ids[k]), float(prob), age

    def plan(self, g, join, slide, wave, mode):
        d = g.decision82
        if not len(self.ids) or getattr(g, "held_restrike", False):
            return join, slide, wave
        trace = g.evidence87 = {"mode": mode}
        w = self.weights(d)
        linked = d["joined"] and "break_row" not in g.profile83
        if linked and mode in ("on", "edge87") and not hasattr(g, "tech_slide"):
            if slide and slide.row not in self.slides:
                slide = None
            if join and join.row in self.breaks:
                join = None
            result = self.transition(d, w)
            if result:
                item, score = result
                trace["link"] = [int(item.row), score, bool(item.glide)]
                if item.glide is not None:
                    slide = join = item
                elif not slide:
                    join = item
        if mode in ("on", "wave87") and not hasattr(g, "tech_vibrato"):
            choice = self.hold(w)
            if choice:
                i, prob, age = choice
                delay = max(self.starts[i], age - 0.055)
                wave = (self.waves[i], delay, prob)
                trace["hold"] = [i, delay, prob, age]
            elif wave and wave[0].row in self.waves:
                i = wave[0].row
                wave = (
                    self.waves[i],
                    max(self.starts[i], min(wave[1], self.starts[i] + 0.09)),
                    wave[2],
                )
        return join, slide, wave
