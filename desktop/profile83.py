"""Two time scales from the B asset alone. No access to T or future keys."""

from dataclasses import replace
import numpy as np
from desktop.techniques import Wave
from desktop.technique81 import Join, glide
from desktop.decision82 import Model, features
from neural.perform import FPS


def periodic(raw):
    """Corroborate at least two cycles on the unflattened cents track."""
    v = np.asarray(raw, float)[: int(4 * FPS)]
    if len(v) < int(0.43 * FPS):
        return
    measures = []
    length = min(int(0.52 * FPS), len(v) - int(0.09 * FPS))
    t = np.arange(length) / FPS
    t = t - t.mean()
    for i in range(
        round(0.06 * FPS), len(v) - length - round(0.025 * FPS) + 1, round(0.056 * FPS)
    ):
        y = v[i : i + length]
        if not np.isfinite(y).all() or np.max(abs(np.diff(y))) > 24:
            continue
        z = y - y.mean() - t * (t @ y) / (t @ t)
        f = np.abs(np.fft.rfft(np.hanning(length) * z, n=2048))
        rate = (33 + np.argmax(f[33:68])) * FPS / 2048
        if rate * length / FPS < 1.96:
            continue
        period = round(FPS / rate)
        phase = t * 2 * np.pi * FPS / period
        basis = np.column_stack([np.cos(phase), np.sin(phase)])
        coef = np.linalg.lstsq(basis, z, rcond=None)[0]
        fit = basis @ coef
        quality = 1 - np.sum((z - fit) ** 2) / (z @ z + 1e-8)
        depth = np.linalg.norm(coef)
        if quality < 0.58 or not 5.5 <= depth <= 90:
            continue
        if (
            min(
                a @ b / (b @ b + 1e-8)
                for a, b in zip(np.array_split(z, 2), np.array_split(fit, 2))
            )
            < 0.52
        ):
            continue
        measures.append((i / FPS, period, depth, quality))
    if not measures:
        return
    a = max(measures, key=lambda r: r[3])
    stable = [
        v
        for v in measures
        if abs(FPS / v[1] - FPS / a[1]) < 0.8 and v[3] >= a[3] - 0.16
    ]
    return (stable[0][0], a[1], float(np.median([v[2] for v in stable])), float(a[3]))


def boundary(ref, start, step):
    """Estimate a local valley, independent of whole-note level differences."""
    t = start + np.arange(-0.110, 0.111, 0.005)
    a = (t - ref.level_start) / ref.level_hop
    if a[0] < 0 or a[-1] >= len(ref.levels):
        return
    z = np.interp(a, np.arange(len(ref.levels)), ref.levels)
    if not np.isfinite(z).all():
        return
    left, right = np.median(z[:8]), np.median(z[-8:])
    if min(left, right) < -65:
        return
    i = 11 + np.argmin(z[11:34])
    depth = float(min(left, right) - z[i])
    rise = np.flatnonzero(z[i:] >= 0.5 * (right + z[i]))
    rise = float(np.clip(0.005 * rise[0] if len(rise) else 0.055, 0.012, 0.065))
    h = ref.pitch_hop
    center = round(start / h)
    d = round(0.103 / h)
    if center < d:
        return
    hz = ref.hz[center - d : center + d + 1]
    if len(hz) != 2 * d + 1:
        return
    ok = np.isfinite(hz) & (hz > 0)
    k = max(2, round(0.033 / h))
    if min(ok[:k].mean(), ok[-k:].mean()) < 0.6:
        return
    measured = 12 * np.log2(np.median(hz[-k:][ok[-k:]]) / np.median(hz[:k][ok[:k]]))
    if abs(measured - step) > 1.1 or measured * step <= 0:
        return
    # Never call a gap a portamento. A repeated deep valley is evidence
    # for a second attack, even when the pitch tracker momentarily stops.
    if depth >= 11 and np.sum(z[10:35] < min(left, right) - 8) >= 3:
        return "break", depth, rise
    if depth <= 6 and ok.all() and abs(left - right) < 9:
        return "join", max(0.0, depth), rise
    return None


def center(values, weights):
    order = np.argsort(values)
    return float(
        np.asarray(values)[
            order[
                np.searchsorted(
                    np.cumsum(np.asarray(weights)[order]), sum(weights) * 0.5
                )
            ]
        ]
    )


class Profile:
    def __init__(self, p):
        base = p.art81
        self.waves = dict(base.waves)
        self.joins = dict(base.joins)
        self.slides = dict(base.slides)
        self.held, self.n = base.held, base.n
        self.breaks = {}
        self.fit = {}
        self.carrier = {}
        self.anchor = None
        self.model = p.decision82
        self.extra_slides = set()
        if not self.model.items:
            return
        ref = p.bank.reference
        for o in self.model.items:
            i = o.row
            if o.edge:
                step = o.x[1] * o.x[0]
                m = p.bank.meta[i]
                edge = boundary(ref, m["t_on"], step)
                if edge and edge[0] == "break":
                    self.breaks[i] = edge[1:]
                    self.joins.pop(i, None)
                    self.slides.pop(i, None)
                elif edge and i not in self.joins:
                    r = round(
                        min(0.155, 0.7 * o.duration, 0.7 * 0.42 * 2 ** o.x[2])
                        / ref.pitch_hop
                    )
                    j = round(m["t_on"] / ref.pitch_hop)
                    hz = ref.hz[max(0, j - r) : j + r + 1]
                    slide = (
                        glide(i, hz, ref.pitch_hop)
                        if len(hz) == 2 * r + 1 and np.all(np.isfinite(hz) & (hz > 0))
                        else None
                    )
                    item = Join(i, step, 0.42 * 2 ** o.x[2], edge[1], edge[2], slide)
                    self.joins[i] = item
                    if slide:
                        self.slides[i] = item
                        self.extra_slides.add(i)
            v = periodic(p.long_pitch.get(i, ()))
            if v and (i in base.waves or v[3] >= 0.74):
                self.fit[i] = v

        # Estimate the carrier only from recurrent periodic motion.
        # Weaker singletons cannot introduce a new style to a straight take.
        good = {k: v for k, v in self.fit.items() if v[3] >= 0.70}
        if len(good) >= 3:
            weights = [v[3] ** 4 for v in good.values()]
            speed = center([FPS / v[1] for v in good.values()], weights)
            extent = center([v[2] for v in good.values()], weights)
            self.anchor = (speed, extent)
            for i, (start, period, depth, quality) in self.fit.items():
                if abs(FPS / period - speed) > 1.65:
                    continue
                old = base.waves.get(i)
                if not old and abs(FPS / period - speed) > 0.8:
                    continue
                # Retain the local shape. Recover missing cycles from the
                # observed, phase-folded fine track, never from target audio.
                if old:
                    shape = old[0].cycle
                    start = old[1]
                else:
                    a = round(start * FPS)
                    data = p.long_pitch[i][a : a + 2 * period]
                    if len(data) < 2 * period or not np.isfinite(data).all():
                        continue
                    v = data.reshape(2, -1).mean(0)
                    v = v - v.mean()
                    v = v - np.linspace(0.0, v[-1] - v[0], period)
                    c = np.flatnonzero((v <= 0) & (np.roll(v, -1) > 0))
                    if not len(c) or np.ptp(v) < 6:
                        continue
                    shape = np.roll(v, -int(c[0]))
                size = round(FPS / (0.65 * speed + 0.35 * FPS / period))
                wave = np.interp(
                    np.arange(size) * len(shape) / size,
                    np.arange(len(shape)),
                    shape,
                    period=len(shape),
                )
                wave -= wave.mean()
                scale = min(35.0, 0.70 * extent + 0.30 * depth)
                wave *= min(
                    scale / max(0.001, np.ptp(wave) / 2),
                    35 / max(0.001, np.max(abs(wave))),
                )
                self.carrier[i] = (
                    Wave(i, np.tile(wave, 2), wave, FPS / size),
                    start,
                    quality,
                )
            self.waves.update(self.carrier)
        # Only confirmed observations enter the extra boundary estimator.
        # Unresolved boundaries remain available to 0.82 as before.
        confirmed = set(self.joins) | set(self.breaks)
        self.model = Model(
            [
                replace(
                    o,
                    edge=o.edge and o.row in confirmed,
                    join=o.row in self.joins,
                    slide=o.row in self.slides,
                    wave=o.row in self.waves,
                    delay=self.waves[o.row][1] if o.row in self.waves else 0.0,
                )
                for o in p.decision82.items
            ]
        )
        self.idx = self.model.tasks["join"][0]
        self.ids = self.model.ids[self.idx]
        self.negative = np.array([int(i) in self.breaks for i in self.ids])
        self.break_depth = (
            float(np.median([v[0] for v in self.breaks.values()]))
            if self.breaks
            else None
        )

    def plan(self, g, q, joined, previous, mode, j, s, wave):
        if not self.model.items:
            return j, s, wave
        trace = g.profile83 = dict(anchor=self.anchor, mode=mode, fit=len(self.fit))
        if not self.anchor and not joined:
            return j, s, wave
        weights = self.model.kernel(features(q.step, q.elapsed, previous))
        if mode != "edges" and self.anchor and not hasattr(g, "tech_vibrato"):
            if wave:
                row = wave[0].row
                if row in self.carrier:
                    item = self.carrier[row]
                    # Delayed onset follows the decision, never the donor note length.
                    wave = (item[0], wave[1], item[2])
                    trace["carrier"] = row
            elif self.carrier:
                for age in (0.36, 0.60, 0.90, 1.20):
                    prob, n, i = self.model.predict(age, weights)
                    idx, y, prior = self.model.tasks[age]
                    if (
                        i in self.carrier
                        and len(idx) >= 4
                        and y.sum() >= 3
                        and n >= 0.75
                        and prob >= 0.60
                    ):
                        v = self.carrier[i]
                        wave = (v[0], max(age, v[1]), v[2])
                        trace["recovered"] = i
                        break
        if (
            mode != "carrier"
            and joined
            and not s
            and not hasattr(g, "tech_slide")
            and len(self.idx) >= 4
            and 0 < abs(q.step) <= 9
        ):
            local = weights[self.idx]
            support = float(local.sum())
            prior = float(self.negative.mean())
            prob = (float(local @ self.negative) + 2 * prior) / (support + 2)
            trace.update(break_probability=prob, support=support)
            if support >= 0.75 and prob >= 0.66 and len(self.breaks) >= 2:
                i = int(self.ids[np.argmax(local * self.negative)])
                if i in self.breaks:
                    d, r = self.breaks[i]
                    trace["break_row"] = i
                    # Reuse the bounded envelope correction. A new bow or
                    # tongue never causes an extra MIDI note or an abrupt cut.
                    j = Join(
                        i, q.step, q.elapsed, min(12.0, 0.5 * (d + self.break_depth)), r
                    )
            elif support >= 0.75 and prob <= 0.36 and not j and len(self.joins) >= 2:
                i = int(self.ids[np.argmax(local * (~self.negative))])
                if i in self.joins and float(local[~self.negative].max()) >= 0.25:
                    j = self.joins[i]
                    trace["join_row"] = i
                    if (
                        i in self.extra_slides
                        and len(self.slides) >= 2
                        and j.step * q.step > 0
                        and abs(j.step - q.step) <= 1
                        and 0.19 <= q.elapsed <= 1.95
                        and abs(q.step) <= 7
                        and self.model.predict("slide", weights)[0] >= 0.35
                    ):
                        s = j
        return j, s, wave
