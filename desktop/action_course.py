"""Causal articulation and sustain estimates fitted to one Behavior asset.

Time zero models the measured handoff. Later columns are risk sets: each
uses only source notes still observable at that age. No score lookahead.
"""

from dataclasses import dataclass, replace
import math

import numpy as np

from desktop.evolution import AGE

MODE = "label_course"
N = len(AGE)
# edge probabilities, sustain incidence, unconditional depth and active rate.
ACTIVE = slice(2, 2 + N)
DEPTH = slice(2 + N, 2 + 2 * N)
RATE = slice(2 + 2 * N, 2 + 3 * N)


def feature(step, dt, prior):
    # Tempo is continuous; large gaps never bridge phrases.
    direction = 1.0 if step > 0 else -1.0 if step < 0 else 0.0
    size = min(abs(step), 9.0) / 5.0
    pace = max(-1.5, min(1.5, math.log2(max(0.07, dt) / 0.4)))
    return np.array(
        [
            direction,
            size,
            direction * size,
            pace,
            float(step == 0),
            prior[0],
            prior[0] * direction,
            prior[1],
            prior[2],
            prior[3],
        ]
    )


@dataclass(frozen=True)
class Example:
    row: int
    x: np.ndarray
    y: np.ndarray


EMPTY = (0.0, 0.0, 0.0, 0.0)


def examples(player, motions):
    notes = player.bank.meta
    v = player.vocabulary
    by_time = {r.time: r for r in motions}
    out = []
    last = None
    prior = EMPTY
    for i in sorted(v.rows, key=lambda j: notes[j]["t_on"]):
        n = notes[i]
        if not all(math.isfinite(n[k]) for k in ("midi", "t_on", "dur")):
            last, prior = None, EMPTY
            continue
        dt = n["t_on"] - last["t_on"] if last else 0.0
        start = last is None or not 0.07 <= dt <= 2.6 or dt - last["dur"] > 0.12
        if start:
            prior = EMPTY
        step = 0 if start else round(n["midi"] - last["midi"])
        x = feature(step, 0.4 if start else dt, prior)
        y = np.full(2 + 3 * N, np.nan)
        if step and abs(step) <= 12 and dt - last["dur"] <= 0.035:
            y[1] = float(i in v.joins)
            if abs(step) <= 9 and dt >= 0.15:
                y[0] = float(i in v.slides)
        r = by_time.get(n["t_on"])
        if r is not None:
            y[ACTIVE] = np.where(np.isfinite(r.depth), r.rate > 0, np.nan)
            y[DEPTH] = r.depth
            y[RATE] = np.where(r.rate > 0, r.rate, np.nan)
        out.append(Example(i, x, y))
        last = n
        prior = (x[0], x[3], float(y[0] == 1), float(y[1] == 1))
    return out


def estimate(x, y):
    # Vectorized masked ridge. Do not impute an early release as a plain hold.
    mask = np.isfinite(y).astype(float).T
    counts = mask.sum(1)
    m = mask @ x / np.maximum(1.0, counts[:, None])
    mean = np.nansum(y, axis=0) / np.maximum(1.0, counts)
    u = (x[None, :, :] - m[:, None, :]) * mask[:, :, None]
    a = np.swapaxes(u, 1, 2)
    b = np.nan_to_num(y.T - mean[:, None])
    w = np.linalg.solve(a @ u + np.eye(x.shape[1]) * 5.0, a @ b[:, :, None])[:, :, 0]
    return counts, mean, m, w


@dataclass(frozen=True)
class Course:
    counts: np.ndarray
    mean: np.ndarray
    gain: np.ndarray
    coeff: np.ndarray
    sites: tuple

    @classmethod
    def fit(cls, rows):
        if len(rows) < 6:
            return None
        x, y = np.stack([v.x for v in rows]), np.stack([v.y for v in rows])
        counts, mean, m, w = estimate(x, y)
        # Contiguous CV. Exclude two successors of a held-out block so
        # its decisions cannot leak through the next training row's state.
        base = np.zeros(y.shape[1])
        full = base.copy()
        ids = np.arange(len(rows))
        for group in np.array_split(ids, 3):
            keep = (ids < group[0]) | (ids > group[-1] + 2)
            n, c, h, g = estimate(x[keep], y[keep])
            err = np.where(n >= 3, y[group] - c, np.nan)
            delta = x[group] @ g.T - (h * g).sum(1)
            base += np.nansum(err**2, axis=0)
            full += np.nansum((err - delta) ** 2, axis=0)
        gain = np.clip((base - full) / (base + 0.01) * 4.0, 0.0, 1.0)
        gain[counts < 7] = 0.0
        w *= gain[:, None]
        return cls(
            counts,
            mean,
            gain,
            np.column_stack([mean - (m * w).sum(1), w]),
            tuple(r.row for r in rows if np.isfinite(r.y[0])),
        )

    def predict(self, x):
        return self.coeff[:, 0] + self.coeff[:, 1:] @ x

    def sustain(self, forecast, model):
        # Shrink toward the original age profile on sparsely supported windows.
        n = self.counts[ACTIVE]
        prob = np.clip(forecast[ACTIVE], 0.0, 1.0)
        prob = (n * prob + 2.0 * model.active / model.count) / (n + 2.0)
        depth = np.clip(forecast[DEPTH], 0.0, 35.0)
        rate = np.clip(forecast[RATE], 3.8, 8.2)
        # Respect the capture distribution and the original active-window clock.
        amp = (n * depth + 2 * model.depth) / (n + 2)
        k = self.counts[RATE]
        speed = (k * rate + 4 * model.rate) / (k + 4)
        return amp, speed, prob

    def plan(self, p, d, source, key, now):
        prev = getattr(p, "course_state", None)
        dt = now - p.last_on if p.last_on is not None else 0.0
        gap = now - p.last_off if p.last_off is not None else 0.0
        fresh = not 0.07 <= dt <= 2.6 or gap > 0.12
        step = 0 if fresh else int(key - p.last_pitch)
        prior = EMPTY if fresh or not prev or prev[0] != p.last_on else prev[1]
        x = feature(step, 0.4 if fresh else dt, prior)
        pred = self.predict(x)
        if source >= 0 and step and gap <= 0.035:
            d = self.boundary(p, d, x, pred, step, dt)
        p.course_state = (now, (x[0], x[3], float(d.slide is not None), float(d.join is not None)))
        p.course_prediction = pred
        return d

    def boundary(self, p, d, x, pred, step, dt):
        v = p.vocabulary
        # Require repeated, compatible glides. An isolated label can
        # still be played explicitly but cannot expand the automatic pool.
        if (
            1 <= abs(step) <= 9
            and dt >= 0.15
            and d.scoop is None
            and len(v.slides) >= 2
            and self.counts[0] >= 6
            and x[-2] == 0
        ):

            def cost(i):
                delta, pace, _ = v.rows[i]
                return abs(delta - step) + 0.65 * abs(pace - x[3])

            candidates = [
                i for i in v.slides if i in self.sites and step * v.rows[i][0] > 0 and cost(i) < 2.0
            ]
            if len(candidates) >= 2:
                row = min(candidates, key=cost)
                # Kernel posterior with two pseudo-opportunities. Use all
                # matching contexts, including observed non-slides.
                weights = [(j, math.exp(-(cost(j) ** 2))) for j in self.sites if cost(j) < 3.0]
                den = sum(w for j, w in weights)
                hits = sum(w for j, w in weights if j in v.slides)
                chance = (hits + 2 * min(1.0, max(0.0, pred[0]))) / (den + 2.0)
                if chance >= 0.20 and cost(row) <= 1.3 and d.slide is None:
                    d = replace(d, slide=row, travel=float(v.slides[row].duration))
        if self.counts[1] >= 6 and v.joins and abs(step) <= 12:
            chance = float(np.clip(pred[1], 0.0, 1.0))
            if d.join is None and chance >= 0.74 and d.slide is None and d.scoop is None:
                row = v.choose(v.joins, step, dt, 80.0)
                d = replace(d, join=row, dip=float(v.joins[row][0]))
            elif d.join is not None:
                # Keep the selected template and use a continuous dip estimate.
                d = replace(d, dip=float(np.clip(d.dip + 2.0 * (self.mean[1] - chance), 0.0, 10.0)))
        return d
