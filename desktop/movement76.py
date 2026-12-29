"""Compact control-level predictor. Inputs are relative dB trajectories."""

from dataclasses import dataclass
import numpy as np
from desktop.support74 import FPS, ramp, clock
from desktop.flow75 import candidates
from scipy.ndimage import gaussian_filter1d


def ripple(x):
    return x - gaussian_filter1d(x, 12.5)


def features(db, age, step, ioi):
    # 400 ms at 250 Hz, ending 20 ms before the conditioning cut.
    x = np.asarray(db, float)
    fast = ripple(x)
    first, last = np.split(fast, 2)

    def logsd(a):
        return np.log(max(0.04, np.std(a)))

    delta = np.diff(x)
    # No absolute pitch, level, recording identity or future duration.
    return np.array(
        [
            1,
            logsd(fast),
            logsd(first),
            logsd(last),
            logsd(delta),
            np.log(max(0.10, np.std(x))),
            np.tanh((x[-20:].mean() - x[:20].mean()) / 3),
            np.tanh(np.log(max(0.1, age) / 0.8)),
            np.tanh(step / 5),
            np.tanh(np.log(max(0.05, ioi) / 0.45)),
        ]
    )


# Reproducible robust fit. One population model; no instrument ID lookup.
BETA = np.array(
    [
        -0.08913868,
        0.70282131,
        -0.13406752,
        0.34900345,
        -0.04873186,
        0.00026547,
        0.04500322,
        -0.08419853,
        0.0485797,
        0.00287747,
    ]
)


def cues(step, dt, touch):
    return np.array(
        [
            np.tanh(step / 4.0),
            np.tanh(abs(step) / 6.0),
            np.tanh(np.log(max(0.06, dt) / 0.42)),
            np.tanh(touch / 1.8),
        ]
    )


def predict(feature, step, dt, age):
    log_depth = feature[:-3] @ BETA[:-3]
    log_depth += BETA[-2] * np.tanh(step / 5) + BETA[-1] * np.tanh(
        np.log(max(0.05, dt) / 0.45)
    )
    return np.clip(
        np.exp(log_depth + BETA[-3] * np.tanh(np.log(np.maximum(0.1, age) / 0.8))),
        0.04,
        3.0,
    )


@dataclass
class Link:
    row: int
    start: int
    overlap: int
    old: int
    depth: float
    feature: np.ndarray
    seam: np.ndarray


class Continuations:
    """A bounded bank of compatible continuations derived at load from B only."""

    ablation = "full"

    def __init__(self, bank, motion):
        self.links = {}
        self.first = {}
        self.local_depth = {}
        if not motion.paths:
            return
        rows = list(motion.paths)
        meta = bank.meta
        ref = bank.reference
        levels = np.asarray([meta[i].get("level_db", 0.0) for i in rows])
        levels = (levels - np.median(levels)) / max(1.0, np.std(levels))
        self.source = []
        self.paths = motion.paths
        win = round(0.122 * FPS)
        entries, starts, ids = candidates({i: motion.parts[i] for i in rows})
        self.entries = entries
        self.ids = ids
        if not entries:
            return
        scale = np.array([0.50, 0.65, 0.10])
        for i, touch in zip(rows, levels):
            m = meta[i]
            dt = m["t_on"] - meta[i - 1]["t_on"] if i else 0
            step = m["midi"] - meta[i - 1]["midi"] if i and 0.05 <= dt < 1.6 else 0.0
            self.source.append(cues(step, dt if 0.05 <= dt < 1.6 else 0.42, touch))
            f = motion.parts[i]
            cut = len(f)
            self.first[i] = f[-win:].copy()
            body = motion.paths[i][0]
            self.local_depth[i] = np.sqrt(
                gaussian_filter1d((1.12 * body[:, 1]) ** 2, 50)
            )
            if cut < 142:
                continue
            # Do not learn a bow lift or breath cut as a persistent fluctuation.
            # Use an earlier interior window if input power falls away.
            used = cut
            while used > 155 and np.mean(f[used - 24 : used, 0]) < -2.3:
                used -= 10
            tx = m["t_on"] + np.arange(used - 105, used - 5) / FPS
            db = np.interp(
                (tx - ref.level_start) / ref.level_hop,
                np.arange(len(ref.levels)),
                ref.levels,
            )
            if not np.isfinite(db).all():
                continue
            feat = features(db, used / FPS, step, dt)
            err = np.mean(((starts - f[-win:]) * scale) ** 2, axis=(1, 2))
            err[ids == i] = np.inf
            self.links[i] = Link(
                i, cut - win, win, cut, float(np.std(ripple(db))), feat, err
            )
        self.source = np.array(self.source)
        self.rows = np.array(rows)
        self.ix = np.array([rows.index(i) for i in ids])
        self.logdepth = np.log(
            np.array(
                [
                    max(0.04, self.links[i].depth) if i in self.links else 0.1
                    for i in rows
                ]
            )
        )
        self.clock = clock(round(FPS * 6.5))
        self.ages = np.array([0.6, 0.8, 1.2, 1.6, 2.0])
        self.fade = ramp(np.linspace(0, 1, win))[:, None]

    def render(self, row, q):
        """Keep the observed first action. Select a compatible interior for
        the remainder only. No upcoming notes or assumed key length."""
        link = self.links.get(row)
        if link is None:
            return None
        path, _ = self.paths[row]
        if link.old + 40 >= len(path):
            return None
        baseline = self.ablation == "persist"
        generic = self.ablation == "neutral"
        step, dt, touch = (
            (q.step, q.elapsed, q.touch)
            if q is not None and not generic
            else (0.0, 0.42, 0.0)
        )
        distance = np.mean((self.source - cues(step, dt, touch)) ** 2, axis=1)
        if generic or baseline:
            distance *= 0
        mass = np.exp(-3.5 * distance)
        centre = mass @ self.logdepth / mass.sum()
        # A poorly matched key gets little contextual reweighting.
        trust = float(np.max(mass)) * min(1.0, (len(mass) - 2) / 5.0)
        cost = link.seam + 0.42 * trust * distance[self.ix]
        k = int(np.argmin(cost))
        if not np.isfinite(cost[k]):
            return None
        j, a = self.entries[k]
        tail, used = self.paths[j]
        out = path.copy()
        start = link.start
        n = len(path) - start
        # Every candidate starts in the note body. Its precomputed continuation
        # covers the rest without restarting the attack.
        out[start:] = tail[a : a + n]
        out[start : link.old] = self.first[row] + self.fade * (
            out[start : link.old] - self.first[row]
        )
        t = self.clock[: len(out)]
        window = ramp((t - (link.old / FPS - 0.04)) / 0.24)
        if baseline:
            depth = np.full(len(t), max(0.04, link.depth))
        else:
            estimated = predict(link.feature, step, dt, self.ages)
            # Prior remains tied to the measured prefix; as the key stays
            # down, shrink towards compatible movements of this capture.
            weight = (0.12 + 0.34 * ramp((t - link.old / FPS) / 1.15)) * trust
            depth = np.exp(
                (1 - weight) * np.log(np.interp(t, self.ages, estimated))
                + weight * centre
            )
        # Smoothly carry depth across joins, never amplify unsupported silence.
        # Relative contour and small pitch motion come from the same B segment.
        denom = self.local_depth[j][a : a + n]
        adjust = np.clip(depth[start:] / np.maximum(denom, 0.10), 0.48, 1.95)
        gain = 1 + (adjust - 1) * window[start:] * ramp(denom / 0.14)
        out[start:, 1] *= gain
        out[start:, 2] *= np.sqrt(gain)
        out[start:, 0] *= 0.55 + 0.45 * gain
        report = dict(
            initial=int(row),
            next=int(j),
            join_s=link.old / FPS,
            observed=link.depth,
            predicted=float(depth[link.old]),
            late=float(depth[-1]),
            step=float(step),
            elapsed=float(dt),
            trust=trust,
        )
        return (out, (row,) + used), report


def residual(level, t, info):
    """Final limited correction of local depth only. Run on the DDSP worker."""
    d = t - info["join_s"]
    if d[-1] < 0.02:
        return 0.0
    active = ramp((d - 0.02) / 0.24) * ramp((level + 47) / 17)
    fine = level - gaussian_filter1d(level, 5)
    spread = np.sqrt(gaussian_filter1d(fine * fine, 16))
    depth = info["predicted"] + (info["late"] - info["predicted"]) * ramp(d / 1.35)
    scale = np.clip(depth / np.maximum(spread, 0.085), 0.65, 1.70)
    return active * np.clip(fine * (scale - 1), -1.35, 1.35)
