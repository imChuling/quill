"""Recorded cycles and coupled transitions for the Native keyboard.

Only the loaded behaviour supplies time and relative pitch. The renderer owns
the receiver and dynamics. All waveform analysis is done before the first key.
"""

from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy.ndimage import gaussian_filter1d
from desktop.techniques import render_slide
from neural.perform import FPS


@dataclass(frozen=True)
class Cycle:
    row: int
    start: int
    values: np.ndarray
    depth: float
    slope: float


def cycles(row, raw, *, wide=False):
    """Longest phase-contiguous run. No interpolation through tracking gaps."""
    x = np.asarray(raw, float)[: round(4 * FPS)]
    if len(x) < 0.35 * FPS:
        return ()
    ok = np.isfinite(x)
    i = np.arange(len(x))
    if ok.sum() < 0.3 * FPS:
        return ()
    u = np.interp(i, i[ok], x[ok])
    z = gaussian_filter1d(u, 0.008 * FPS) - gaussian_filter1d(u, 0.081 * FPS)
    starts = np.flatnonzero((z[:-1] <= 0) & (z[1:] > 0)) + 1
    run = []
    best = []
    for a, b in zip(starts, starts[1:]):
        n = b - a
        if (
            a < 0.036 * FPS
            or b > len(x) - 0.025 * FPS
            or not (3.45 if wide else 3.85) <= FPS / n <= (9.25 if wide else 8.7)
            or not ok[a : b + 1].all()
            or abs(np.diff(u[a : b + 1])).max() > 24
        ):
            run = []
            continue
        w = z[a : b + 1] - np.linspace(z[a], z[b], n + 1)
        # Remove local DC without a discontinuity at the two crossings.
        w -= w[:-1].mean() * (1 - np.cos(2 * np.pi * np.arange(n + 1) / n))
        w = w[:-1]
        depth = float(np.ptp(w) / 2)
        peak = float(abs(w).max())
        sp = abs(np.fft.rfft(w)) ** 2
        if (
            not 5 <= depth <= (115 if wide else 70)
            or sp[1] < (0.66 if wide else 0.76) * sp.sum()
            or min(w.max(), -w.min()) < 0.48 * depth
        ):
            run = []
            continue
        w = w * min(1.0, 35 / peak)
        v = Cycle(int(row), int(a), w, float(np.ptp(w) / 2), float((w[2] - w[-2]) / 4))
        if run:
            last = run[-1]
            if (
                not 0.68 <= len(w) / len(last.values) <= 1.46
                or not 0.44 <= v.depth / last.depth <= 2.26
            ):
                run = []
        run.append(v)
        if len(run) > len(best):
            best = run.copy()
    return tuple(best) if len(best) >= 2 else ()


def paths(chains):
    """Concatenate *successors* of similar cycles, never time-stretch the fundamental."""
    pairs = [(a, b) for chain in chains.values() for a, b in zip(chain, chain[1:])]
    if not pairs:
        return {}

    # Nearest-neighbour first order continuation conditioned on period,
    # excursion and crossing slope. The observed prefix always wins.
    def context(v):
        return np.log([len(v.values), v.depth, max(0.2, v.slope)]) / [0.13, 0.36, 0.56]

    if len(pairs) > 512:
        pairs = [pairs[i] for i in np.linspace(0, len(pairs) - 1, 512, dtype=int)]
    x = np.array([context(a) for a, _ in pairs])
    target = np.array([context(b) for _, b in pairs])
    rows = np.array([a.row for a, _ in pairs])
    result = {}
    for row, chain in chains.items():
        current = chain[-1]
        v = context(current)
        pieces = list(chain)
        n = sum(len(q.values) for q in pieces)
        used = np.zeros(len(pairs))
        while n < 6.4 * FPS:
            ds = np.sum((v - x) ** 2, axis=1) + 0.50 * np.sum((v - target) ** 2, axis=1)
            # Prefer continuity and same-take neighbours over instant repeats.
            cost = ds + 0.45 * (rows != row) + used
            k = int(cost.argmin())
            if ds[k] > 6.5:
                # No comparable continuation: retain this note's measured run.
                pieces.extend(chain)
                n += sum(len(c.values) for c in chain)
                continue
            used *= 0.62
            used[k] += 1.45
            pieces.append(pairs[k][1])
            v = target[k]
            n += len(pieces[-1].values)
        signal = np.concatenate([q.values for q in pieces])
        result[row] = (
            signal,
            tuple((q.row, q.start, len(q.values)) for q in pieces),
            len(chain),
        )
    return result


class Trajectory:
    def __init__(self, p):
        self.chains = {}
        self.profile = p.profile83
        for row in self.profile.waves:
            raw = p.long_pitch.get(row, ())
            chain = cycles(row, raw)
            if chain:
                self.chains[row] = chain
        self.paths = paths(self.chains)
        obs = [o for o in p.decision82.items if o.edge]
        self.rows = np.array([o.row for o in obs], int)
        self.x = np.array([[o.x[0] * o.x[1], o.x[2], o.x[3]] for o in obs]).reshape(
            -1, 3
        )
        self.slides = {
            i: j
            for i, j in self.profile.slides.items()
            if i in self.rows and j.glide is not None
        }
        self.pos = np.array([i in self.slides for i in self.rows], bool)

    def choose(self, d, selected):
        """An observed slide is also a join. Avoid voting it down twice."""
        step = d["step"]
        if (
            not d["joined"]
            or not self.slides
            or not 1 <= abs(step) <= 7
            or not 0.19 <= d["elapsed"] <= 1.95
        ):
            return
        x = [step, np.log2(d["elapsed"] / 0.42), np.sign(step * d["past"])]
        dist = np.sum(((self.x - x) / [1.05, 0.60, 1.40]) ** 2, axis=1)
        valid = (
            self.pos & (self.x[:, 0] * step > 0) & (abs(self.x[:, 0] - step) <= 1.15)
        )
        if not valid.any():
            return
        w = np.exp(-0.5 * dist)
        i = int(np.argmax(w * valid))
        share = float(w[valid].sum() / (0.45 + w.sum()))
        j = self.slides[self.rows[i]]
        # Keep negative examples in the denominator. Sparse positive votes
        # need a matching joint exemplar, or strong local consensus.
        matched = selected == j.row
        # For a matched joint exemplar compare its local support with
        # the take's base rate, so rare glides are not suppressed twice.
        required = min(0.32, max(0.10, 1.25 * len(self.slides) / len(self.rows)))
        if w[i] >= 0.32 and ((matched and share >= required) or share >= 0.48):
            return j, share

    def apply(self, p, g, ctl, key, amount, mode="on"):
        d = getattr(g, "decision82", None)
        if (
            not d
            or ctl[2] != FPS
            or amount <= 0
            or getattr(g, "local_kind", None) != "sustain"
            or getattr(g, "held_restrike", False)
        ):
            return ctl
        gain = float(min(1.0, amount))
        report = g.trajectory86 = {}
        t = g.tech81
        join = t.get("join")
        linked = d["joined"] and "break_row" not in g.profile83
        if linked and not hasattr(g, "tech_slide") and mode in ("on", "slide86"):
            result = self.choose(d, join[0] if join else None)
            if result:
                s, share = result
                last = getattr(p, "last86", None)
                if not (last and abs(p.last_on - last - d["elapsed"]) < 0.003):
                    h = render_slide(g, ctl, key, gain, s.glide)
                    y = ctl[0].copy()
                    n = min(len(y), len(s.glide.span) + round(0.044 * FPS))
                    mix = np.minimum(1.0, (n - 1 - np.arange(n)) / (0.044 * FPS)) * gain
                    y[:n] += mix * (h[0][:n] - y[:n])
                    ctl = (y, *ctl[1:])
                    report["slide"] = [int(s.row), s.glide.duration, share]
                    join = [int(s.row), s.depth, s.rise]
                    g.join81 = (s.depth, s.rise, gain)
                    p.previous_slide81 = (s.row, p.last_on)
        if hasattr(g, "tech_slide"):
            p.last86 = p.last_on
        if (
            linked
            and join
            and mode in ("on", "legato86")
            and join[0] in self.profile.joins
        ):
            edge = self.profile.joins[join[0]]
            if edge.depth <= 6 and abs(edge.step - d["step"]) <= 1.5:
                report["legato"] = [
                    int(edge.row),
                    float(edge.depth),
                    float(edge.rise),
                    gain,
                ]
        if mode in ("on", "wave86") and hasattr(g, "tech_vibrato"):
            row = int(g.tech_vibrato[0])
            if row in self.paths:
                signal, source, n = self.paths[row]
                # Preserve the causal decision for onset and any incoming slide.
                delay = t["wave"][3] if "wave" in t else max(0.09, source[0][1] / FPS)
                if hasattr(g, "tech_slide"):
                    delay = max(delay, g.tech_slide[1] + 0.05)
                start = round(delay * FPS)
                size = min(len(signal), len(ctl[0]) - start)
                if size >= 0.2 * FPS and ctl[2] == FPS:
                    y = ctl[0].copy()
                    seg = y[start : start + size]
                    hz = 440 * 2 ** ((key - 69) / 12)
                    target = hz * np.exp2(signal[:size] * gain / 1200)
                    wet = np.minimum(1.0, np.arange(size) / (0.067 * FPS))
                    # Return to the existing aligned loop before buffer wrap.
                    wet = np.minimum(
                        wet, np.clip((size - 1 - np.arange(size)) / (0.135 * FPS), 0, 1)
                    )
                    seg += wet * (target - seg)
                    ctl = (y, *ctl[1:])
                    report["wave"] = dict(
                        row=row, start=start, count=n, cycles=source[:15], gain=gain
                    )
        return ctl


@lru_cache(maxsize=4)
def window(sr):
    t = np.arange(round(0.100 * sr)) / sr
    return (
        np.sin(np.minimum(1, t / 0.016) * np.pi / 2)
        * np.sin(np.clip((0.1 - t) / 0.054, 0, 1) * np.pi / 2)
    ) ** 2


def connect(y, sr, action):
    """Compensate remaining incoming-voice loss before the 103 ms splice."""
    if sr < 12000 or len(y) < 0.155 * sr:
        return
    _, depth, rise, gain = action
    a = y[round(0.015 * sr) : round(0.055 * sr)]
    b = y[round(0.110 * sr) : round(0.150 * sr)]
    lo = float(a @ a) / len(a)
    hi = float(b @ b) / len(b)
    if min(lo, hi) < 1e-6:
        return
    shape = window(sr)
    peak = float(abs(y[: len(shape)]).max())
    db = min(2.8, 10 * np.log10(hi / lo) - depth, 20 * np.log10(0.87 / max(peak, 1e-7)))
    if db > 0:
        y[: len(shape)] *= np.exp2(shape * (db * gain / 6.0206))
