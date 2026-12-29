"""One causal schedule for slide, arrival and sustained motion on Native Solo.

All statistics are fitted from a single B inventory. State lives on the
keyboard player, never on a shared bank, and never needs the next key.
"""

from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from neural.perform import FPS


@dataclass(frozen=True)
class Bucket:
    same: np.ndarray
    candidates: np.ndarray
    prior: float


class Sequence:
    def __init__(self, e):
        self.e = e
        self.buckets = {}
        self.bloom = {}
        # Shrink counts for a signed interval towards its unsigned family,
        # then towards the observed prevalence in this recording.
        n = int(e.edge.sum())
        base = float((e.glide.sum() + 0.5) / (n + 2))
        sizes = np.rint(abs(e.steps)).astype(int)
        self.follow = np.zeros(len(e.ids), bool)
        for i in range(1, len(e.ids)):
            if e.ids[i - 1] + 1 == e.ids[i] and e.edge[i]:
                self.follow[i] = e.glide[i - 1]
        for step in range(-7, 8):
            if not step:
                continue
            group = (sizes == abs(step)) & e.edge
            exact = group & (e.steps * step > 0)
            den = int(group.sum())
            rate = (e.glide[group].sum() + 2 * base) / (den + 2)
            prior = (e.glide[exact].sum() + 3 * rate) / (exact.sum() + 3)
            candidates = np.flatnonzero(
                e.glide & (e.steps * step > 0) & (abs(e.steps - step) <= 0.85)
            )
            if candidates.size:
                self.buckets[step] = Bucket(
                    np.flatnonzero(exact), candidates, float(prior)
                )
        self.at_risk = np.flatnonzero(e.dur >= 0.40)
        self.periodic = np.flatnonzero((e.dur >= 0.40) & (e.delay < 4))
        self.prevalence = len(self.periodic) / max(1, len(self.at_risk))
        for i, seq in e.chains.items():
            # The first fluctuation settles into the rest of the take.
            depth = np.array([c.depth for c in seq])
            ratio = float(depth[0] / max(1.0, np.median(depth)))
            seconds = np.clip(
                len(seq[0].values) / FPS * (1.24 - 0.62 * ratio), 0.066, 0.235
            )
            self.bloom[i] = float(seconds)

    def slide(self, d, w, previous):
        step = round(d["step"])
        b = self.buckets.get(step)
        if not b or not d["joined"] or not 0.14 <= d["elapsed"] <= 2.0:
            return None
        e = self.e
        idx = b.candidates
        match = w[idx]
        repeated = previous is not None
        if repeated:
            # Only a distinct observed successor can authorize a double slide.
            match = match * self.follow[idx] * (e.ids[idx] == previous + 1)
        j = int(np.argmax(match))
        k = int(idx[j])
        support = float(match[j])
        if support < 0.30:
            return None
        local = w[b.same]
        rate = float((local @ e.glide[b.same] + 1.8 * b.prior) / (local.sum() + 1.8))
        event = e.slides[e.ids[k]]
        score = 0.65 * rate + 0.35 * b.prior
        # Isolated fast transitions need closer timing and stronger evidence.
        threshold = 0.33 + 0.065 * repeated + 0.055 * (event.glide.duration < 0.08)
        close = support >= 0.81 and b.prior >= 0.18 and event.glide.duration >= 0.08
        if (score < threshold and not (close and not repeated)) or (
            repeated and not self.follow[k]
        ):
            return None
        return event, score

    def plan(self, p, g, join, slide, wave, mode):
        e = self.e
        d = g.decision82
        if not len(e.ids) or getattr(g, "held_restrike", False) or mode == "off":
            return join, slide, wave
        trace = g.sequence88 = {"mode": mode}
        w = e.weights(d)
        prev = getattr(p, "previous_slide81", None)
        prior = (
            prev[0]
            if prev and abs(p.last_on - d["elapsed"] - prev[1]) < 0.003
            else None
        )
        if mode in ("on", "links88") and not hasattr(g, "tech_slide"):
            chosen = self.slide(d, w, prior) if "break_row" not in g.profile83 else None
            if chosen:
                slide, prob = chosen
                join = slide
                trace.update(
                    link=[int(slide.row), float(prob)], consecutive=prior is not None
                )
            else:
                if slide:
                    trace["veto"] = int(slide.row)
                slide = None
        if mode in ("on", "clock88") and wave and not hasattr(g, "tech_vibrato"):
            exemplar, delay, conf = wave
            i = exemplar.row
            if len(self.at_risk) >= 3 and i in self.bloom:
                # A planned gesture is audible only while the key stays down.
                # Age is a scheduled waiting time, not the future MIDI duration.
                prob = (w[self.periodic].sum() + 2 * self.prevalence) / (
                    w[self.at_risk].sum() + 2
                )
                # The previous planner waits for a discrete observation bin.
                # Remove part of that quantization only with local support.
                strength = float(np.clip((prob - 0.48) / 0.24, 0.0, 1.0))
                lead = 0.36 - 0.265 * strength
                start = max(lead, e.starts[i], float(delay) - 0.10 * strength)
                if slide:
                    start = max(start, slide.glide.duration + 0.062)
                if join and join.row in e.waves and join.row != i:
                    # Prefer an actually observed compound action if both
                    # the incoming edge and sustain were captured together.
                    j = join.row
                    if (
                        abs(e.starts[j] - delay) < 0.15
                        and abs(join.step - d["step"]) < 0.8
                    ):
                        exemplar = e.waves[j]
                        i = j
                        start = max(start, e.starts[j])
                trace.update(hold=[int(i), start, float(prob)], bloom=self.bloom[i])
                wave = (exemplar, start, conf)
        return join, slide, wave

    def finish(self, g, controls):
        """Smooth the beginning of the already selected raw cycles once."""
        trace = getattr(g, "sequence88", {})
        wave = getattr(g, "trajectory86", {}).get("wave")
        if not wave or "bloom" not in trace or controls[2] != FPS:
            return controls
        begin = wave["start"]
        count = min(round(trace["bloom"] * FPS), len(controls[0]) - begin)
        if count < 3:
            return controls
        # Blend into the measured movement with zero derivative at both ends.
        u = entry(count)
        y = controls[0].copy()
        v = y[begin : begin + count]
        v += u * (v[0] - v)
        return (y, *controls[1:])


@lru_cache(maxsize=64)
def entry(count):
    x = np.linspace(0, 1, count)
    return (1 - x * x * (3 - 2 * x)) * 0.45
