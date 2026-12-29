"""Per-capture, causal policy over optional 0.81 gestures.

Exemplars are execution data. Presence AND absence train the decision.
Only relative intervals, elapsed time and preceding motion enter the
predictor. A release can truncate a planned vibrato, never select it.
"""

from dataclasses import dataclass
import math
import numpy as np

AGES = (0.36, 0.60, 0.90, 1.20)


def features(step, elapsed, previous):
    return (
        min(9.0, abs(step)),
        float(np.sign(step)),
        math.log2(max(0.075, elapsed) / 0.42),
        float(np.sign(previous) * np.sign(step)),
        min(7.0, abs(previous)),
    )


@dataclass(frozen=True)
class Observation:
    row: int
    x: tuple
    duration: float
    edge: bool
    join: bool
    slide: bool
    wave: bool
    delay: float


class Model:
    def __init__(self, observations):
        self.items = tuple(observations)
        self.X = np.asarray([o.x for o in self.items], float).reshape(-1, 5)
        self.ids = np.asarray([o.row for o in self.items], int)
        self.tasks = {}
        for task in ("join", "slide", *AGES):
            if isinstance(task, str):
                valid = [o.edge for o in self.items]
                y = [getattr(o, task) for o in self.items]
            else:
                # At age t, only longer notes were exposed. Model a wave
                # already supported at t, not all vibratos anywhere later.
                valid = [o.duration >= task for o in self.items]
                y = [o.wave and o.delay <= task for o in self.items]
            ii = np.flatnonzero(valid)
            labels = np.asarray(y, float)[ii]
            self.tasks[task] = ii, labels, float(labels.mean()) if len(ii) else 0.0

    @classmethod
    def fit(cls, player, bank):
        obs = []
        if bank is None or not (bank.held or bank.n):
            return cls(obs)
        order = player.phrase.order[:512]
        meta = player.bank.meta
        previous = 0.0
        for j, i in enumerate(order):
            a, b = meta[i], meta[order[max(0, j - 1)]]
            dt = a["t_on"] - b["t_on"]
            step = a["midi"] - b["midi"]
            gap = dt - b["dur"]
            if i in player.phrase.quiet or i in player.phrase.lead_in:
                previous = 0.0
                continue
            if not j or gap >= 1.2:
                step, dt, previous = 0.0, 0.42, 0.0
            edge = bool(
                j
                and i in player.phrase.edges
                and -0.08 <= gap <= 0.026
                and 0.65 <= abs(step) <= 12
                and min(a["dur"], b["dur"]) >= 0.14
            )
            v = bank.waves.get(i)
            obs.append(
                Observation(
                    i,
                    features(step, dt, previous),
                    a["dur"],
                    edge,
                    i in bank.joins,
                    i in bank.slides,
                    v is not None,
                    v[1] if v else 0.0,
                )
            )
            previous = step
        return cls(obs)

    def kernel(self, x):
        # Context similarity with separate signed interval and size terms.
        z = (self.X - x) / (1.38, 1.05, 0.79, 1.72, 4.2)
        return np.exp(-0.5 * np.einsum("ij,ij->i", z, z))

    def predict(self, task, weights, mode="on"):
        idx, y, prior = self.tasks[task]
        if not len(idx):
            return 0.0, 0.0, None
        w = weights[idx]
        if mode == "rotate":
            w = np.roll(w, max(1, len(w) // 2))
        support = float(w.sum())
        prob = (float(w @ y) + 2.0 * prior) / (support + 2.0)
        if mode == "prior":
            prob = prior
        # Keep execution conditioned on the true incoming interval even
        # in the controls. Only the estimates above are intervened on.
        winner = int(self.ids[idx[np.argmax(weights[idx] * y)]]) if y.any() else None
        return prob, support, winner

    def plan(self, bank, q, joined, previous, mode):
        x = features(q.step, q.elapsed, previous)
        w = self.kernel(x)
        trace = dict(
            step=float(q.step),
            elapsed=float(q.elapsed),
            past=float(previous),
            joined=bool(joined),
            mode=mode,
        )
        j = s = wave = None
        if joined and 0 < abs(q.step) <= 12:
            pj, n, ij = self.predict("join", w, mode)
            ps, _, _ = self.predict("slide", w, mode)
            trace.update(join=pj, slide=ps, support=n)
            if (
                ij is not None
                and n >= 0.60
                and pj >= 0.30
                and w[self.ids == ij][0] >= 0.11
            ):
                j = bank.joins[ij]
                # A slide also counts as a join. Preserve the sign of the
                # incoming interval. Never force a donor's absolute pitch.
                if ps >= 0.225 and 1 <= abs(q.step) <= 7 and 0.19 <= q.elapsed <= 1.95:
                    options = [
                        (weight, int(i))
                        for weight, i in zip(w, self.ids)
                        if i in bank.slides
                        and bank.slides[i].step * q.step > 0
                        and abs(bank.slides[i].step - q.step) <= 1.18
                    ]
                    if options and max(options)[0] >= 0.14:
                        s = j = bank.slides[max(options)[1]]
        trace["ages"] = []
        for age in AGES:
            p, n, i = self.predict(age, w, mode)
            idx, y, prior = self.tasks[age]
            trace["ages"].append([age, p, n])
            if (
                wave is None
                and i is not None
                and len(idx) >= 3
                and y.sum() >= 2
                and p >= 0.46
                and (n >= 0.40 or prior >= 0.65)
            ):
                sample, delay, confidence = bank.waves[i]
                # Crossfade only once the corresponding exposure occurs.
                wave = (sample, max(delay, age), confidence)
                trace["start"] = wave[1]
        return j, s, wave, trace
