"""Causal selection of a whole recorded energy gesture, before DDSP.
The original Effort renderer owns all control limits, fades and FM protection.
"""

import json
import numpy as np
from desktop.effort68 import Effort, features, logistic

HORIZONS = np.array([0.28, 0.44, 0.66])


def design(cues):
    return np.c_[np.ones(len(cues)), features(cues)]


def fit_policy(rows):
    """Regularized binary prediction on fully observable horizons only."""
    x = design([r["cue"] for r in rows])
    end = np.array([r["end"] for r in rows])
    onset = np.array([r["entry"] if r["entry"] is not None else np.inf for r in rows])
    bank = []
    for horizon in HORIZONS:
        ok = end >= horizon
        y = (onset[ok] <= horizon).astype(float)
        a = x[ok]
        prior = np.log((y.sum() + 1) / (len(y) - y.sum() + 1))
        b = np.r_[prior, np.zeros(6)]
        reg = np.diag([0.05, 9, 9, 9, 9, 9, 9])
        for _ in range(7):
            p = logistic(a @ b)
            b += np.linalg.solve(
                (a.T * (p * (1 - p))) @ a + reg, a.T @ (y - p) - reg @ b
            )
        bank.append(np.r_[b, prior])
    return np.array(bank)


def read_policy():
    from neural import neural_take

    f = neural_take.USER_STYLES_DIR.parent / "choice69.json"
    try:
        if f.is_file() and f.stat().st_size < 4096:
            data = json.loads(f.read_text())
            w = np.asarray(data["weights"], float)
            if (
                data["schema"] == "choice69-a"
                and w.shape == (3, 8)
                and np.all(np.abs(w) < 12)
            ):
                return w
    except (OSError, ValueError, TypeError, KeyError, RecursionError, OverflowError):
        pass
    return None


def stable(meta, ref, c):
    """Veto sustained displacement to a different note or internal voicing gap.
    Test a robust moving pitch centre, not peak FM depth. Never edit the take.
    """
    hop = getattr(ref, "pitch_hop", 0)
    hz = getattr(ref, "hz", None)
    if hz is None or not 0.001 <= hop <= 0.025:
        return True
    t = meta["t_on"] + np.arange(0.085, c.end, 0.01)
    i = np.rint(t / hop).astype(int)
    if not len(i) or i[0] < 0 or i[-1] >= len(hz):
        return False
    h = np.asarray(hz)[i]
    voiced = np.isfinite(h) & (h > 35)
    if np.mean(voiced) < 0.76:
        return False
    x = 6900 + 1200 * np.log2(np.where(voiced, h, 440) / 440)
    away = (abs(x - 100 * meta["midi"]) > 72) & voiced
    side = np.sign(x - 100 * meta["midi"]) * away
    if len(x) >= 16:
        win = np.ones(16)
        if np.max(np.abs(np.convolve(side, win, "valid"))) >= 14:
            return False
        if np.min(np.convolve(voiced, win, "valid")) < 4:
            return False
    return True


class Choice(Effort):
    """Shared occurrence evidence and take-specific complete curve candidates."""

    def __init__(self, base, beta, accepted=None):
        self.items = base.items
        self.targets = base.targets
        self.spectral = True
        self.conditional = True
        self.memory = True
        self.beta = beta
        self.reset()
        valid = [
            j for j, i in enumerate(base.rows) if accepted is None or i in accepted
        ]
        self.rows = [base.rows[j] for j in valid]
        self.cues = base.timing.cues[valid]
        self.end = np.array([self.items[i].end for i in self.rows])
        self.entry = np.array([self.items[i].entry for i in self.rows])
        self.hit = self.entry[:, None] <= HORIZONS
        self.seen = self.end[:, None] >= HORIZONS
        self.active = np.flatnonzero(self.entry <= 5)
        self.labels = self.hit[self.active].astype(float)
        self.duration = np.minimum(self.end[self.active] / 1.2, 1)
        self.offset = np.zeros(3)
        if beta is not None and len(valid):
            pred = logistic(design(self.cues) @ beta[:, :7].T)
            self.offset = ((self.hit - pred) * self.seen).sum(0) / (
                8 + 0.25 * self.seen.sum(0)
            )

    def reset(self):
        self.recent = []
        self.pending = None

    def score(self, cue):
        z = (self.cues - cue) / [2.4, 1.12]
        d = np.sum(z * z, 1)
        near = np.exp(-0.5 * d)
        if self.beta is not None:
            b = self.beta
            logit = b[:, 0] + b[:, 1:7] @ features(cue)
            # Relative evidence for onset at each age, corrected for prevalence.
            evidence = logit - b[:, 7] + self.offset
            prob = logistic(logit + self.offset)
        else:
            prob = (near @ self.hit + 1) / (near @ (self.seen | self.hit) + 2)
            population = (self.hit.sum(0) + 1) / ((self.seen | self.hit).sum(0) + 2)
            evidence = 4 * (prob - population)
        return near, prob, evidence

    def select(self, q):
        if not len(self.active):
            return
        near, prob, evidence = self.score((q.step, q.pace))
        if not self.conditional:
            evidence = np.zeros(3)
        # Choose one possible trajectory jointly over all horizons. An event
        # beyond the last one can be a good realization of a late entry.
        affinity = near[self.active]
        scores = self.labels @ evidence + 0.38 * affinity + 0.28 * self.duration
        if self.memory:
            for k, penalty in zip(self.recent, (0.47, 0.18)):
                scores[k] -= penalty
        k = int(scores.argmax())
        j = self.active[k]
        # A straight tone is a legitimate decision. Do not transfer a
        # short fragment only because no well-supported example exists.
        if scores[k] < 0 or (self.end[j] < 0.40 and affinity[k] < 0.16):
            return
        h = min(2, int(np.searchsorted(HORIZONS, self.entry[j])))
        self.pending = (k, self.entry[j])
        return self.rows[j], float(prob[h])

    def settle(self, elapsed):
        if self.pending is not None:
            k, delay = self.pending
            if elapsed >= delay + 0.10:
                self.recent = ([k] + [x for x in self.recent if x != k])[:2]
        self.pending = None

    def apply(self, q, g, amount):
        super().apply(q, g, amount)
        if getattr(g, "effort_report", None) is None:
            self.pending = None


def build(base, bank):
    keep = {i for i in base.rows if stable(bank.meta[i], bank.reference, base.items[i])}
    return Choice(base, read_policy(), keep)
