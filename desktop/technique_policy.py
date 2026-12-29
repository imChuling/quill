"""Conditional technique use for one captured behavior. Native Solo only.

No query pitch, future note length, waveform or receiving instrument in the fit.
Templates stay in the original Behavior. The policy only keeps row indices.
"""

from dataclasses import dataclass
import numpy as np
from desktop.behavior_model import context


def cue(step, elapsed, before=None):
    x = context(step, elapsed, 0.0)[:4]
    prior = np.zeros(4) if before is None else before[:4]
    return np.r_[x, prior]


class Conditional:
    """Kernel regression with finite-sample shrinkage to the take frequency.

    Columns represent measured vibrato, portamento and shallow joins.
    Fit the sustained probability separately from short notes: by the
    time it is audible the key has already been down for that long.
    """

    scale = np.array([0.74, 0.55, 1.0, 0.65, 1.4, 1.2, 2.0, 1.25])

    def __init__(self, x, labels, holds):
        self.x = np.asarray(x, float) / self.scale
        self.labels = np.asarray(labels, float)
        self.risk = np.ones_like(self.labels)
        self.risk[:, 0] = np.asarray(holds) >= 0.32
        self.pos = self.labels * self.risk
        self.rate = self.pos.sum(0) / self.risk.sum(0).clip(1)
        # Less local evidence when an interval extrapolates far outside the take.
        self.prior = np.full(3, 2.0)

    def predict(self, x):
        sq = ((self.x - np.asarray(x) / self.scale) ** 2).sum(1)
        weights = np.exp(-0.5 * sq)
        local = weights @ self.risk
        prob = (weights @ self.pos + self.prior * self.rate) / (local + self.prior)
        return prob, weights, local


@dataclass(frozen=True)
class Decision:
    probability: tuple
    wave: int | None
    slide: int | None
    join: int | None
    depth: float
    travel: float
    dip: float
    delay: float
    manual: bool
    scoop: int | None = None
    excitation: str | None = None
    linked_row: int | None = None
    unified: bool = False
    automatic_strike: bool = False


class Policy:
    @classmethod
    def fit(cls, player):
        model = player.model
        if model is None:
            return None
        t = player.techniques
        before = model.before
        x = np.array(
            [
                np.r_[c[:4], model.cues[b, :4] if b >= 0 else np.zeros(4)]
                for c, b in zip(model.cues, before)
            ]
        )
        rows = model.rows
        labels = [[i in t.waves, i in t.slides, i in t.joins] for i in rows]
        durations = [player.bank.meta[i]["dur"] for i in rows]
        return cls(x, labels, durations, rows, t)

    def __init__(self, x, labels, holds, rows, t):
        self.fit_model = Conditional(x, labels, holds)
        self.rows = np.asarray(rows)
        self.t = t
        self.values = np.zeros((len(rows), 3))
        for j, r in enumerate(rows):
            if r in t.waves:
                self.values[j, 0] = np.ptp(t.waves[r].cycle) / 2
            if r in t.slides:
                self.values[j, 1] = t.slides[r].duration
            if r in t.joins:
                self.values[j, 2] = t.joins[r][0]
        self.pools = [np.flatnonzero(c) for c in self.fit_model.pos.T]
        self.mean = np.array(
            [
                self.values[idx, k].mean() if len(idx) else 0.0
                for k, idx in enumerate(self.pools)
            ]
        )

    def decide(self, x, joined, step, elapsed, wheel, balance=0.0, placement=None):
        m = self.fit_model
        p, w, _ = m.predict(x)
        # Diffuse probability rounding error across eligible opportunities.
        # Otherwise every note is selected for a common gesture, and rare
        # techniques disappear. A strong context can override the balance.
        score = p + 2.0 * (p - m.rate) + balance
        use = (score >= 0.50) & (p > 0.35 * m.rate)
        manual = wheel is not None and (wheel <= 0.15 or wheel >= 0.5)
        if manual:
            use[0] = wheel >= 0.5
        use[1] &= joined and 1 <= abs(step) <= 9 and elapsed >= 0.15
        use[2] &= joined
        choices = [None] * 3
        amount = self.mean.copy()
        for k, idx in enumerate(self.pools):
            if not use[k] or not len(idx):
                continue
            weights = w[idx]
            j = idx[np.argmax(weights)]
            choices[k] = int(self.rows[j])
            amount[k] = (weights @ self.values[idx, k] + 0.8 * self.mean[k]) / (
                weights.sum() + 0.8
            )
            amount[k] = 0.55 * self.values[j, k] + 0.45 * amount[k]
        if placement is not None:
            p[1], choices[1] = placement.select(
                x, w, self.rows, self.t.slides, joined, elapsed, step, balance[1]
            )
            if choices[1] is not None:
                amount[1] = self.t.slides[choices[1]].duration
        # Manual vibrato can use even a phrase-initial note.
        if manual and wheel >= 0.5 and choices[0] is None and self.t.waves:
            choices[0] = int(next(iter(self.t.waves)))
            amount[0] = np.ptp(self.t.waves[choices[0]].cycle) / 2
        if manual and choices[0] is not None:
            amount[0] *= np.interp(wheel, [0.5, 1.0], [1.0, 1.28])
        delay = 0.0 if manual else float(0.32 - 0.14 * p[0])
        return Decision(
            tuple(map(float, p)), *choices, *map(float, amount), delay, manual
        )


def interpret(bridge, key, prev, art, now):
    """Called before advancing the behavior cursor, on automatic keys only."""
    from desktop.techniques import active

    p = bridge._live_player
    if (
        art == "strum"
        or not active(bridge, bridge._trained, p)
        or getattr(p, "policy", None) is None
    ):
        return None
    fresh = p.last_on is None or (p.last_off is not None and now - p.last_off >= 1.2)
    dt = 0.42 if fresh else max(0.01, now - p.last_on)
    step = 0 if fresh else key - p.last_pitch
    prior = None if fresh else p.policy_cue
    x = cue(step, dt, prior)
    if (
        not fresh
        and prev < 0
        and p.last_off is not None
        and 0 <= now - p.last_off <= 0.035
    ):
        prev = p.last_pitch
        art = "legato"
    connected = (
        not fresh
        and prev >= 0
        and prev == p.last_pitch
        and prev != key
        and art in ("legato", "slide")
    )
    wheel = getattr(bridge, "_live_vib", None)
    # Charge a sustained opportunity only after that much time has
    # actually elapsed. An early key-up never counts as missed vibrato.
    if fresh:
        p.tech_balance = np.zeros(3)
        p.tech_deferred = 0.0
    else:
        held = dt if p.last_off is None else p.last_off - p.last_on
        if held >= 0.32:
            p.tech_balance[0] += p.tech_deferred
    p.tech_balance = np.clip(0.965 * p.tech_balance, -0.58, 0.58)
    placement = p.slide_map if bridge._technique_mode == "perform" else None
    inflect = (
        getattr(p, "inflections", None) if bridge._technique_mode == "inflect" or bridge._technique_mode.startswith("label_") else None
    )
    if inflect is not None:
        placement = inflect.placement
    if placement is not None:
        p.tech_balance[1] = min(0.0, p.tech_balance[1]) * np.exp(-dt / 0.26)
    d = p.policy.decide(x, connected, step, dt, wheel, p.tech_balance, placement)
    if inflect is not None:
        d = inflect.plan(p, d, x, step, dt, fresh)
    prob = d.probability
    p.tech_deferred = 0.0 if d.manual else prob[0] - float(d.wave is not None)
    if connected:
        if placement is not None:
            if d.slide is not None:
                p.tech_balance[1] = -0.58
        elif 1 <= abs(step) <= 9 and dt >= 0.15:
            p.tech_balance[1] += prob[1] - float(d.slide is not None)
        p.tech_balance[2] += prob[2] - float(d.join is not None)
    return d, x, prev if connected else -1


def realize(player, g, ctl, key, strength, d, inflections=None):
    """Realize the decision through the same 0.30 synthesis controls."""
    from desktop.techniques import Connected, render_slide, render_wave

    t = player.techniques
    g.decision = d
    if d.join is not None:
        _, rise = t.joins[d.join]
        g.separation = Connected(d.dip, rise, min(1.0, strength))
        g.separation.plan(g, ctl[2])
        g.tech_join = (d.join, d.dip, rise)
    if d.slide is not None:
        slides = inflections.slides if inflections is not None else t.slides
        ctl = render_slide(g, ctl, key, strength, slides[d.slide], d.travel)
    if inflections is not None:
        ctl = inflections.apply(g, d, ctl, key, strength)
    if d.wave is not None:
        wave = t.waves[d.wave]
        gain = min(strength, 1.5) * d.depth / max(0.1, np.ptp(wave.cycle) / 2)
        ctl = render_wave(g, ctl, key, wave, gain, d.delay, preserve=True)
    return ctl
