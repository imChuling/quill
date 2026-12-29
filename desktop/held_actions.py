"""Causal continuation of a captured action, independent of the receiving DDSP.

A note gets a schedule at key down. Key-up truncates that schedule. Only the
next attack settles the elapsed opportunity. This never schedules MIDI events.
"""

from dataclasses import dataclass
import math

import numpy as np
from scipy.ndimage import gaussian_filter1d

from desktop.boundary import ramp
from desktop.capture_response import TIME
from desktop.gesture_shape import TIME as EDGE
from neural.perform import FPS


@dataclass(frozen=True)
class Credit:
    stamp: float
    rate: float
    due: float
    balance: float
    slide: float
    last_wave: int

    def settle(self, elapsed):
        # Exposure begins after the attack. An interrupted turn costs no
        # credit until at least one oscillation could have been heard.
        if elapsed <= 0:
            return self.balance
        exposure = min(1.5, max(0.0, elapsed - 0.38) / 0.54)
        return min(
            0.75, max(-1.0, self.balance + self.rate * exposure - (elapsed >= self.due))
        )


@dataclass(frozen=True)
class Query:
    step: float
    pace: float
    touch: float
    elapsed: float
    balance: float
    slide: float
    last_wave: int


def query(player, key, velocity, now):
    history = getattr(player, "action_credit", None)
    stamp = player.last_on
    dt = now - stamp if stamp is not None else 0.42
    fresh = (
        stamp is None
        or dt <= 0
        or (player.last_off is not None and now - player.last_off >= 1.2)
    )
    balance, slide, wave = 0.0, 0.0, -1
    if not fresh and history is not None and history.stamp == stamp:
        age = dt if player.last_off is None else min(dt, player.last_off - stamp)
        balance = history.settle(age)
        slide = history.slide
        wave = history.last_wave if age >= history.due else -1
    return Query(
        0 if fresh else key - player.last_pitch,
        math.log2(max(0.06, 0.42 if fresh else dt) / 0.42),
        (velocity - 80.0) / 10.0,
        0.42 if fresh else dt,
        balance,
        slide,
        wave,
    )


def transition(bank, row, step):
    """Retain monotone progress, rejecting a jump, unvoiced gap or plateau."""
    ref = getattr(bank, "reference", None)
    if (
        ref is None
        or not 0.001 <= getattr(ref, "pitch_hop", 0) <= 0.012
        or getattr(ref, "hz", None) is None
        or len(ref.hz) < 3
    ):
        return None
    t = bank.meta[row]["t_on"] + EDGE
    hz = np.asarray(ref.hz).ravel()
    f = np.interp(t / ref.pitch_hop, np.arange(len(hz)), hz, left=np.nan, right=np.nan)
    if not 0.85 <= abs(step) <= 7:
        return None
    c = (69 + 12 * np.log2(np.maximum(f, 1.0) / 440.0) - bank.meta[row]["midi"]) / (
        -step
    )
    before = np.flatnonzero((EDGE <= 0.06) & (c >= 0.82) & (c <= 1.16))
    if not before.size:
        return None
    i = before[-1]
    after = np.flatnonzero((np.arange(len(c)) > i) & (abs(c) < 0.18))
    if not after.size:
        return None
    j = after[0]
    part = c[i : j + 1]
    if (
        not 0.045 <= EDGE[j] - EDGE[i] <= 0.17
        or not np.isfinite(part).all()
        or np.max(abs(np.diff(part))) > 0.30
        or np.sum(np.maximum(0.0, np.diff(part))) > 0.16
        or np.sum((part > 0.23) & (part < 0.77)) < 5
    ):
        return None
    curve = gaussian_filter1d(np.minimum.accumulate(part), 1.0)
    if curve[0] - curve[-1] < 0.5:
        return None
    return (curve - curve[-1]) / (curve[0] - curve[-1])


def _profile(p, row):
    """Envelope and rate development of the same donor wave in real time."""
    w = p.vocabulary.waves[row]
    tail = p.held_motion.tails[row]
    raw = np.asarray(p.fine_pitch.get(row, (p.motion[row][0] * 1200.0)), float)
    if len(raw) < 0.32 * FPS or not np.isfinite(raw).all():
        return None
    # Exclude the first and last turns if they cross a note edge.
    band = gaussian_filter1d(raw, 0.012 * FPS) - gaussian_filter1d(raw, 0.072 * FPS)
    radius = 0.48 * FPS / w.rate
    power = np.sqrt(gaussian_filter1d(band**2, radius))
    a, b = round(0.10 * FPS), len(power) - round(0.08 * FPS)
    scale = np.median(power[a:b])
    if not (2.0 <= scale <= 38 and 3.5 <= w.rate <= 9.0):
        return None
    depth = float(np.ptp(w.cycle) / 2)
    if not 6 <= depth <= 36:
        return None
    # The recorded motion is time-varying; retain its own rate changes.
    n = len(tail)
    k = np.arange(n)
    env = np.interp(k + a, np.arange(len(power)), power / scale).clip(0.64, 1.30)
    env += ramp((k - (b - a)) / (0.16 * FPS)) * (1 - env)
    curve = (env * tail).clip(-min(38.0, 1.4 * depth), min(38.0, 1.4 * depth))
    from desktop.fidelity import turns

    event = turns(raw)
    onset = (event.start if event is not None else len(w.entry)) / FPS
    return curve, w.rate, float(np.clip(onset, 0, 0.66))


class HeldActions:
    @classmethod
    def fit(cls, p):
        v = getattr(p, "vocabulary", None)
        if (
            not p.captured
            or not v
            or not v.rows
            or p.envelope != "sustain"
            or getattr(p, "held_motion", None) is None
            or getattr(p, "phrasing", None) is None
        ):
            return None
        return cls(p)

    def __init__(self, p):
        v = p.vocabulary
        self.rows = np.array(list(v.rows))
        self.cues = np.array(list(v.rows.values()))
        self.lengths = np.array([p.bank.meta[i]["dur"] for i in self.rows])
        self.waves = {}
        self.edges = {}
        self.curves = {}
        for j, row in enumerate(self.rows):
            if row in v.waves and row in p.held_motion.tails and row in p.motion:
                wave = _profile(p, row)
                if wave is not None:
                    self.waves[j] = wave
            gate = getattr(p.gates, "shapes", {}).get(row)
            if gate is not None and gate.kind == "glide" and gate.width >= 0.067:
                path = transition(p.bank, row, self.cues[j, 0])
                if path is not None:
                    self.edges[j] = path
            curve = p.phrasing.curves.get(row)
            if curve is not None:
                end = np.flatnonzero(np.isfinite(curve))
                if (
                    len(end)
                    and end[-1] >= 44
                    and np.isfinite(curve[14 : end[-1] + 1]).all()
                ):
                    self.curves[j] = gaussian_filter1d(curve[14 : end[-1] + 1], 2.8)
        self.risk = self.lengths >= 0.46
        self.positive = np.isin(self.rows, [self.rows[j] for j in self.waves])
        self.risk |= self.positive
        self.rate = float(self.positive.sum() / max(1, self.risk.sum()))
        self.age = float(np.clip(np.median(self.lengths), 0.32, 0.65))
        self.sites = np.array([r in getattr(p.gates, "shapes", {}) for r in self.rows])

    def weights(self, q):
        point = (q.step, q.pace, q.touch)
        z = (self.cues - point) / [2.4, 0.94, 4.0]
        return np.exp(-0.5 * np.sum(z * z, axis=1))

    def slide(self, q, weight, pitch, hz, strength):
        # Compare only connected, same-direction moves. Never turn an
        # explicit label, scoop or intervening ornament into a new glide.
        if not self.edges or not 1 <= abs(q.step) <= 7 or not 0.15 <= q.elapsed <= 1.8:
            return None
        pool = [
            j
            for j in self.edges
            if self.cues[j, 0] * q.step > 0
            and abs(abs(self.cues[j, 0]) - abs(q.step)) <= 1.25
        ]
        if not pool:
            return None
        k = max(pool, key=lambda i: weight[i])
        same = self.sites & (self.cues[:, 0] * q.step > 0)
        p = weight[pool].sum() / (0.9 + weight[same].sum())
        if weight[k] < 0.46 or p < 0.17 or p + q.slide < 0.36:
            return float(p), None
        path = self.edges[k]
        width = min(0.15, 0.42 * q.elapsed, float(EDGE[1] - EDGE[0]) * (len(path) - 1))
        n = min(len(hz), round(width * FPS) + 1)
        if n < 8:
            return float(p), None
        nominal = 440 * 2 ** ((pitch - 69) / 12)
        c = 1200 * np.log2(hz[:n] / nominal)
        target = (
            -100
            * q.step
            * np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(path)), path)
        )
        # Return to the receiver's residual intonation without a hard splice.
        u = np.arange(n) / (n - 1)
        target += ramp((u - 0.72) / 0.28) * c
        hz[:n] = nominal * np.exp2((c + strength * (target - c)) / 1200)
        return float(p), int(self.rows[k])

    def sustain(self, q, w, hz, pitch, strength):
        # Shrink the placement estimate toward the within-take rate of
        # qualified, not arbitrary short, notes. Never synthesize a new LFO.
        if not self.waves:
            return 0.0, None
        rate = float((w @ self.positive + 3 * self.rate) / (w @ self.risk + 3))
        j = max(
            self.waves,
            key=lambda i: (0.25 + w[i])
            * (0.64 if self.rows[i] == q.last_wave else 1.0),
        )
        if rate < 0.035 or q.balance + rate < 0 or (w[j] < 0.075 and rate < 0.065):
            return rate, None
        _, _, onset = self.waves[j]
        # Low opportunity recordings enter later. All samples before entry
        # still use the legacy pitch; the voice stops normally on key-up.
        delay = float(
            np.clip(
                0.23
                + 0.39 * self.age
                + 0.32 * onset
                - 0.22 * rate
                + 0.047 * abs(q.pace),
                0.32,
                0.66,
            )
        )
        return self.realize_turn(j, delay, rate, hz, pitch, strength)

    def realize_turn(self, j, delay, rate, hz, pitch, strength):
        wave, frequency, _ = self.waves[j]
        begin = round(delay * FPS)
        count = min(len(wave), len(hz) - begin)
        if count < FPS / frequency:
            return rate, None
        nominal = 440 * 2 ** ((pitch - 69) / 12)
        part = hz[begin : begin + count]
        original = 1200 * np.log2(part / nominal)
        center = gaussian_filter1d(original, 0.077 * FPS).clip(-9, 9)
        fade = strength * ramp(np.arange(count) / (0.11 * FPS))
        part[:] = nominal * np.exp2(
            (original + fade * ((center + wave[:count]).clip(-42, 42) - original))
            / 1200
        )
        return rate, (j, delay, frequency)

    def pressure(self, p, g, weights, prior, strength):
        if not self.curves or getattr(g, "fall_db_s", 0):
            return
        goal = g.boundary.goal
        if len(goal) < 0.48 * FPS:
            return
        # Use one actual envelope in unsupported tails. Do not flatten the
        # captured onset or override the user's key velocity.
        link = getattr(g, "linked", None) or {}
        chosen = link.get("unified_row", link.get("row", p.row))
        pool = list(self.curves)
        j = (
            prior
            if prior in self.curves
            else max(
                pool,
                key=lambda i: (weights[i] + 0.12)
                * min(1.0, len(self.curves[i]) / 85.0),
            )
        )
        picked = self.curves[j]
        start = 0.14
        end = start + 0.01 * (len(picked) - 1)
        measured = p.phrasing.curves.get(chosen)
        limit = 0.19
        if measured is not None:
            valid = np.flatnonzero(np.isfinite(measured))
            if len(valid):
                limit = max(limit, TIME[valid[-1]] - 0.055)
        if end - limit < 0.24:
            return
        i = max(round(limit * FPS), 1)
        n = min(len(goal), int(end * FPS))
        if n - i < 0.2 * FPS:
            return
        t = np.arange(i, n) / FPS
        ref = np.interp((t - start) * 100, np.arange(len(picked)), picked)
        drift = ref - ref[0] - (goal[i:n] - goal[i])
        delta = (
            2.5
            * np.tanh(drift / 2.5)
            * ramp((t - limit) / 0.13)
            * ramp((end - t) / 0.13)
        )
        delta = np.minimum(delta, 1.45 * ramp((goal[i:n] + 30) / 10))
        g.boundary.goal = goal.copy()
        g.boundary.goal[i:n] += strength * delta
        g.held_trace.update(
            pressure=int(self.rows[j]), db=float(np.max(abs(strength * delta)))
        )

    def apply(self, q, p, g, ctl, pitch, now, strength):
        if (
            not strength
            or ctl[2] != FPS
            or not np.isfinite(ctl[0]).all()
            or np.min(ctl[0], initial=1.0) <= 0
            or not hasattr(g, "boundary")
            or not len(ctl[0])
        ):
            return ctl
        strength = min(1.0, strength)
        w = self.weights(q)
        trace = g.held_trace = {}
        hz = ctl[0].copy()
        selected = getattr(g, "tech_vibrato", None)
        link = getattr(g, "linked", None) or {}
        slide = q.slide
        if hasattr(g, "tech_slide"):
            slide = -0.6
        elif (
            g.previous >= 0
            and g.previous == pitch - q.step
            and g.decision.slide is None
            and g.decision.scoop is None
            and not link.get("path_kind")
            and not link.get("withheld")
            and not link.get("voiced_slide")
        ):
            out = self.slide(q, w, pitch, hz, strength)
            if out:
                chance, row = out
                slide = max(-0.72, min(0.7, 0.85 * slide + chance - (row is not None)))
                if row is not None:
                    trace["slide"] = row
                    # No competing new valley trim over the same transition.
                    if hasattr(g, "portable"):
                        del g.portable
        due = float("inf")
        wave = -1
        prior = None
        if selected is not None:
            wave = int(selected[0])
            due = float(link.get("turn_begin", g.decision.delay)) + 1.0 / max(
                3.5, selected[1]
            )
            rate = self.rate
        else:
            rate, extra = self.sustain(q, w, hz, pitch, strength)
            if extra is not None:
                prior, start, hz_rate = extra
                due = start + 1.0 / hz_rate
                wave = int(self.rows[prior])
                trace.update(wave=wave, start=start, hz=hz_rate)
        p.action_credit = Credit(now, rate, due, q.balance, slide, wave)
        self.pressure(p, g, w, prior, strength)
        return (hz, *ctl[1:])
