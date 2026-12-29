"""Continuous entry contours learned from one B. Nothing here reads T, the
duration of a new MIDI key, or synchronized future messages.
"""

from dataclasses import dataclass, replace
from math import log2

import numpy as np

MODE = "label_contour56"
AGES = np.array([0.025, 0.05, 0.075, 0.10, 0.125, 0.15])
OFFSETS = np.arange(-3, 4) * 0.005
QUERY = AGES[:, None] + OFFSETS


def evidence_time(player, now):
    """Shrink the interval feature in log time, never the actual event.

    The existing behavior model measures tempo relative to 420 ms. Retain
    a nonzero slope across the whole range. Taper at the extremes and do
    not project detached notes, releases or very long gaps.
    """
    old = getattr(player, "last_on", None)
    if old is None or getattr(player, "last_off", None) is not None:
        return now
    dt = now - old
    if dt <= 0.06 or dt >= 2.6:
        return now
    weight = min(1.0, (dt - 0.06) / 0.1, (2.6 - dt) / 1.4)
    return now + weight * (0.42 * (dt / 0.42) ** 0.32 - dt)


def cue(step, dt, previous):
    sign = 1.0 if step > 0 else -1.0
    leap = min(1.0, (abs(step) - 1.0) / 5)
    pace = max(-1.5, min(1.5, log2(dt / 0.42)))
    turn = 0 if previous == 0 else (1 if previous * step < 0 else -1)
    return np.array([sign, sign * leap, sign * pace, sign * turn, leap, pace, turn], float)


@dataclass(frozen=True)
class Entry:
    x: np.ndarray
    y: np.ndarray
    at: float
    key: float


def observe(bank):
    ref = getattr(bank, "reference", None)
    hop = getattr(ref, "pitch_hop", None)
    if hop is None or not 0.001 <= hop <= 0.012 or getattr(ref, "hz", None) is None:
        return []
    f = np.asarray(ref.hz, dtype=float)
    if f.ndim != 1 or len(f) < 20:
        return []
    notes = sorted(bank.meta, key=lambda r: r["t_on"])
    rows = []
    previous = 0
    for i in range(1, len(notes)):
        a, b = notes[i - 1 : i + 1]
        start = float(b["t_on"])
        dt = start - a["t_on"]
        key = float(b["midi"])
        delta = key - a["midi"]
        if not (
            np.isfinite([delta, dt, start, key, a["dur"], b["dur"]]).all()
            and 0.115 <= dt <= 2
            and dt - a["dur"] <= 0.060
            and 0.6 <= abs(delta) <= 12.4
        ):
            previous = 0
            continue
        step = int(round(delta))
        x = cue(step, dt, previous)
        previous = step
        if (
            start < 0
            or b["dur"] < 0.18
            or (i + 1 < len(notes) and notes[i + 1]["t_on"] < start + 0.18)
        ):
            continue
        idx = (start + QUERY) / hop
        if idx.max() >= len(f) - 1:
            continue
        k = idx.astype(int)
        freq = f[k] + (f[k + 1] - f[k]) * (idx - k)
        valid = (freq > 35) & np.isfinite(freq)
        if min(valid.sum(1)) < 5:
            continue
        c = 1200 * np.log2(np.where(valid, freq, np.nan) / 440) + 100 * (69 - key)
        y = np.nanmedian(c, axis=1)
        # Very large traversals and gross mistracking belong outside
        # this small residual model. Keep the existing slide path.
        if max(abs(y)) > 185 or abs(np.median(y[-3:])) > 80:
            continue
        rows.append(Entry(x, np.clip(y, -65, 65), start, key))
    return rows


@dataclass(frozen=True)
class Settling:
    mean: np.ndarray
    center: np.ndarray
    weights: np.ndarray
    support: tuple
    count: int
    mix: tuple = (1.0, 1.0)

    @classmethod
    def learn(cls, rows, *, calibrated=True):
        if len(rows) < 6:
            return None
        x = np.stack([r.x for r in rows])
        y = np.stack([r.y for r in rows])
        p = np.array([r.key for r in rows])
        # Partial out the training register only. This predictor never uses
        # the register of a new melody. Robustly limit isolated pitch jumps.
        p = (p - p.mean()) / max(2.0, np.std(p))
        z = np.column_stack([x - x.mean(0), y - y.mean(0)])
        z -= p[:, None] * ((p @ z) / (p @ p + 3.0))
        u, v = np.split(z, [x.shape[1]], axis=1)

        def solve(w):
            h = u.T * w
            return np.linalg.solve(h @ u + np.diag([3.0, 8.0, 7.0, 9.0, 9.0, 8.0, 9.0]), h @ v)

        weight = solve(1.0)
        scale = np.mean(abs(v - u @ weight), axis=1)
        weight = solve(np.minimum(1.0, 22.0 / np.maximum(scale, 0.01)))
        support = tuple(int((x[:, 0] == s).sum()) for s in (-1, 1))
        full = cls(y.mean(0), x.mean(0), weight, support, len(rows))
        if not calibrated:
            return full
        # Compare a direction-only fit with a full context fit on separate
        # contiguous blocks of the conditioning recording. A zero curve
        # leaves the existing controls unchanged. Do not fit on target MIDI.
        if len(rows) < 9 or min(support) < 2:
            return cls(y.mean(0), x.mean(0), weight, support, len(rows), (0.0, 0.0))

        def simple(part):
            return cls.learn(
                [replace(r, x=np.r_[r.x[0], np.zeros(6)]) for r in part], calibrated=False
            )

        base = simple(rows)
        options = [(0.0, 0.0), (0.5, 0.0), (1.0, 0.0), (0.5, 0.5), (1.0, 0.5), (1.0, 1.0)]
        errors = np.zeros(len(options))
        for ids in np.array_split(np.arange(len(rows)), 3):
            left = rows[: ids[0]] + rows[ids[-1] + 1 :]
            reduced = simple(left)
            complete = cls.learn(left, calibrated=False)

            def relative(m, ids=ids):
                a = np.stack([m.predict(x[i]) for i in ids])
                return a - a[:, -2:].mean(1, keepdims=True)

            small, large = relative(reduced), relative(complete)
            truth = y[ids] - y[ids, -2:].mean(1, keepdims=True)
            for i, (gain, rich) in enumerate(options):
                est = gain * (small + rich * (large - small))
                errors[i] += np.abs(truth - est).mean(axis=1).sum()
        loss = errors / len(rows) + np.array([0.0, 0.10, 0.20, 0.35, 0.45, 0.60])
        gain, rich = options[int(np.argmin(loss))]
        return cls(
            y.mean(0) * gain,
            x.mean(0),
            gain * (base.weights + rich * (weight - base.weights)),
            support,
            len(rows),
            (gain, rich),
        )

    def predict(self, x, n=None):
        n = len(self.center) if n is None else n
        return np.clip(self.mean + (x - self.center)[:n] @ self.weights[:n], -65, 65)


def apply(player, g, ctl, key, strength, decision):
    history = player.key_history
    prior = getattr(player, "entry_history", None)
    player.entry_history = None
    model = getattr(player, "settling", None)
    if model is None or history is None or strength <= 0 or model.mix[0] == 0:
        return ctl
    step = key - history[1]
    dt = g.now - history[2]
    if not (
        0.115 <= dt <= 2.0 and 1 <= abs(step) <= 12 and getattr(g, "previous", -1) == history[1]
    ):
        return ctl
    before = prior[1] if prior and prior[0] == history[2] else 0
    player.entry_history = (g.now, step)
    if (
        getattr(g, "local_kind", None) != "sustain"
        or getattr(g, "fall_db_s", 0.0)
        or decision.slide is not None
        or getattr(decision, "scoop", None) is not None
        or getattr(g, "tech_slide", None) is not None
        or getattr(g, "fast_approach", None) is not None
        or getattr(decision, "manual", False)
    ):
        return ctl
    f, _, fps = ctl[:3]
    if not 100 <= fps <= 1000 or len(f) < 0.18 * fps:
        return ctl
    n = int(0.17 * fps)
    a = f[:n]
    if not np.isfinite(a).all() or min(a) <= 0:
        return ctl
    midi = 440 * 2 ** ((key - 69) / 12)
    c = 1200 * np.log2(a / midi)
    if max(abs(c)) > 80:
        return ctl
    x = cue(step, dt, before)
    prediction = model.predict(x)
    # Do not transplant recording tuning. Preserve underlying fine movement.
    rel = prediction - prediction[-2:].mean()
    t = np.arange(n) / fps
    shape = np.interp(t, AGES, rel)
    evidence = min(1.0, model.support[int(step > 0)] / 5.0)
    fade = np.minimum(1.0, t / 0.024) * np.clip((0.165 - t) / 0.063, 0, 1)
    change = fade * evidence * min(1.0, strength) * 19 * np.tanh(shape / 30.0)
    if np.max(abs(change)) < 0.2:
        return ctl
    hz = f.copy()
    hz[:n] *= np.exp2(change / 1200.0)
    g.linked = dict(
        getattr(g, "linked", None) or {},
        entry_cents=rel.round(3).tolist(),
        entry_max=float(max(abs(change))),
    )
    return (hz, *ctl[1:])
