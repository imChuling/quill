"""0.61: separate the pitch decision from the acoustic handoff.

The scores are a transparent prior on a detected plateau, not calibrated
probabilities of the composer's intent. Only a B asset enters fitting.
"""

from dataclasses import dataclass, replace
import math

import numpy as np

from desktop.boundary import ramp
from desktop.intent import Local, affinity

MODE = "label_factor61"
# Reference clock includes the outgoing note. Output starts on the new key.
OBS = np.arange(-16, 29) * 0.005
OUT = np.arange(46) * 0.004
WINDOW = ramp(OUT / 0.022) * ramp((0.18 - OUT) / 0.058)
ARRIVAL = np.exp(-0.5 * ((OUT - 0.046) / 0.024) ** 2) * WINDOW


def attribution(events):
    """Return P(score, ornament, continuous | stepped evidence).

    Repetition of a short motion in other registers supports transfer.
    Repeating a pitch in a motif is weak evidence. Contextual neighbours
    contribute softly, with a bounded vote even for repeated loops.
    """
    result = {}
    for i, (step, interval, mid, hold) in events.items():
        free = locked = 0.0
        for j, (other, _, pitch, duration) in events.items():
            if j == i or other * step <= 0:
                continue
            support = math.exp(
                -0.5 * (((other - step) / 1.7) ** 2 + ((hold - duration) / 0.025) ** 2)
            )
            local = math.exp(-0.5 * ((mid - pitch) / 0.75) ** 2)
            free += support * (1 - local)
            locked += support * local
        motion = math.tanh(free / 1.8) - 0.65 * math.tanh(locked / 2.0)
        length = (hold - 0.083) / 0.023
        fraction = (hold / max(0.07, interval) - 0.225) / 0.085
        score = 0.25 + 0.85 * length + 0.52 * fraction - 0.65 * motion
        ornament = -0.42 - 0.46 * length - 0.4 * fraction + 1.8 * motion
        continuous = -0.95 - 1.2 * length - 0.35 * motion
        logits = np.array([score, ornament, continuous])
        weights = np.exp(logits - logits.max())
        result[i] = tuple(float(z) for z in weights / weights.sum())
    return result


def measure(ref, at):
    if getattr(ref, "levels", None) is None or not (0 < getattr(ref, "level_hop", 0) <= 0.02):
        return
    idx = (OBS + at - ref.level_start) / ref.level_hop
    if idx[0] < 0 or idx[-1] >= len(ref.levels) - 1:
        return
    levels = np.asarray(ref.levels).reshape(-1)
    left = idx.astype(int)
    db = levels[left] + (idx - left) * (levels[left + 1] - levels[left])
    if not np.isfinite(db).all() or max(db) < -75:
        return
    # The source valley can precede MIDI onset. Relocate it to the handoff,
    # keeping only the relative depth and measured recovery (no absolute gain).
    trough = 8 + int(np.argmin(db[8:26]))
    anchor = (np.median(db[:6]) + np.median(db[-6:])) / 2
    if anchor < -69:
        return
    depth = np.clip(anchor - db[trough], 0.0, 24.0)
    relative = np.clip(db - anchor, -24.0, 5.0)
    curve = np.interp(OUT - 0.023 + OBS[trough], OBS, relative)
    return np.r_[depth, curve]


@dataclass(frozen=True)
class Factor:
    policy: object
    posterior: dict
    mask: np.ndarray
    projected: np.ndarray
    baseline: np.ndarray
    gain: float

    @classmethod
    def fit(cls, player):
        policy = player.intent
        if policy is None:
            return
        bank = player.bank
        rows = policy.rows
        events = {}
        table = np.zeros((len(rows), 1 + len(OUT)))
        mask = np.zeros(len(rows))
        x = policy.model.x.copy()
        # Mirror the causal clock's signed previous direction (no size).
        x[:, 3] = np.where(x[:, 3] > 0, 0.2, 0.0)
        for j, row in enumerate(rows):
            note = bank.meta[row]
            if row in policy.roles:
                shape = player.gates.shapes[row]
                step, pace, _ = player.vocabulary.rows[row]
                events[row] = (step, 0.42 * 2**pace, note["midi"] - shape.middle * step, shape.wait)
            if note["dur"] >= 0.15 and x[j, 1] >= -1.7:
                obs = measure(bank.reference, note["t_on"])
                if obs is not None:
                    table[j] = obs
                    mask[j] = 1.0
        posterior = attribution(events)
        roles = {
            i: ("portable" if p[1] >= 0.70 else "note-like" if p[0] >= 0.60 else "ambiguous")
            for i, p in posterior.items()
        }
        model = Local.fit(x, np.where(policy.model.valid, policy.model.y, np.nan))
        new = replace(policy, roles=roles, model=model)
        base = np.zeros(table.shape[1])
        gain = 0.0
        if mask.sum() >= 5:
            data = table[mask > 0]
            # Shrink isolated deep accents toward the recording's typical gesture.
            gain = reliability(x, mask, table)
            base = np.median(data, axis=0)
            table = (table - base).clip(-8.0, 8.0) * mask[:, None]
        return cls(new, posterior, mask, table, base, gain)

    def render(self, weights):
        if not self.gain:
            return self.baseline
        return self.baseline + self.gain * (weights @ self.projected) / (2 + weights @ self.mask)


def reliability(x, mask, table):
    """Estimate usefulness of musical context on held-out energy trajectories."""
    loss = ref_loss = 0.0
    indices = np.arange(len(x))
    for part in np.array_split(indices, 3):
        test = part[mask[part] > 0]
        train = (mask > 0) & ((indices < part[0] - 1) | (indices > part[-1] + 1))
        if sum(train) < 4 or not len(test):
            continue
        center = np.median(table[train], axis=0)
        offsets = (table[train] - center).clip(-8.0, 8.0)
        for start in range(0, len(test), 64):
            q = test[start : start + 64]
            kernel = affinity(x[q, None], x[None, train])
            pred = center + (kernel @ offsets) / (kernel.sum(1, keepdims=True) + 2)
            loss += np.sum((table[q] - pred) ** 2)
            ref_loss += np.sum((table[q] - center) ** 2)
    return float(np.clip(5 * (ref_loss - loss) / (ref_loss + 1.0), 0.0, 1.0))


def apply(player, g, ctl, key, decision, strength):
    """Realize pressure separately from pitch. Never add a keyboard event."""
    profile = getattr(player, "factor", None)
    weights = getattr(player, "factor_weights", None)
    if (
        profile is None
        or weights is None
        or decision.manual
        or decision.scoop is not None
        or strength <= 0
        or ctl[2] != 250
        or getattr(g, "previous", -1) < 0
        or g.previous == key
    ):
        return ctl
    info = getattr(g, "linked", None) or {}
    row = info.get("source_row")
    if row not in profile.posterior:
        row = info.get("linked_step")
    probs = profile.posterior.get(row)
    pressure = min(1.0, strength)
    trace = {}
    if probs:
        trace.update(role_p=probs, factor_row=int(row))
    bound = getattr(g, "boundary", None)
    goal = getattr(bound, "goal", None)
    if goal is not None and len(goal) >= 58 and profile.mask.sum() >= 5:
        env = profile.render(weights)
        # Match relative shape, preserving the receiver, MIDI touch and the
        # original level outside the first 180 ms. Bound any noise lift.
        n = len(OUT)
        anchor = float(goal[44:58].mean())
        correction = np.clip(env[1:] + anchor - goal[:n], -6.0, 2.2)
        change = 0.73 * pressure * WINDOW * correction
        change -= np.maximum(change, 0.0) * ramp((-18.0 - goal[:n]) / 4.0)
        bound.goal = goal.copy()
        bound.goal[:n] += change
        if hasattr(g, "tech_join") and g.tech_join is not None:
            j, depth, rise = g.tech_join
            g.tech_join = j, depth + 0.48 * pressure * np.clip(env[0] - depth, -6.0, 6.0), rise
        trace.update(
            pressure_db=round(float(env[0]), 3), pressure_peak=round(float(abs(change).max()), 3)
        )
    if (
        probs
        and info.get("withheld") == "score-risk"
        and not info.get("path_kind")
        and decision.slide is None
        and len(ctl[0]) >= len(OUT)
    ):
        # An uncertain plateau contributes only a sub-semitone approach,
        # never its pitch or duration. Preserve all later vibrato controls.
        shift = math.copysign(pressure * (21 * probs[1] + 31 * probs[2]), g.previous - key)
        hz = ctl[0].copy()
        hz[: len(OUT)] *= np.exp2(shift * ARRIVAL / 1200.0)
        ctl = (hz, *ctl[1:])
        trace["approach_cents"] = round(shift, 3)
    if trace:
        g.linked = dict(info, **trace)
    return ctl
