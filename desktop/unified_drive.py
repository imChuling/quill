"""Source-relative excitation across sustained and intermittent notes.

An event is one observed attack, the supported part of its body and its
relaxation. A held MIDI note never starts the next event. No T information
participates in extraction or retrieval.
"""

from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter1d

from desktop.boundary import ramp

MODE = "label_unified"
CLOCK = np.arange(0.0, 0.361, 0.005)


@dataclass(frozen=True)
class Shape:
    row: int
    at: float
    interval: float
    step: float
    accent: float
    attack: float
    relaxation: float
    renewal: float
    support: float
    curve: np.ndarray


def measure(ref, smoothed, row, m, previous, following):
    """Power-domain smoothing and finite differences on the recording clock."""
    start = float(m["t_on"])
    duration = min(float(m["dur"]), following - start)
    if not 0.115 <= duration or not np.isfinite(duration):
        return
    t = CLOCK[CLOCK <= duration - 0.015]
    idx = (start + t - ref.level_start) / ref.level_hop
    if idx[0] < -1 or idx[-1] >= len(smoothed) - 1:
        return
    idx = idx.clip(0)
    i = idx.astype(int)
    db = smoothed[i] + (idx - i) * (smoothed[i + 1] - smoothed[i])
    if not np.isfinite(db).all():
        return
    # Require a pitched core. The receiver may be in a different register.
    hz = ref.hz[
        max(0, round((start + 0.022) / ref.pitch_hop)) : round(
            (start + min(0.14, duration - 0.012)) / ref.pitch_hop
        )
    ]
    if len(hz) < 4:
        return
    nominal = 440 * 2 ** ((m["midi"] - 69) / 12)
    voiced = np.mean(np.isfinite(hz) & (hz > 0.925 * nominal) & (hz < 1.08 * nominal))
    if voiced < 0.53:
        return
    # Stop at a second attack inside a merged source label.
    trough = np.minimum.accumulate(np.where(t >= 0.080, db, np.inf))
    again = np.flatnonzero((t > 0.115) & (db - trough > 6.0))
    if len(again):
        stop = 1 + np.argmin(np.where(t[: again[0]] >= 0.080, db[: again[0]], np.inf))
        t, db = t[:stop], db[:stop]
    if t[-1] < 0.095:
        return
    core = np.median(db[(t >= 0.055) & (t <= 0.095)])
    if core < -59:
        return
    attack = float(core - np.median(db[(t >= 0.010) & (t <= 0.030)]))
    loss = float(core - np.median(db[-5:]))
    # A soft amount, not a causal estimate of pressure or a hard class.
    renewal = 0.42 * ramp((attack - 2.0) / 12.0) + 0.58 * ramp((loss - 2.0) / 11.0)
    curve = (db - core).clip(-17.0, 6.0)
    curve.setflags(write=False)
    return Shape(
        int(row),
        start,
        max(0.065, start - previous["t_on"]) if previous else 0.42,
        float(m["midi"] - previous["midi"]) if previous else 0.0,
        float(m["level_db"]),
        attack,
        loss,
        float(renewal),
        float(voiced),
        curve,
    )


class ExcitationBank:
    """Compile once per loaded B. No audio analysis on a note-on."""

    @classmethod
    def fit(cls, bank, local):
        if local is None or not set(local.profiles).intersection(("pulsed", "sustain")):
            return
        ref = bank.reference
        if (
            not 0.001 <= getattr(ref, "level_hop", 0.0) <= 0.025
            or not 0.001 <= getattr(ref, "pitch_hop", 0.0) <= 0.025
        ):
            return
        if not len(ref.levels) or not len(ref.hz):
            return
        z = np.asarray(ref.levels, float)
        loud = 10 * np.log10(
            gaussian_filter1d(10 ** (z.clip(-100, 15) / 10), 0.010 / ref.level_hop, mode="nearest")
        )
        impacts = {e.row for e in local.events if e.kind == "impact"}
        rows = sorted(enumerate(bank.meta), key=lambda q: q[1]["t_on"])
        events = []
        for j, (row, m) in enumerate(rows):
            if row in impacts or not {"midi", "dur", "level_db"} <= m.keys():
                continue
            prev = rows[j - 1][1] if j else None
            end = rows[j + 1][1]["t_on"] if j + 1 < len(rows) else np.inf
            e = measure(ref, loud, row, m, prev, end)
            if e and np.isfinite([e.at, e.interval, e.step, e.accent]).all():
                events.append(e)
        if len(events) >= 3:
            return cls(events)

    def __init__(self, events):
        self.events = tuple(events)
        self.by_row = {e.row: e for e in events}
        self.time = np.array([e.at for e in events])
        self.steps = np.array([e.step for e in events])
        self.log_time = np.log2([e.interval for e in events])
        levels = np.array([e.accent for e in events])
        self.levels = (levels - np.median(levels)).clip(-10.0, 10.0)
        self.renewal = np.array([e.renewal for e in events])

    def select(self, row, linked, joined, interval, step, velocity):
        # Preserve existing action and body selections when available.
        at = linked.get("motion_at")
        if at is not None:
            k = np.searchsorted(self.time, at)
            index = min(
                (max(0, k - 1), min(len(self.time) - 1, k)), key=lambda j: abs(at - self.time[j])
            )
            if abs(at - self.time[index]) <= 0.065:
                return self.events[index], float(at - self.time[index])
            # A verified slide with no corresponding attack has its own path.
            return None, 0.0
        if linked:
            return self.by_row.get(linked.get("row", row)), 0.0
        if row not in self.by_row:
            return None, 0.0
        dt = np.clip(interval, 0.09, 1.6)
        distance = 0.63 * abs(self.log_time - np.log2(dt)).clip(0, 2)
        distance += 0.08 * abs(self.levels - (velocity - 80) * 0.12)
        if joined:
            distance += 0.15 * abs(self.steps - step).clip(0, 6)
            distance += 0.46 * self.renewal
        else:
            distance += 0.30 * (1 - self.renewal)
        best = int(np.argmin(distance))
        current = self.by_row[row]
        anchor = np.searchsorted(self.time, current.at)
        return (self.events[best] if distance[best] + 0.42 < distance[anchor] else current), 0.0


def apply(bank, g, row, key, velocity, fps, strength):
    used = local_shape(bank, g, row, key, velocity, fps, strength)
    if getattr(g, "clock", None) is not None:
        from desktop.gesture_clock import project
        return project(g.clock, g, key, velocity, fps, strength, g.clock_decision) or used
    return used


def local_shape(bank, g, row, key, velocity, fps, strength):
    """Relative dB correction, tapered on both ends. Never repeats a pulse."""
    if (
        bank is None
        or strength <= 0
        or getattr(g, "local_kind", None) not in ("sustain", "pulsed")
        or getattr(g, "fall_db_s", 0)
        or not 100 <= fps <= 1000
    ):
        return False
    entry = getattr(g, "linked", None) or {}
    joined = g.previous >= 0
    shape, offset = bank.select(row, entry, joined, g.boundary.interval, key - g.previous, velocity)
    if shape is None:
        return False
    goal = g.boundary.goal
    n = min(len(goal), round(0.56 * fps))
    t = np.arange(n) / fps
    if not n or t[-1] < 0.18 or not np.isfinite(goal[:n]).all():
        return False
    centre = np.median(goal[:n][(t >= 0.055) & (t <= 0.095)])
    if centre < -38:
        return False
    observed = CLOCK[: len(shape.curve)]
    stop = observed[-1] - offset
    if stop < 0.095:
        return False
    # A sustained donor has a light touch on the existing phrase model.
    # In a rapidly renewed note, ease toward its observed relaxation, then
    # return to the held-key engine rather than assuming a future key-up.
    u = t + offset
    desired = np.interp(u, observed, shape.curve)
    residual = desired - (goal[:n] - centre)
    limit = 2.1 + 3.1 * shape.renewal
    mix = (0.42 + 0.52 * shape.renewal) * shape.support * min(1.0, strength)
    start = 0.050 if joined and entry else 0.008
    window = ramp((np.minimum(t, u) - start) / 0.026) * (1 - ramp((t - stop) / 0.17))
    correction = mix * window * limit * np.tanh(residual / limit)
    # Never lift a silent attack or fill in an observed deep separation.
    correction = np.minimum(correction, 3.0 * ramp((goal[:n] + 38.0) / 14.0))
    goal[:n] = np.clip(goal[:n] + correction, -48.0, 9.0)
    if not entry:
        entry.update(row=shape.row, start=shape.at)
        g.linked = entry
    entry.update(
        unified_at=shape.at,
        unified_row=shape.row,
        unified_offset=offset,
        renewal=round(shape.renewal, 4),
        relaxation=round(shape.relaxation, 3),
        attack_db=round(shape.attack, 3),
        supported_s=round(stop, 4),
        max_change_db=round(float(np.max(abs(correction))), 4),
    )
    return True


def render_unlinked(player, trained, gesture, pitch, velocity, fps, strength):
    """Use the same calibrated T interface for an intermittent source."""
    if getattr(trained, "excitation", None) is None:
        return
    if not apply(player.excitation_bank, gesture, player.row, pitch, velocity, fps, strength):
        return
    from desktop.identity import prepare
    from desktop.phase_response import prepare as phase
    from desktop.fidelity import protect

    gesture.articulated = True
    prepare(gesture, pitch, trained.response, fps)
    phase(gesture, getattr(trained, "phase_slopes", None), fps)
    protect(gesture, getattr(trained, "attack_support", 0.0))
    if hasattr(gesture, "clock"):
        from desktop.gesture_clock import receiver
        receiver(gesture, trained, fps)
