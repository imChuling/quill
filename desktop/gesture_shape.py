"""Shape and opportunity estimates from one B. Only relative controls survive fitting."""

from dataclasses import dataclass, replace
import math
import numpy as np
from desktop.boundary import ramp

MODE = "label_shape59"
# Previous portions can be measured on the source. Synthesis starts at the new MIDI key.
TIME = np.arange(-28, 49) * 0.005
AGE59 = np.array([0.365, 0.725, 0.97])
FS = 250
GRID = np.arange(300) / FS
KINDS = ("direct", "glide", "ornament")


def projector(lo, hi):
    window = (GRID >= lo) & (GRID < hi)
    t = GRID[window]
    trend = np.column_stack([np.ones(len(t)), t])
    w = np.hanning(len(t))
    basis = np.exp(-2j * np.pi * np.arange(3.8, 8.21, 0.2)[:, None] * t) * w * 2 / w.sum()
    basis -= (basis @ trend) @ np.linalg.pinv(trend)
    return slice(np.flatnonzero(window)[0], np.flatnonzero(window)[-1] + 1), np.ascontiguousarray(
        np.vstack([basis.real, basis.imag])
    )


FILTERS = [projector(a, b) for a, b in ((0.15, 0.58), (0.30, 1.15), (0.74, 1.17))]


def motion_scale(cents):
    out = []
    for cut, m in FILTERS:
        v = m @ cents[cut]
        h = len(v) // 2
        out.append(math.sqrt((v[:h] ** 2 + v[h:] ** 2).max()))
    return np.array(out)


def held(bank):
    ref = getattr(bank, "reference", None)
    if getattr(ref, "hz", None) is None or not 0.001 <= getattr(ref, "pitch_hop", 0) <= 0.012:
        return None
    hz = np.asarray(ref.hz).ravel()
    t = np.arange(len(hz)) * ref.pitch_hop
    notes = sorted(bank.meta, key=lambda n: n["t_on"])
    measurements = []
    for i, n in enumerate(notes):
        at = n["t_on"]
        stop = min(at + n["dur"], t[-1] if len(t) else 0)
        if i + 1 < len(notes):
            stop = min(stop, notes[i + 1]["t_on"])
        if stop - at < 1.2 or at < 0:
            continue
        f = np.interp(at + GRID, t, hz)
        if not (np.isfinite(f) & (f > 35)).all():
            continue
        c = 1200 * np.log2(f / 440) + 100 * (69 - n["midi"])
        if abs(np.median(c)) > 80 or abs(c[37:]).max() > 175:
            continue
        measurements.append(motion_scale(c))
    if len(measurements) < 3:
        return None
    profile = np.median(measurements, axis=0)
    if not (4 <= profile[1] <= 35):
        return None
    return profile, len(measurements)


def calibrate(merged, centre, amount, t, profile):
    """Normalize periodic excursion, without copying the source melody.
    All horizons here are precomputed continuations, never target release times.
    """
    target, count = profile
    current = motion_scale(merged)
    # Keep the selected wave and its pressure phase, allow modest note variation.
    if not 3.5 < current[1] < 49:
        return merged, None
    scale = np.clip((target + 1.0) / (current + 1.0), 0.52, 1.16)
    # Inactive windows and unstable estimates cannot inflate quiet motion.
    scale[(current < 3.5) | (target < 3.0)] = 1.0
    control = np.interp(t, AGE59, scale - 1.0)
    return merged + 0.88 * amount * control * (merged - centre), scale


@dataclass(frozen=True)
class Path:
    kind: str
    width: float
    middle: float = 0.0
    wait: float = 0.0
    first: float = 0.0

    def curve(self, t):
        if self.kind == "ornament":
            final = self.first + self.wait
            return (1.0 - self.middle) * (1 - ramp(t / self.first)) + self.middle * (
                1 - ramp((t - final) / (self.width - final))
            )
        return 1.0 - ramp(t / self.width)


def classify(cents, interval):
    """Classify a signed handoff into the destination at t=0.
    Require real shoulders, not just a short mid-pitch crossing.
    """
    if abs(interval) < 65 or np.shape(cents) != TIME.shape:
        return
    y = np.asarray(cents, dtype=float) / interval
    if not np.isfinite(y).all() or max(abs(y)) > 2.0:
        return
    # Median of three resists an isolated frame error. Robust to small tuning offsets.
    y = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(y, 1, mode="edge"), 3), 1)
    good = np.flatnonzero((TIME <= 0.06) & (y >= 0.81) & (y <= 1.22))
    if len(good) < 2:
        return
    i = good[-1]
    landed = np.flatnonzero((np.arange(len(y)) > i) & (abs(y) < 0.23))
    if len(landed) < 3:
        return
    j = landed[0]
    if TIME[j] < -0.045 or TIME[j] > 0.212:
        return
    section = y[i : j + 1]
    if np.max(np.diff(section)) > 0.26 or np.maximum(0.0, np.diff(section)).sum() > 0.4:
        return
    span = (j - i) * 0.005
    if span < 0.032:
        return Path("direct", 0.028)
    # Search for an interior plateau with two separate movements. Do not
    # treat a slow, continuous traversal as an intervening note.
    if abs(interval) >= 235 and span >= 0.064:
        tol = min(0.14, 36 / abs(interval))
        best = None
        for k in range(i + 1, j - 7):
            for h in range(j - 1, k + 7, -1):
                if best and h - k <= best[0]:
                    break
                z = y[k : h + 1]
                if np.ptp(z) > tol:
                    continue
                mid = float(np.median(z))
                if (
                    0.26 <= mid <= 0.74
                    and abs(y[k] - y[h]) < 0.105
                    and (0.005 * (h - k) >= span * 0.32)
                ):
                    best = h - k, k, h, mid
                    break
        if best:
            n, k, h, mid = best
            a = float(np.clip((k - i) * 0.007, 0.020, 0.054))
            b = float(np.clip((j - h) * 0.007, 0.022, 0.065))
            pause = min(0.112, n * 0.005)
            return Path("ornament", a + b + pause, mid, pause, a)
    return Path("glide", float(np.clip(span * 1.5, 0.05, 0.21)))


def observation(bank, row, prev):
    ref = bank.reference
    n = bank.meta[row]
    old = bank.meta[prev]
    at = n["t_on"]
    step = (old["midi"] - n["midi"]) * 100.0
    hz = np.asarray(ref.hz).ravel()
    if not 0.001 <= getattr(ref, "pitch_hop", 0) <= 0.012 or len(hz) < 3:
        return
    # Exclude the next attack on short notes. Require a stable landing before padding.
    end = np.searchsorted(TIME, n["dur"] - 0.010)
    q = (at + TIME[:end]) / ref.pitch_hop
    if q[0] < 0 or q[-1] >= len(hz) - 1:
        return
    a = q.astype(int)
    f = hz[a] + (hz[a + 1] - hz[a]) * (q - a)
    ok = (f > 35) & np.isfinite(f)
    if ok.sum() < len(f) - 3 or not (ok[0] and ok[-1]):
        return
    if end < len(TIME) and not np.all(
        abs(1200 * np.log2(f[-4:] / 440) + 100 * (69 - n["midi"])) < 45
    ):
        return
    return classify(
        1200 * np.log2(np.interp(TIME, TIME[:end][ok], f[ok]) / 440) + 100 * (69 - n["midi"]), step
    )


@dataclass(frozen=True)
class Gates:
    rows: tuple
    features: np.ndarray
    classes: np.ndarray
    rates: np.ndarray
    shapes: dict

    @classmethod
    def fit(cls, p):
        if getattr(getattr(p.bank, "reference", None), "hz", None) is None:
            return
        order = sorted(p.vocabulary.rows, key=lambda i: p.bank.meta[i]["t_on"])
        shapes = {}
        x = []
        labels = []
        for prev, row in zip(order, order[1:]):
            n, a = p.bank.meta[row], p.bank.meta[prev]
            step, pace, _ = p.vocabulary.rows[row]
            dt = n["t_on"] - a["t_on"]
            if not (
                0.15 <= dt < 2.6
                and dt - a["dur"] <= 0.035
                and 0.65 <= abs(step) <= 9.4
                and n["dur"] >= 0.155
            ):
                continue
            shape = observation(p.bank, row, prev)
            if shape is None:
                continue
            shapes[row] = shape
            x.append([step, pace])
            labels.append(KINDS.index(shape.kind))
        if len(labels) < 4:
            return
        classes = np.eye(3)[labels]
        return cls(tuple(shapes), np.asarray(x), classes, classes.mean(0), shapes)

    def distribution(self, step, dt):
        # Conditional categorical estimate with two recording-level pseudo-observations.
        dist = (self.features[:, 0] - step) ** 2 / 1.45**2 + (
            self.features[:, 1] - math.log2(dt / 0.42)
        ) ** 2 / 0.8**2
        w = np.exp(-0.5 * dist)
        return (w @ self.classes + 2 * self.rates) / (w.sum() + 2), w

    def choose(self, p, d, source, key, now):
        if (
            (p.last_off is not None and now - p.last_off > 0.035)
            or source < 0
            or key == source
            or p.last_on is None
            or d.scoop is not None
        ):
            return d
        dt = now - p.last_on
        if not 0.15 <= dt <= 2.6 or abs(key - source) > 9:
            return d
        step = key - source
        prob, w = self.distribution(step, dt)
        eligible = [
            (w[i], r)
            for i, r in enumerate(self.rows)
            if r in p.vocabulary.slides
            and self.features[i, 0] * step > 0
            and w[i] > 0.32
            and self.shapes[r].kind != "direct"
        ]
        # Only introduce new motion on repeated source evidence. A shape
        # inferred as direct cannot be stretched into a full-interval glide.
        row = d.slide
        if row is not None and row in self.shapes and self.shapes[row].kind == "direct":
            d = replace(d, slide=None, travel=0.0)
            row = None
        if row is None and len(eligible) >= 2:
            _, best = max(eligible)
            kind = self.shapes[best].kind
            if (
                sum(self.shapes[r].kind == kind for _, r in eligible) >= 2
                and prob[KINDS.index(kind)] >= 0.33
                and max(eligible)[0] > 0.70
            ):
                row = best
        if row is None or row not in self.shapes:
            return d
        shape = self.shapes[row]
        if shape.kind == "ornament" and abs(step) < 3:
            return replace(d, slide=None, travel=0.0)
        p.pending_shape = (row, shape, prob)
        return replace(d, slide=row, travel=shape.width)


def prepare(p, bank):
    p.level_profile = held(bank)
    p.gates = Gates.fit(p)
    summary = p.techniques.summary
    if p.level_profile is not None:
        summary["scale_notes"] = p.level_profile[1]
    if p.gates is not None:
        summary["edge_counts"] = p.gates.classes.sum(0).astype(int).tolist()


def finish(p, g, ctl, key, d, strength):
    pending = getattr(p, "pending_shape", None)
    if pending is None or strength <= 0 or d.slide != pending[0] or g.previous < 0:
        return ctl
    row, shape, prob = pending
    hz = ctl[0].copy()
    n = min(len(hz), round((shape.width + 0.055) * ctl[2]) + 1)
    t = np.arange(n) / ctl[2]
    nominal = 440 * 2 ** ((key - 69) / 12)
    c = 1200 * np.log2(np.maximum(hz[:n], 1.0) / nominal)
    target = 100 * (g.previous - key) * shape.curve(t)
    c += min(strength, 1.0) * (1 - ramp((t - shape.width) / 0.055)) * (target - c)
    hz[:n] = nominal * np.exp2(c / 1200)
    g.linked = dict(
        getattr(g, "linked", None) or {},
        path_kind=shape.kind,
        path_row=int(row),
        path_seconds=shape.width,
        path_middle=shape.middle,
        path_wait=shape.wait,
        path_p=prob.round(4).tolist(),
    )
    if shape.kind == "ornament" and hasattr(g, "tech_slide"):
        del g.tech_slide
    return (hz, *ctl[1:])
