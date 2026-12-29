"""Causal B-only action estimates. No access to score, target timbre or future key-up."""

from dataclasses import dataclass, replace
import math
import numpy as np
from desktop.gesture_shape import Path, GRID, FILTERS, motion_scale

MODES = ("label_intent60", "label_grace60")
ACTIONS = ("glide", "step", "join", "vibrato")


def context(step, dt, prior=0):
    # Same feature definition for source boundaries and keyboard attacks.
    s = min(9.0, max(-9.0, step))
    return (
        s,
        min(2.0, max(-2.0, math.log2(max(0.07, dt) / 0.42))),
        float(s * prior < 0),
        min(1.0, abs(prior) / 5.0),
    )


def affinity(a, b):
    return np.exp(-0.5 * np.sum(((a - b) / (1.65, 0.84, 1.45, 1.7)) ** 2, axis=-1))


def attribute(stepped):
    """An interior pitch is ambiguous without notation.
    Require quick, repeatable gestures at *different* absolute pitches.
    Long or pitch-locked instances are unsafe for blind transposition.
    """
    roles = {}
    for i, (step, dt, mid, hold) in stepped.items():
        short = hold <= 0.095 and hold / dt < 0.27
        free = any(
            i != j
            and step * s > 0
            and abs(step - s) <= 2.5
            and abs(mid - m) >= 1.5
            and h <= 0.095
            and h / t < 0.27
            and abs(hold - h) <= 0.035
            for j, (s, t, m, h) in stepped.items()
        )
        roles[i] = "portable" if short and free else ("ambiguous" if short else "note-like")
    return roles


@dataclass(frozen=True)
class Local:
    x: np.ndarray
    valid: np.ndarray
    y: np.ndarray
    mean: np.ndarray
    gain: np.ndarray
    kernel: np.ndarray
    offset: np.ndarray

    @classmethod
    def fit(cls, x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        valid = np.isfinite(y).astype(float)
        y = np.nan_to_num(y)
        n = valid.sum(0)
        mean = y.sum(0) / np.maximum(1, n)
        # Learn the amount of useful context on three non-overlapping time blocks.
        # Neither adjacent example enters a training block.
        # Project distances to a single matrix-vector multiply at key down.
        inv = 1 / np.square([1.65, 0.84, 1.45, 1.7])
        kernel = np.ascontiguousarray(x * inv)
        offset = -0.5 * (kernel * x).sum(1)
        indices = np.arange(len(x))
        base = np.zeros(y.shape[1])
        full = base.copy()
        for test in np.array_split(indices, 3):
            if not len(test):
                continue
            keep = (indices < test[0] - 1) | (indices > test[-1] + 1)
            count = valid[keep].sum(0)
            mu = y[keep].sum(0) / np.maximum(count, 1)
            xt, yt, vt = x[keep], y[keep], valid[keep]
            for start in range(0, len(test), 64):
                q = test[start : start + 64]
                k = affinity(x[q, None, :], xt[None, :, :])
                pred = (k @ yt + 2 * mu) / (k @ vt + 2)
                mask = valid[q] * (count >= 3)
                base += ((mu - y[q]) ** 2 * mask).sum(0)
                full += ((pred - y[q]) ** 2 * mask).sum(0)
        gain = np.clip(4 * (base - full) / (base + 0.01), 0, 1)
        gain[(n < 7) | (y.sum(0) < 2)] = 0.0
        return cls(x, valid, y, mean, gain, kernel, offset)

    def predict(self, x):
        a, b, c, d = x
        logw = self.kernel @ np.asarray(x) + self.offset
        logw -= 0.5 * ((a / 1.65) ** 2 + (b / 0.84) ** 2 + (c / 1.45) ** 2 + (d / 1.7) ** 2)
        w = np.exp(logw, out=logw)
        raw = (w @ self.y + 2 * self.mean) / (w @ self.valid + 2.0)
        return self.mean + (raw - self.mean) * self.gain, w


def quiet_profile(bank):
    """Only relax attack validity when sustained evidence is consistently shallow."""
    ref = getattr(bank, "reference", None)
    if getattr(ref, "hz", None) is None or not 0.001 <= getattr(ref, "pitch_hop", 0) <= 0.012:
        return
    h = np.asarray(ref.hz).ravel()
    if not len(h):
        return
    t = np.arange(len(h)) * ref.pitch_hop
    cut = slice(FILTERS[0][0].start, FILTERS[-1][0].stop)
    data = []
    notes = sorted(bank.meta, key=lambda n: n["t_on"])
    for i, n in enumerate(notes):
        a = n["t_on"]
        end = min(a + n["dur"], t[-1], notes[i + 1]["t_on"] if i + 1 < len(notes) else np.inf)
        if a < 0 or end - a < 1.2:
            continue
        f = np.interp(a + GRID[cut], t, h)
        if not np.all(np.isfinite(f) & (f > 35)):
            continue
        c = 1200 * np.log2(f / 440) + 100 * (69 - n["midi"])
        if not np.all(np.isfinite(c)) or abs(np.median(c)) > 80 or abs(c).max() > 175:
            continue
        buf = np.zeros_like(GRID)
        buf[cut] = c
        data.append(motion_scale(buf))
    if len(data) < 3:
        return
    profile = np.median(data, 0)
    # For wide vibrato, keep the original oscillator depth.
    if 4 <= profile[1] < 11 and sum(v[1] < 11 for v in data) >= 2:
        return profile, len(data)


@dataclass(frozen=True)
class Intent:
    model: Local
    rows: tuple
    roles: dict
    pos: dict

    @classmethod
    def fit(cls, p):
        v = p.vocabulary
        gates = getattr(p, "gates", None)
        if gates is None:
            return
        notes = p.bank.meta
        rows = []
        x = []
        y = []
        stepped = {}
        order = sorted(v.rows, key=lambda i: notes[i]["t_on"])
        prior = 0.0
        for prev, i in zip(order, order[1:]):
            n = notes[i]
            old = notes[prev]
            dt = n["t_on"] - old["t_on"]
            step = n["midi"] - old["midi"]
            if not (0.07 <= dt <= 2.6 and 0.65 <= abs(step) <= 12 and dt - old["dur"] <= 0.035):
                prior = 0.0
                continue
            path = gates.shapes.get(i)
            if path is not None and path.kind == "ornament":
                stepped[i] = (step, dt, n["midi"] - path.middle * step, path.wait)
            rows.append(i)
            x.append(context(round(step), dt, prior))
            y.append(
                [float(path.kind == k) if path else np.nan for k in ("glide", "ornament")]
                + [float(i in v.joins), float(i in v.waves) if n["dur"] >= 0.46 else np.nan]
            )
            prior = round(step)
        if len(rows) < 4:
            return
        return cls(
            Local.fit(x, y), tuple(rows), attribute(stepped), {r: j for j, r in enumerate(rows)}
        )

    def choose(self, p, d, source, key, now, prior, allow):
        if d.manual or p.last_on is None or source < 0 or source == key or d.scoop is not None:
            return d
        dt = now - p.last_on
        step = key - source
        if (
            not 0.07 <= dt <= 2.6
            or abs(step) > 12
            or (p.last_off is not None and now - p.last_off > 0.035)
        ):
            return d
        model = self.model
        prob, w = model.predict(context(step, dt, prior))
        if getattr(getattr(p, "factor", None), "policy", None) is self:
            p.factor_weights = w
        delta = prob - model.mean
        # Preserve the old posterior unless there is held-out evidence for a correction.
        v = p.vocabulary

        def closest(pool):
            pairs = [(w[self.pos[i]], i) for i in pool if i in self.pos]
            if pairs:
                z, i = max(pairs)
                if z >= 0.45:
                    return i

        if delta[2] > 0.08 and prob[2] >= 0.58 and d.join is None:
            j = closest(v.joins)
            if j is not None:
                d = replace(d, join=j, dip=float(v.joins[j][0]))
        elif d.join is not None and delta[2] != 0:
            d = replace(d, dip=max(0.0, min(10.0, d.dip - 3 * delta[2])))
        if delta[3] > 0.09 and prob[3] >= 0.55 and d.wave is None:
            j = closest(v.waves)
            if j is not None:
                d = replace(d, wave=j, delay=0.30, depth=float(np.ptp(v.waves[j].cycle) / 2))
        if d.wave is not None and delta[3] != 0:
            d = replace(d, delay=max(0.08, min(0.55, d.delay - 0.14 * delta[3])))
        p.intent_trace = dict(
            action_p=prob.round(4).tolist(), context_gain=model.gain.round(3).tolist()
        )
        shape = None
        if d.slide is not None:
            shape = p.gates.shapes.get(d.slide)
        if shape is None and d.slide is None and 0.15 <= dt and abs(step) <= 9:
            # A strong local posterior can add an otherwise missed real gesture.
            for k, kind in enumerate(("glide", "ornament")):
                if delta[k] < 0.07 or prob[k] < 0.36:
                    continue
                candidates = [
                    r
                    for r, a in p.gates.shapes.items()
                    if a.kind == kind
                    and r in v.slides
                    and r in self.pos
                    and v.rows[r][0] * step > 0
                    and w[self.pos[r]] > 0.40
                ]
                if len(candidates) < 2:
                    continue
                j = closest(candidates)
                if j is None:
                    continue
                shape = p.gates.shapes[j]
                if kind == "ornament" and abs(step) < 3:
                    shape = None
                    continue
                d = replace(d, slide=j, travel=shape.width)
                break
        if shape is None or shape.kind == "direct":
            return d
        row = d.slide
        role = self.roles.get(row, "ambiguous" if shape.kind == "ornament" else "glide")
        p.intent_trace.update(source_row=int(row), source_role=role)
        k = int(shape.kind == "ornament")
        # Retract a weak contextual choice, but never change an explicit request.
        guarded = shape.kind == "ornament" and role != "portable" and not allow
        mismatch = (delta[k] < -0.09 and prob[k] < 0.18) or step * v.rows[row][0] <= 0
        if guarded or mismatch:
            p.pending_shape = None
            p.intent_trace["withheld"] = "score-risk" if guarded else "context"
            return replace(d, slide=None, travel=0.0)
        # Squeeze measured motion gently on faster attacks. No target duration available.
        tempo = dt / (0.42 * 2 ** v.rows[row][1])
        factor = max(0.78, min(1.08, tempo**0.32))
        shape = Path(
            shape.kind,
            shape.width * factor,
            shape.middle,
            shape.wait * factor,
            shape.first * factor,
        )
        pending = getattr(p, "pending_shape", None)
        posterior = (
            pending[2]
            if pending is not None and pending[0] == row
            else p.gates.distribution(step, dt)[0]
        )
        p.pending_shape = (row, shape, posterior)
        p.intent_trace["transfer"] = shape.kind
        return replace(d, travel=shape.width)


def prepare(p):
    p.intent = Intent.fit(p)
    p.intent_profile = p.level_profile
    if p.intent_profile is None:
        p.intent_profile = quiet_profile(p.bank)
    if p.intent is not None:
        roles = list(p.intent.roles.values())
        p.techniques.summary.update(
            stepped_total=len(roles),
            stepped_free=roles.count("portable"),
            action_channels=int(np.sum(p.intent.model.gain > 0)),
        )


def annotate(p, g):
    trace = getattr(p, "intent_trace", None)
    if trace:
        link = getattr(g, "linked", None) or {}
        if trace.get("linked_step") is not None and trace["linked_step"] == link.get(
            "voiced_slide"
        ):
            trace = dict(
                trace,
                path_kind="ornament",
                path_row=trace["linked_step"],
                source_role=trace["linked_role"],
            )
            if hasattr(g, "tech_slide"):
                del g.tech_slide
        g.linked = dict(link, **trace)


def check_linked(p, router, d, allow, policy=None):
    """A matched continuous boundary may supply a pitch path after the main plan.
    Suppress only its pitched span, keeping independently selected envelope cues.
    """
    event = getattr(router, "selected", None)
    policy = policy or getattr(p, "intent", None)
    if (
        policy is None
        or event is None
        or getattr(event, "span", None) is None
        or d.manual
        or d.slide is not None
        or d.scoop is not None
    ):
        return
    role = policy.roles.get(event.row)
    if role is None:
        return
    p.intent_trace = dict(
        getattr(p, "intent_trace", None) or {}, linked_step=int(event.row), linked_role=role
    )
    if not allow and role != "portable":
        router.selected = replace(event, span=None)
        p.intent_trace["withheld"] = "score-risk"
