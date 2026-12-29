"""Per-recording evolution of periodic pitch motion, in relative units only.
Estimation at B load. Advance one finite history state per new MIDI key.
"""

from dataclasses import dataclass, field

import numpy as np

from desktop.boundary import ramp

MODE = "label_evolution"
AGE = np.arange(8) * 0.16 + 0.30
OFFSET = np.arange(-40, 41) * 0.005
RATES = np.arange(3.8, 8.21, 0.2)
PHASE = 2 * np.pi * RATES[:, None] * OFFSET
# Regress a local trend before testing periodicity. Reject one-off bends.
TREND = np.column_stack((np.ones(len(OFFSET)), OFFSET))
REMOVE = np.eye(len(OFFSET)) - TREND @ np.linalg.pinv(TREND)
WAVES = np.stack([np.cos(PHASE), np.sin(PHASE)], axis=2)
BASIS = REMOVE @ WAVES
SOLVE = np.linalg.pinv(BASIS)
SECOND = np.exp(-2j * PHASE)
GRID = np.arange(64) / 64


def measure(y):
    """Fit 400 ms windows. Never treat missing observations as silence."""
    z = REMOVE @ y
    coef = SOLVE @ z
    pred = (BASIS @ coef[:, :, None])[:, :, 0]
    error = np.sum((z - pred) ** 2, axis=1)
    k = int(error.argmin())
    a, b = coef[k]
    depth = float(np.hypot(a, b))
    rate = float(RATES[k])
    if (
        depth < 5.0
        or depth > 190.0
        or error[k] > (0.25 if depth > 90 else 0.36) * float(z @ z)
        or np.max(abs(np.diff(y))) > max(38.0, 0.52 * depth)
    ):
        return 0.0, 0.0, 0j
    # Require evidence on both sides of the fitted interval, not just a
    # short transient. Align the measured second partial to the first.
    for part in [slice(0, 40), slice(41, None)]:
        if float(z[part] @ pred[k, part]) < 0.36 * float(pred[k, part] @ pred[k, part]):
            return 0.0, 0.0, 0j
    ratio = 2 * (SECOND[k] @ (z - pred[k])) / len(z) / depth * np.exp(2j * np.arctan2(b, a))
    return min(depth, 35.0), rate, ratio


def advance(history, key, now):
    previous = history is not None and 0.07 <= now - history[0] <= 1.15
    if not previous:
        return np.zeros(6), (now, key, 0.0, 0.0)
    stamp, k, run, speed = history
    dt = now - stamp
    step = float(np.clip(key - k, -12, 12))
    side = float(np.sign(step))
    pace = float(np.clip(np.log2(dt / 0.38), -1.5, 1.5))
    decay = np.exp(-dt / 0.88)
    state = decay * run + (1 - decay) * side
    tempo = decay * speed + (1 - decay) * pace
    x = np.array([side, min(1.0, abs(step) / 5.0), float(step == 0), pace, side * run, tempo])
    return x, (now, key, state, tempo)


@dataclass(frozen=True)
class Motion:
    time: float
    register: float
    x: np.ndarray
    depth: np.ndarray
    rate: np.ndarray
    harmonic: np.ndarray


def observe(bank, start=0.0, end=np.inf):
    ref = getattr(bank, "reference", None)
    hop = getattr(ref, "pitch_hop", None)
    if hop is None or not 0.001 <= hop <= 0.012 or getattr(ref, "hz", None) is None:
        return []
    hz = np.asarray(ref.hz, float)
    if hz.ndim != 1 or len(hz) < 50:
        return []
    notes = sorted((v for v in bank.meta if start <= v["t_on"] < end), key=lambda v: v["t_on"])
    rows = []
    history = None
    for j, n in enumerate(notes):
        at, key, dur = float(n["t_on"]), float(n["midi"]), float(n["dur"])
        if not np.isfinite([at, key, dur]).all():
            history = None
            continue
        x, history = advance(history, key, at)
        stop = min(
            end, at + dur, notes[j + 1]["t_on"] if j + 1 < len(notes) else end, (len(hz) - 1) * hop
        )
        depth = np.full(len(AGE), np.nan)
        rate = np.zeros(len(AGE))
        harmonic = np.zeros(len(AGE), complex)
        for i, age in enumerate(AGE):
            if at + age + 0.22 > stop:
                break
            t = (at + age + OFFSET) / hop
            k = np.floor(t).astype(int)
            f = hz[k] + (hz[k + 1] - hz[k]) * (t - k)
            valid = np.isfinite(f) & (f > 35)
            if not valid.all():
                # Bridge isolated tracker holes only, never a break between keys.
                if not valid[0] or not valid[-1] or valid.sum() < len(f) - 3:
                    continue
                f = np.interp(OFFSET, OFFSET[valid], f[valid])
            cents = 1200 * np.log2(f / 440.0) + (69.0 - key) * 100
            if abs(np.median(cents)) > 80 or np.max(abs(cents)) > 228:
                continue
            sample = measure(cents)
            if not sample[1] and np.max(abs(cents)) > 136:
                continue
            depth[i], rate[i], harmonic[i] = sample
        if np.isfinite(depth).any():
            rows.append(Motion(at, key, x, depth, rate, harmonic))
    return rows


def regression(x, p, y):
    # Remove shared register dependence. Never transfer an absolute key,
    # recording gain, spectral envelope or the source's pitch sequence.
    p = (p - np.mean(p)) / max(np.std(p), 2.0)
    z = np.column_stack((x - x.mean(0), y - y.mean()))
    z -= p[:, None] * ((p @ z) / (p @ p + 1.0))
    a, b = z[:, :-1], z[:, -1]
    return np.linalg.solve(a.T @ a + np.eye(a.shape[1]) * 9.0, a.T @ b)


@dataclass(frozen=True)
class Evolution:
    count: int
    active: int
    overall: float
    depth: np.ndarray
    rate: np.ndarray
    centre: np.ndarray
    weights: np.ndarray
    template: np.ndarray
    confidence: float
    native: tuple = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        object.__setattr__(self, "native", self.clock(1750, 250))

    @classmethod
    def learn(cls, rows):
        if len(rows) < 4:
            return None
        x = np.stack([v.x for v in rows])
        p = np.array([v.register for v in rows])
        d = np.stack([v.depth for v in rows])
        r = np.stack([v.rate for v in rows])
        z = np.stack([v.harmonic for v in rows])
        active = int(np.sum((r > 0).any(1)))
        overall = float(np.nanmean(d))
        base = float(np.median(r[r > 0])) if active else 0.0
        ratio = np.median(z[r > 0].real) + 1j * np.median(z[r > 0].imag) if active else 0j
        ratio *= min(1.0, 0.18 / max(abs(ratio), 1e-8))
        wave = np.cos(2 * np.pi * GRID) + np.real(ratio * np.exp(4j * np.pi * GRID))
        wave /= np.max(abs(wave))
        profile = []
        rates = []
        weights = np.zeros((len(AGE), x.shape[1]))
        centres = np.zeros_like(weights)
        for i in range(len(AGE)):
            keep = np.isfinite(d[:, i])
            n = keep.sum()
            profile.append((np.nansum(d[:, i]) + 3 * overall) / (n + 3))
            q = r[:, i][r[:, i] > 0]
            rates.append((q.sum() + 4 * base) / (len(q) + 4))
            if n >= 8:
                centres[i] = x[keep].mean(0)
                weights[i] = regression(x[keep], p[keep], d[keep, i])
        # Blocked calibration entirely inside the training take. Use only
        # contextual effects supported by out-of-block prediction.
        gains = []
        ids = np.arange(len(rows))
        if len(rows) >= 12:
            for group in np.array_split(ids, 3):
                for i in range(len(AGE)):
                    left = np.isfinite(d[:, i])
                    right = group[left[group]]
                    left[group] = False
                    if left.sum() < 7 or not len(right):
                        continue
                    y = d[left, i]
                    w = regression(x[left], p[left], y)
                    fitted = (x[right] - x[left].mean(0)) @ w
                    gains.extend(zip(fitted, d[right, i] - y.mean()))
        scale = 0.0
        if gains:
            a, b = np.asarray(gains).T
            scale = float(np.clip((a @ b) / (a @ a + 80.0), 0.0, 1.0))
        return cls(
            len(rows),
            active,
            overall,
            np.array(profile),
            np.array(rates),
            centres,
            weights,
            np.r_[wave, wave[0]],
            scale,
        )

    def clock(self, count, fps):
        # Fitted once per bank for the native path. Keep phase continuous
        # through the reflected tail without calling a solver per MIDI event.
        t = np.arange(count) / fps
        span = AGE[-1] - AGE[0]
        age = AGE[-1] - abs(np.maximum(0.0, t - AGE[0]) % (2 * span) - span)
        phase = np.cumsum(np.interp(age, AGE, self.rate)) / fps
        waves = np.stack(
            [
                np.interp(((phase + offset) % 1) * 64, np.arange(65), self.template)
                for offset in (-0.25, 0.0, 0.25)
            ]
        )
        return t, waves

    def estimate(self, x):
        update = np.sum((x - self.centre) * self.weights, axis=1)
        return np.clip(self.depth + self.confidence * update, 0, 35)


def apply(player, g, ctl, key, strength, decision, *, use_history=True, style=None):
    model = getattr(player, "evolution", None)
    if model is None or strength <= 0:
        return ctl
    h = getattr(player, "evolution_state", None)
    prior = player.key_history
    if h and (not prior or prior[2] != h[0]):
        h = None
    x, player.evolution_state = advance(h, key, g.now)
    if (
        getattr(g, "local_kind", None) != "sustain"
        or getattr(g, "fall_db_s", 0.0)
        or model.active < 3
        or model.overall < 5.0
        or model.active / model.count < 0.34
    ):
        return ctl
    hz, _, fps = ctl[:3]
    if not 100 <= fps <= 1000 or len(hz) < 0.55 * fps:
        return ctl
    # Keep explicit attacks and glides. No reset to the start of a recorded
    # note. The control clock advances independently of the target key-up.
    onset = max(
        0.18,
        float(getattr(decision, "travel", 0.0) or 0.0) + 0.075
        if getattr(decision, "slide", None) is not None
        else 0.18,
    )
    times, waves = (
        model.native
        if fps == 250 and len(hz) <= len(model.native[0])
        else model.clock(len(hz), fps)
    )
    t = times[: len(hz)]
    nominal = 440 * 2 ** ((key - 69) / 12.0)
    original = 1200 * np.log2(np.maximum(1.0, hz) / nominal)
    if not np.isfinite(original).all():
        return ctl
    depth = model.estimate(x) if use_history else model.depth
    signature = getattr(player, "signature", None) if style else None
    rate = model.rate
    course = getattr(player, "course", None) if style in ("label_course", "label_shape59", "label_factor61", "label_intent60", "label_grace60") else None
    forecast = getattr(player, "course_prediction", None) if course is not None else None
    if forecast is not None:
        depth, rate, activity = course.sustain(forecast, model)
        # Quiet periods can interrupt a held motion. Retain the donor clock.
        signature = None
    elif signature is not None:
        from desktop.motion_signature import contours

        depth, rate = contours(signature, model, x, style == "label_residual_context")
    envelope = np.interp(t, AGE, depth)
    # Work on the B-generated control only. A running average over one
    # source cycle estimates drift. Gating on instantaneous displacement
    # instead would reshape every wide cycle twice and add spurious harmonics.
    half = max(1, round(0.5 * fps / max(3.8, model.rate[0])))
    run = np.empty(len(original) + 1)
    run[0] = 0.0
    np.cumsum(original, out=run[1:])
    centre = original.copy()
    centre[half:-half] = (run[2 * half + 1 :] - run[: -(2 * half + 1)]) / (2 * half + 1)
    centre[-half:] = centre[-half - 1]
    # Fidelity can restore an actual vibrato *after* the initial decision.
    # Respect that late gesture as well as a wave requested by the policy.
    preserve = (
        getattr(g, "tech_vibrato", None) is not None or getattr(decision, "wave", None) is not None
    )
    if preserve:
        # The selected vibrato already carries irregular timing and attack
        # delay, as well as correlated pressure motion. Rescale its AC part
        # without replacing its phase, limiting changes on very wide notes.
        onset = max(onset, float(getattr(decision, "delay", 0.0) or 0.0))
        gain = np.clip((envelope + 4.0) / (model.overall + 4.0), 0.68, 1.16)
        if signature is not None:
            from desktop.motion_signature import amplitude

            gain = amplitude(original - centre, fps, onset, envelope, model.overall)
        if model.overall >= 25.0:
            gain = np.minimum(gain, 1.0)
        target = centre + (original - centre) * gain
    else:
        if signature is None and forecast is None:
            wave = waves[1 + int(x[0]), : len(hz)]
        else:
            phase = np.cumsum(np.interp(t, AGE, rate)) / fps + 0.25 * int(x[0])
            wave = np.interp((phase % 1) * 64, np.arange(65), model.template)
        target = centre + wave * envelope
    amount = min(1.0, strength) * ramp((t - onset) / 0.16) * ramp((72 - abs(centre)) / 42)
    amount *= min(1.0, model.active / 5.0)
    if forecast is not None:
        # Retain the original phase. A measured quiet window must not be
        # filled by a new oscillator or shift the pitch center.
        gate = np.interp(t, AGE, ramp((activity - .10) / .50))
        if not preserve:
            target = centre + (target - centre) * gate
        else:
            target = centre + (target - centre) * (.75 + .25 * gate)
    merged = original + amount * (target - original)
    profile = getattr(player, "level_profile", None)
    correction = None
    if style in ("label_factor61", "label_intent60", "label_grace60"):
        profile = getattr(player, "intent_profile", profile)
    if (style in ("label_shape59", "label_factor61", "label_intent60", "label_grace60") and forecast is not None and profile is not None
            and fps == 250 and len(merged) >= 300):
        from desktop.gesture_shape import calibrate
        merged, correction = calibrate(merged, centre, amount, t, profile)
    out = np.where(amount > 0, nominal * np.exp2(merged / 1200), hz)
    g.linked = dict(
        getattr(g, "linked", None) or {},
        evolution_depth=depth.round(4).tolist(),
        evolution_rate=rate.round(4).tolist(),
        evolution_preserve=preserve,
        evolution_context=model.confidence if use_history else 0.0,
    )
    if signature is not None:
        g.linked["signature_mode"] = style
        g.linked["signature_offset"] = [signature.depth.offset, signature.rate.offset]
    if forecast is not None:
        g.linked["activity"] = activity.round(3).tolist()
    if correction is not None:
        g.linked["periodic_gain"] = correction.round(4).tolist()
    return (out, *ctl[1:])
