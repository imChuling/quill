"""Optional second look at B. No source PCM, receiver identity or score lookahead."""

from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter1d
from neural.perform import FPS
from desktop.boundary import ramp
from desktop.held_actions import HeldActions
from desktop.sustain_motion import evolve, turns
from desktop.labels import coupling


@dataclass(frozen=True)
class Cycle:
    frequency: float
    depth: float
    start: float
    period: np.ndarray
    score: float


def corroborate(fine, coarse):
    """Search for a returning contour in two differently estimated F0 tracks.

    Inputs are aligned cents sampled at the control clock. Test agreement
    *within* each voiced span, keeping missing frames on the original clock.
    """
    f, c = np.asarray(fine, float), np.asarray(coarse, float)
    if f.ndim != 1 or f.shape != c.shape or len(f) < round(0.38 * FPS):
        return
    valid = np.isfinite(f) & np.isfinite(c)
    # Do not use an interpolated phase across a dropout or a split note.
    valid[: round(0.065 * FPS)] = False
    valid[-round(0.045 * FPS) :] = False
    changes = np.flatnonzero(np.diff(np.r_[False, valid, False]))
    best = None
    for lo, hi in changes.reshape(-1, 2):
        for length in (round(0.76 * FPS), round(0.52 * FPS), round(0.36 * FPS)):
            if hi - lo < length:
                continue
            for a in np.unique(
                np.r_[np.arange(lo, hi - length, round(0.105 * FPS)), hi - length]
            ):
                z = np.stack((f[a : a + length], c[a : a + length]))
                if np.ptp(z[0]) > 174 or np.max(abs(np.diff(z[0]))) > 19:
                    continue
                # Suppress glides and slow drift. A melody step should not
                # become a vibrato even if the two trackers agree on it.
                trend = gaussian_filter1d(z, 0.070 * FPS, axis=1)
                if np.ptp(trend[0]) > 50:
                    continue
                band = gaussian_filter1d(z, 0.009 * FPS, axis=1) - trend
                band -= band.mean(axis=1, keepdims=True)
                mag = np.linalg.norm(band, axis=1)
                x, y = band / np.maximum(1.0e-8, mag[:, None])
                agreement = x @ y
                if agreement < 0.72 or not 0.44 * mag[0] < mag[1] < 1.75 * mag[0]:
                    continue
                spectra = np.abs(np.fft.rfft(band * np.hanning(length), n=512))
                freq = np.fft.rfftfreq(512, 1 / FPS)
                peak = freq[np.argmax(spectra, axis=1)]
                if abs(peak[0] - peak[1]) > 0.7 or not 3.6 <= peak[0] <= 8.6:
                    continue
                period = round(FPS / peak[0])
                if length < 2.3 * period:
                    continue
                u, v = x[:-period], x[period:]
                recur = u @ v / max(1.0e-8, np.linalg.norm(u) * np.linalg.norm(v))
                if recur < 0.64:
                    continue
                # Fold multiple measured cycles, retaining phase asymmetry.
                n = length // period
                samples = band[0, : n * period].reshape(n, period)
                depth = np.ptp(samples, axis=1) / 2
                if min(depth) < 5.5 or min(depth) < 0.42 * max(depth):
                    continue
                folded = samples.mean(axis=0)
                folded -= np.linspace(0, folded[-1] - folded[0], period)
                folded -= folded.mean()
                half = float(np.ptp(folded) / 2)
                if not 7.0 <= half <= 64:
                    continue
                score = agreement * recur * min(1.0, length / (3.2 * period))
                if best is None or score > best.score:
                    best = Cycle(FPS / period, half, a / FPS, folded, score)
    return best if best is not None and best.score >= 0.50 else None


def evidence(p, row):
    ref = getattr(p.bank, "reference", None)
    fine = p.fine_pitch.get(row)
    if (
        fine is None
        or ref is None
        or not 0.001 <= getattr(ref, "pitch_hop", 0) <= 0.012
    ):
        return
    hz = np.asarray(getattr(ref, "hz", []), float).reshape(-1)
    if len(hz) < 4:
        return
    meta = p.bank.meta[row]
    t = meta["t_on"] + np.arange(len(fine)) / FPS
    coarse = np.interp(
        t / ref.pitch_hop, np.arange(len(hz)), hz, left=np.nan, right=np.nan
    )
    cents = 1200 * np.log2(np.where(coarse > 35, coarse, np.nan) / 440)
    return corroborate(fine, cents)


def occupied(hz):
    # Inspect the pre-scheduled pitch template only. No rendered data.
    x = hz[round(0.28 * FPS) : round(1.04 * FPS)]
    if len(x) < 0.52 * FPS or np.min(x) <= 0:
        return False
    y = 1200 * np.log2(x.astype(float) / x[0])
    # A jump or drift is not a returning turn.
    if np.ptp(y) > 115:
        return False
    t = np.arange(len(x)) - (len(x) - 1) / 2
    y -= y.mean() + t * ((y @ t) / (t @ t))
    h = np.abs(np.fft.rfft(y * np.hanning(len(y)), n=512))
    k = h.argmax()
    if not 3.6 <= k * FPS / 512 <= 8.6 or 4 * h[k] / len(y) < 7:
        return False
    lag = round(512 / k)
    a, b = y[:-lag], y[lag:]
    return bool(a @ b > 0.60 * max(1e-9, np.linalg.norm(a) * np.linalg.norm(b)))


class Expanded(HeldActions):
    """Keep the confident first opportunity. Recovered turns may enter later."""

    def __init__(self, original):
        # Share only read-only evidence, never mutate the 0.65 dictionary.
        self.__dict__.update(vars(original))
        self.original = original

    def sustain(self, q, w, hz, pitch, strength):
        if not self.added_rows or occupied(hz):
            return self.original.sustain(q, w, hz, pitch, strength)
        rate = float((w @ self.positive + 3 * self.rate) / (w @ self.risk + 3))
        _, first = self.original.sustain(q, w, hz, pitch, strength)
        if first is not None:
            return rate, first
        # Reserve late entries for a supported context, after the time
        # at which a short note would normally already have ended.
        options = [
            j for j in self.supported if j not in self.original.waves and w[j] >= 0.30
        ]
        if not options or rate < 0.13 or q.balance + 1.5 * rate < -0.34:
            return rate, None
        j = max(
            options,
            key=lambda i: w[i]
            * self.supported[i].score
            * (0.62 if self.rows[i] == q.last_wave else 1.0),
        )
        delay = float(
            np.clip(
                0.39
                + 0.36 * self.age
                + 0.24 * self.waves[j][2]
                - 0.17 * rate
                + 0.16 * max(0.0, -q.balance),
                0.42,
                0.82,
            )
        )
        return self.realize_turn(j, delay, rate, hz, pitch, strength)


def extended(p):
    """New ephemeral dictionary sharing the immutable 0.65 observations."""
    old = p.held_actions
    h = Expanded(old)
    h.paths = level_paths(p, old.rows)
    h.waves = dict(old.waves)
    h.supported = {}
    h.ripples = {}
    ref = getattr(p.bank, "reference", None)
    for j, row in enumerate(h.rows):
        if h.lengths[j] < 0.46:
            continue
        event = evidence(p, row)
        if event is None:
            continue
        h.supported[j] = event
        raw = p.fine_pitch[row]
        if j not in old.waves:
            pairs = turns(raw, event.frequency)
            wave = evolve(event.period, pairs, round(6.15 * FPS))
            peak = min(37.0, event.depth)
            wave = wave * (peak / event.depth)
            h.waves[j] = (
                np.clip(wave, -41.0, 41.0),
                event.frequency,
                min(0.65, event.start),
            )
        if not 0.001 <= getattr(ref, "level_hop", 0) <= 0.05:
            continue
        t = p.bank.meta[row]["t_on"] + np.arange(len(raw)) / FPS
        db = np.interp(
            (t - ref.level_start) / ref.level_hop,
            np.arange(len(ref.levels)),
            ref.levels,
        )
        beta = coupling(raw, db, event.frequency)
        if beta is not None:
            h.ripples[int(row)] = beta
    h.added_rows = {int(h.rows[j]) for j in h.waves if j not in old.waves}
    h.positive = np.isin(np.arange(len(h.rows)), list(h.waves))
    h.risk = old.risk | h.positive
    h.rate = float(h.positive.sum() / max(1, h.risk.sum()))
    return h


def level_paths(p, rows):
    """Per-event dB changes, with the attack and release excluded."""
    r = getattr(p.bank, "reference", None)
    if r is None or not 0.001 <= getattr(r, "level_hop", 0) <= 0.05:
        return {}
    raw = np.asarray(r.levels, float)
    if raw.ndim != 1 or not len(raw) or not np.isfinite(raw).all():
        return {}
    sm = gaussian_filter1d(raw, 0.026 / r.level_hop)
    floor = np.percentile(sm, 80) - 24
    paths = {}
    onset = sorted(m["t_on"] for m in p.bank.meta)
    for row in rows:
        m = p.bank.meta[row]
        a = m["t_on"]
        end = np.searchsorted(onset, a, side="right")
        duration = min(m["dur"], 1.5, onset[end] - a if end < len(onset) else 1.5)
        if not 0.184 < duration:
            continue
        t = np.arange(round((duration - 0.025) * FPS)) / FPS
        ix = (t + a - r.level_start) / r.level_hop
        x = np.interp(ix, np.arange(len(sm)), sm)
        anchor = np.mean(x[round(0.072 * FPS) : round(0.116 * FPS)])
        if anchor < floor or ix[-1] >= len(sm):
            continue
        end = np.flatnonzero((t > 0.12) & (x < max(floor - 5, anchor - 13)))
        if len(end):
            x = x[: end[0]]
            t = t[: end[0]]
        if len(t) < 0.15 * FPS:
            continue
        # Relative energy only. Smoothly yield to the scheduled tail.
        shape = np.clip(x - anchor, -9.0, 6.0)
        fade = ramp((t - 0.062) / 0.062) * ramp((t[-1] - t) / min(0.14, 0.3 * t[-1]))
        paths[int(row)] = (shape, fade)
    return paths


def develop(model, p, g, hz, key, amount, pulsed):
    """Couple the selected B movement to the receiving key, never vice versa."""
    if (
        not amount
        or getattr(g, "fall_db_s", 0)
        or getattr(g, "local_kind", None) == "impact"
    ):
        return
    strength = min(1.0, amount)
    trace = getattr(g, "held_trace", {})
    link = getattr(g, "linked", None) or {}
    row = link.get("unified_row", link.get("row", p.row))
    old = getattr(g, "tech_vibrato", None)
    wave = trace.get("wave", old[0] if old else None)
    chosen = wave if wave in model.paths and not pulsed else row
    if chosen not in model.paths:
        chosen = p.row
    if chosen not in model.paths:
        return
    shape, fade = model.paths[chosen]
    b = g.boundary
    n = min(len(b.goal), len(hz), len(shape))
    if n < 0.15 * FPS:
        return
    # Correct the residual only. Phrasing and 0.65 continuation already
    # own some of the requested movement, especially in the attack.
    db = np.asarray(b.goal[:n], float)
    anchor = db[round(0.072 * FPS) : round(0.116 * FPS)].mean()
    if anchor < -31 or not np.isfinite(db).all():
        return
    u = fade[:n]
    delta = 2.3 * np.tanh((shape[:n] - (db - anchor)) / 3.6) * u
    drive = shape[:n].copy()
    ripple = model.ripples.get(wave) if wave is not None else None
    if ripple is not None and not pulsed:
        start = trace.get("start", link.get("turn_begin", 0.26))
        rate = trace.get("hz", old[1] if old else 5.0)
        c = 1200 * np.log2(np.maximum(1, hz[:n]) / (440 * 2 ** ((key - 69) / 12)))
        v = c - gaussian_filter1d(c, 0.062 * FPS)
        prediction = v * ripple[0] + np.gradient(v) * ripple[1] * FPS / (
            2 * np.pi * rate
        )
        oscillation = np.tanh(prediction) * ramp((np.arange(n) / FPS - start) / 0.10)
        drive += oscillation
        # Avoid counting level ripple already present in a measured contour.
        if "wave" in trace:
            delta += 0.52 * oscillation * u
    delta = np.minimum(delta, 1.45 * ramp((db + 30) / 10))
    b.goal = b.goal.copy()
    b.goal[:n] = np.clip(db + strength * delta, -48.0, 11.0)
    # Include the relative onset strength, preserving the user's dynamics.
    # A smooth offset fades back to the existing long-key response.
    movement = (strength * u * np.tanh(drive / 5.0)).astype(np.float32)
    g.action_drive = movement
    g.action_report = dict(
        row=int(chosen),
        ripple=ripple is not None,
        recovered=bool(wave is not None and wave in model.added_rows),
        change=float(np.max(abs(delta)) * strength),
        effort=float(np.ptp(movement)),
    )


def color(order, trust, force, beta):
    """Restore supported intra-note contrasts after static T projection.

    Operates on already active T harmonics only. The caller normalizes their
    power and adjusts DDSP amplitude. No noise bands or phases are changed.
    """
    import torch

    n = min(len(force), order.shape[1])
    if n == 0:
        return order
    active = order[:, :n]
    direction = active / active.norm(dim=-1, keepdim=True).clamp_min(1.0e-8)
    confidence = (trust[:, :n] * 1.45).clamp(0.0, 1.0)
    support = (direction / 0.080).clamp(0.0, 1.0)
    x = torch.as_tensor(force[:n], dtype=order.dtype, device=order.device)[
        None, :, None
    ]
    # beta is fitted per T on pitch-centered 9 dB excursions.
    tilt = beta[None, None, :] * confidence * support
    corrected = active * torch.exp2((0.49 * tilt * x).clamp(-2.7, 2.7) / 6.0206)
    return (
        torch.cat((corrected, order[:, n:]), dim=1) if n < order.shape[1] else corrected
    )
