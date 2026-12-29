"""Realise one measured gesture at a time on the existing Solo control bus.

B owns relative pitch and energy. Only the confidence in the additional
attack correction belongs to the receiver. No recording is read at key-down.
"""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d

from desktop.boundary import ramp
from neural.perform import FPS


@dataclass(frozen=True)
class Turn:
    period: int
    start: int
    depth: float
    motion: np.ndarray
    quality: float


def turns(raw):
    """Find consecutive returning turns in a possibly wider captured movement.

    Use the measured waveform between returns, including its asymmetry.
    A single scoop, slow drift, jump or alternating note steps are insufficient.
    """
    x = np.asarray(raw, dtype=float)
    if x.ndim != 1 or len(x) < round(0.38 * FPS) or not np.isfinite(x).all():
        return
    from scipy.signal import find_peaks

    clean = gaussian_filter1d(x, 0.008 * FPS)
    wave = clean - gaussian_filter1d(clean, 0.067 * FPS)
    best = None
    for sign in (1, -1):
        peaks = find_peaks(sign * wave, prominence=9, distance=0.095 * FPS)[0]
        peaks = peaks[(peaks >= 0.04 * FPS) & (peaks < len(x) - 0.035 * FPS)]
        for a, b, c in zip(peaks, peaks[1:], peaks[2:]):
            period = int(round((c - a) / 2))
            if not 3.6 <= FPS / period <= 8.7 or abs((b - a) / (c - b) - 1) > 0.21:
                continue
            part = x[a : c + 1]
            if np.ptp(part) > 225 or np.max(abs(np.diff(part))) > max(12.0, 0.21 * np.ptp(part)):
                continue

            def cycle(left, right):
                sig = np.interp(np.linspace(left, right, period + 1), np.arange(len(x)), wave)
                sig -= np.linspace(sig[0], sig[-1], len(sig))
                return sig[:-1] - np.mean(sig[:-1])

            u, v = cycle(a, b), cycle(b, c)
            lo, hi = sorted((np.ptp(u), np.ptp(v)))
            if lo < 14 or lo < 0.56 * hi:
                continue
            similarity = (u @ v) / max(1.0, np.linalg.norm(u) * np.linalg.norm(v))
            if similarity < 0.83:
                continue
            score = similarity - 0.23 * abs(np.log(lo / hi)) - 0.10 * abs((b - a) / (c - b) - 1)
            if best is not None and score <= best.quality:
                continue
            template = (u + v) * 0.5
            depth = float(np.ptp(template) / 2)
            # Crossfade the recorded cycles into a continuation at the
            # measured phase. Include the original development into the turn.
            k = np.arange(c)
            smooth = template[(k - c) % period]
            lead = wave[:c] + ramp((k - b) / (c - b)) * (smooth - wave[:c])
            best = Turn(period, int(a), depth, np.r_[lead, template], float(score))
    return best


def index(player):
    """An optional cache of relative contours, keyed only by B row."""
    out = {}
    for row, x in player.fine_pitch.items():
        if player.bank.meta[row].get("art") != 1:
            continue
        event = turns(x)
        if event is not None:
            out[row] = event
    return out


def ripple(g, ctl, player, key, d, strength):
    """Retain the phrase centre but give a selected turn its own phase slot."""
    if (
        getattr(g, "local_kind", None) != "sustain"
        or not getattr(g, "linked", None)
        or d.manual
        or strength <= 0
        or ctl[2] != FPS
    ):
        return ctl
    cache = getattr(player.motion_index, "turns", {})
    chosen = d.wave
    row = chosen if chosen is not None else g.linked["row"]
    turn = cache.get(row)
    # A wide gesture screened out by the narrow vocabulary can be recovered
    # only on its own labelled row. Never add a turn to a straight example.
    if chosen is None and (turn is None or turn.depth < 34 or turn.quality < 0.85):
        return ctl
    wave = player.techniques.waves.get(row)
    selected = chosen is not None and wave is not None
    if not selected and turn is None:
        return ctl
    if selected:
        depth = min(35.0, d.depth * min(strength, 1.5))
        if turn is not None and abs(FPS / turn.period - wave.rate) > 0.8:
            turn = None
    else:
        # Wide, independently corroborated cycles can exceed the narrow
        # vocabulary. Keep their measured depth inside the live pitch guard.
        depth = min(72.0, turn.depth * min(strength, 1.0))
    if depth < 3:
        return ctl
    if turn is not None:
        curve = turn.motion
        period = turn.period
        onset = turn.start / FPS
    else:
        curve = np.r_[wave.entry, wave.cycle]
        period = len(wave.cycle)
        onset = len(wave.entry) / FPS
    if period < 2 or not np.isfinite(curve).all():
        return ctl
    start = max(0.064 if g.previous < 0 else 0.105, d.delay if selected else 0.10)
    if hasattr(g, "tech_slide"):
        start = max(start, g.tech_slide[1] + 0.05)
    if d.scoop is not None:
        start = max(start, 0.18)
    hz = np.asarray(ctl[0])
    nominal = 440 * 2 ** ((key - 69) / 12)
    t = np.arange(len(hz)) / FPS
    # The original lead-in already contains the onset delay. Avoid adding
    # that delay to the policy delay, especially on short connected keys.
    pos = np.arange(len(hz)) - round(max(0, start - onset) * FPS)
    pos = np.maximum(0, pos)
    end = len(curve) - period
    pos = np.where(pos < end, pos, end + (pos - end) % period)
    gain = depth / max(1.0, np.ptp(curve[-period:]) * 0.5)
    # Once the attack has passed, favour the observed pair of returning
    # turns over the (possibly non-periodic) source lead-in. Match their
    # phase at the measured second peak and retain amplitude development.
    motion = curve[pos]
    if turn is not None:
        cycle = curve[-period:]
        periodic = cycle[(pos - end) % period]
        rms = np.sqrt(gaussian_filter1d(curve**2, period * 0.32))
        development = (rms[pos] / max(1.0, np.sqrt(np.mean(cycle**2)))).clip(0.60, 1.15)
        motion = motion + 0.65 * (periodic * development - motion) * ramp((t - start) / 0.075)
    bend = np.clip(motion * gain, -depth * 1.25, depth * 1.25)
    base = 1200 * np.log2(hz / nominal)
    centre = gaussian_filter1d(base, 0.085 * FPS, mode="nearest")
    # Keep the note trend without folding a previous slide into the body.
    centre = np.clip(centre, -10, 10)
    amount = ramp((t - start) / 0.064) * min(1.0, strength)
    limit = 35.0 if selected else 75.0
    out = base + amount * ((centre + bend).clip(-limit, limit) - base)
    g.tech_vibrato = (int(row), float(FPS / period), float(depth))
    g.linked.update(
        turn_row=int(row),
        turn_begin=round(start, 4),
        recovered=not selected,
        measured_turn=turn is not None,
    )
    return (nominal * np.exp2(out / 1200), *ctl[1:])


def connection(audio, sr, g, join):
    """Check the actual incoming rendered level against a requested dip.

    Only the current note's first buffer is needed. Leave the previous voice
    alone. Limit upward gain on weak, noisy or already loud attacks.
    """
    if not getattr(g, "fidelity_join", False) or len(g.boundary.goal) < 0.3 * FPS:
        return
    depth = g.tech_join[1]
    j = round(sr * join)
    hop = round(sr * 0.005)
    width = round(sr * 0.020)
    if len(audio) < round(sr * 0.139) or j < hop:
        return
    power = audio[: round(sr * 0.139)].astype(float) ** 2
    sums = np.r_[0, np.cumsum(power)]
    starts = np.arange(j - hop, len(power) - width, hop)
    levels = 10 * np.log10((sums[starts + width] - sums[starts]).clip(min=1e-12) / width)
    body = float(np.median(levels[starts >= 0.083 * sr]))
    valley = float(np.min(levels[starts < 0.051 * sr]))
    if min(valley, body) < -53 or not np.isfinite(body - valley):
        return
    expected = g.boundary.goal
    # Local mid-note level forecast, independent of the played key duration.
    drift = np.median(expected[round(0.16 * FPS) : round(0.30 * FPS)]) - np.median(
        expected[round(0.085 * FPS) : round(0.125 * FPS)]
    )
    # The outgoing note provides the other half of a connection. Use
    # only the already elapsed portion of its planned envelope.
    reference = float(np.median(expected[round(0.16 * FPS) : round(0.30 * FPS)]))
    prior = getattr(g, "prior_db", reference)
    error = body - valley + np.clip(drift, -2, 3) + 0.5 * np.clip(prior - reference, -5, 5) - depth
    confidence = np.clip((10 - depth) / 5.0, 0.18, 1.0)
    gain = float(np.clip(0.71 * error, -1.1, 2.45)) * min(1.0, g.boundary.strength) * confidence
    seg = audio[: round(0.105 * sr)]
    if gain > 0:
        gain = min(gain, max(0.0, 20 * np.log10(0.88 / max(1e-6, np.max(abs(seg))))))
    t = np.arange(len(seg)) / sr
    taper = ramp(t / 0.014) * (1 - ramp((t - 0.041) / 0.064))
    seg *= np.exp2(taper * gain / 6.0206)
    g.linked["dip_trim_db"] = round(gain, 4)


def glide(event, ref):
    """Recover the outer shoulders of an already corroborated slide.

    Re-anchor a pitch-centred window on measured plateaus. Small reversals
    are pooled with their neighbours rather than rectified into early arrival.
    """
    if event.span is None or abs(event.step) < 0.68:
        return
    hop = ref.pitch_hop
    j = round(event.time / hop)
    width = round(0.119 / hop)
    if j < width or j + width >= len(ref.hz):
        return
    hz = ref.hz[j - width : j + width + 1]
    if not np.all(np.isfinite(hz) & (hz > 30)):
        return
    u = (69 + 12 * np.log2(hz / 440) - event.source) / event.step
    z = gaussian_filter1d(u.astype(float), 0.007 / hop)
    if np.ptp(z[:4]) > 0.24 or np.ptp(z[-4:]) > 0.24 or abs(z[0]) > 0.18 or abs(z[-1] - 1) > 0.18:
        return
    a = np.flatnonzero((np.arange(len(z)) < width) & (z < 0.06))
    b = np.flatnonzero((np.arange(len(z)) > width) & (z > 0.94))
    if not len(a) or not len(b):
        return
    left = max(0, int(a[-1]) - 1)
    right = min(len(z) - 1, int(b[0]) + 1)
    span = (right - left) * hop
    if not 0.046 <= span <= 0.218 or abs(span - event.width) > 0.068:
        return
    x = z[left : right + 1].clip(0, 1)
    x = 0.5 * (np.maximum.accumulate(x) + np.minimum.accumulate(x[::-1])[::-1])
    x = (x - x[0]) / (x[-1] - x[0])
    k = round(span * FPS)
    candidate = 1 - np.interp(np.linspace(0, 1, k + 1), np.linspace(0, 1, len(x)), x)
    # On a narrow interval a single quantised tracker step can move an
    # endpoint a long way. Compare both curves against the full event on
    # the original clock; choose the expanded curve only with real support.
    if len(event.span) > 1 and np.ptp(event.span) > 0.5:
        t = (np.arange(len(u)) + j - width) * hop - event.time
        mask = abs(t) < 0.095

        def loss(path):
            time = np.arange(len(path)) / FPS
            mid = np.interp(0.5, 1 - path, time)
            pred = np.interp(t[mask] + mid, time, 1 - path)
            return np.mean(abs(pred - u[mask]))

        if loss(candidate) + 0.006 / abs(event.step) >= loss(event.span):
            return
    return candidate


def refine(router, player):
    # Keep the legacy index untouched. Store controls only, no raw audio.
    router.turns = index(player)
    router.shoulders = {}
    for event in router.slides:
        path = glide(event, player.bank.reference)
        if path is not None:
            router.shoulders[event.time] = path


def guarded_attack(profile):
    """How much of the extra attack colour is supported by held-out notes?"""
    if not isinstance(profile, dict):
        return 0.0
    value = profile.get("attack_support")
    if not isinstance(value, (float, int)) or not 0 <= value <= 1:
        return 0.0
    # The time-only envelope estimate is itself informative. Do not erase
    # the previous response entirely when the incremental gain is uncertain.
    count = profile.get("notes")
    if isinstance(count, int) and 0 < count < 8:
        return 1.0
    return 0.40 + 0.60 * float(value)


def protect(g, support):
    if not hasattr(g, "phase_response"):
        return
    from desktop.acoustics import FPS as rate
    import torch

    delta = g.phase_response
    t = np.arange(len(delta)) / rate
    scale = support + (1 - support) * ramp((t - 0.092) / 0.09)
    g.phase_response = delta * torch.as_tensor(scale[:, None], dtype=delta.dtype)
    g.linked["attack_support"] = support


def attack_support(data):
    """Out-of-fold gain over a static body for the first ~100 ms of a note."""
    from desktop.phase_response import estimate

    if data is None:
        return 0.0
    ids, x, y, w = data
    if len(np.unique(ids)) < 8:
        return 0.0
    # x[:,0] = exp(-t/.072) - exp(-.18/.072).
    onset = x[:, 0] > 0.15
    gain = []
    for k in range(4):
        keep = ids % 4 != k
        pred = x @ estimate(x[keep], y[keep], w[keep])
        for i in np.unique(ids[~keep]):
            a = (ids == i) & onset
            mass = w[a].sum()
            if mass > 0:
                gain.append(float(np.sum(w[a] * (abs(y[a]) - abs(y[a] - pred[a]))) / mass))
    if len(gain) < 6:
        return 0.0
    g = np.clip(gain, -3.0, 3.0)
    lower = np.mean(g) - np.std(g) / np.sqrt(len(g))
    return round(float(np.clip(lower / 0.48, 0.0, 1.0)), 4)
