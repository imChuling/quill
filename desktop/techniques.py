"""Capture-derived pitch gestures for the Native DDSP keyboard.

Fitting runs on the existing behavior loader. All cached data are relative
controls, never the recording, MIDI pitches, or receiver-dependent state.
"""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from desktop.boundary import ramp
from desktop.local_drive import MODES as LOCAL_MODES
from neural.perform import FPS

KEY_LABELS = ("plain", "vibrato", "slide", "legato", "both", "auto")
LABEL_MODES = tuple("label_" + name for name in KEY_LABELS) + ("label_keys", "label_energy", "label_envelope", "label_drive", "label_shape")
LABEL_MODES += LOCAL_MODES
MODES = ("off", "capture", "legato", "slide", "interpret", "perform", "inflect") + LABEL_MODES


@dataclass(frozen=True)
class Wave:
    row: int
    entry: np.ndarray
    cycle: np.ndarray
    rate: float


def periodic(row, raw):
    """Accept two consecutive, similarly shaped cycles, excluding edge spill."""
    x = np.asarray(raw, dtype=float)
    if x.ndim != 1 or len(x) < 0.40 * FPS or not np.isfinite(x).all():
        return None
    centre = x[round(0.06 * FPS) : -round(0.06 * FPS)]
    if np.ptp(np.percentile(centre, [5, 95])) > 95:
        return None
    wave = gaussian_filter1d(x, 0.012 * FPS) - gaussian_filter1d(x, 0.072 * FPS)
    peaks = find_peaks(wave, prominence=7.0, distance=int(0.10 * FPS))[0]
    peaks = peaks[(peaks >= 0.045 * FPS) & (peaks < len(x) - 0.042 * FPS)]
    best = None
    for a, b, c in zip(peaks, peaks[1:], peaks[2:]):
        period = (c - a) / 2.0
        if not 3.5 <= FPS / period <= 9.0 or abs((b - a) / (c - b) - 1) > 0.24:
            continue
        turns = []
        for lo, hi in ((a, b), (b, c)):
            # Resample only within a single cycle to align its endpoints.
            t = np.linspace(lo, hi, round(period) + 1)
            z = np.interp(t, np.arange(len(x)), wave)
            z -= np.linspace(z[0], z[-1], len(z))
            turns.append(z[:-1] - z[:-1].mean())
        u, v = turns
        if min(np.ptp(u), np.ptp(v)) < 9:
            continue
        score = np.corrcoef(u, v)[0, 1] - 0.3 * abs(np.log(np.ptp(u) / np.ptp(v)))
        if score < 0.60 or (best and score <= best[0]):
            continue
        best = score, a, b, (u + v) * 0.5
    if not best:
        return None
    _, a, b, cycle = best
    # Keep the actual lead-in and bloom. Phase-lock the continuation at
    # the second peak. No playback-rate change for short or long MIDI keys.
    entry = wave[:b].copy()
    phase = (np.arange(b) - b) % len(cycle)
    fade = ramp((np.arange(b) - a) / (b - a))
    entry += fade * (cycle[phase] - entry)
    entry *= ramp(np.arange(b) / (0.055 * FPS))
    return Wave(row, entry, cycle, FPS / len(cycle))


def glide_time(curve, duration):
    """Screen slide labels before using the existing score-anchored renderer."""
    x = np.asarray(curve, dtype=float)
    if x.shape != (48,) or not np.isfinite(x).all() or duration < 0.15:
        return None
    delta = x - np.median(x[:3])
    travel = np.median(delta[24:40])
    if not 50 <= abs(travel) <= 400:
        return None
    progress = delta / travel
    hit = np.flatnonzero(progress >= 0.90)
    if not len(hit) or not 7 <= hit[0] <= 30:
        return None
    # A single pitch step is not a recorded portamento.
    middle = progress[: hit[0]]
    if (
        np.sum((middle > 0.10) & (middle < 0.90)) < 3
        or np.max(np.abs(np.diff(progress[: hit[0] + 1]))) > 0.62
    ):
        return None
    return float(np.clip(hit[0] * duration / 47.0, 0.05, 0.20))


@dataclass(frozen=True)
class Slide:
    row: int
    span: np.ndarray
    detail: np.ndarray
    duration: float


def slide_template(player, row, duration):
    # Factor the actual Quill renderer into its MIDI interval and residual
    # using opposite test intervals. Both paths use the same source row.
    n = max(round(0.3 * FPS), round(min(1.5, duration) * FPS) - round(0.12 * FPS))

    def offset(prev):
        hz = player._trajectory_pitch(row, 69, prev, 2, 1.0, n)
        return 1200 * np.log2(hz / 440.0)

    up, down = offset(65), offset(73)
    span = np.clip((down - up) / 800.0, 0.0, 1.0)
    detail = ((up + down) * 0.5).clip(-40.0, 40.0)
    finish = np.flatnonzero(span <= 0.001)
    if not len(finish) or span[0] < 0.98 or not np.isfinite(detail).all():
        return None
    # Use the recording's time to settle, not the arbitrary live buffer length.
    t = np.arange(n) / FPS
    detail *= 1.0 - ramp((t - 0.20) / 0.08)
    return Slide(row, span, detail, float(finish[0] / FPS))


class Techniques:
    def __init__(self, player):
        self.waves = {}
        self.slides = {}
        self.joins = {}
        phrase = player.phrase
        for row in phrase.order:
            if row in phrase.quiet or row in phrase.lead_in:
                continue
            meta = player.bank.meta[row]
            label = meta.get("art", 0)
            if label == 1 and row in player.motion:
                raw = player.fine_pitch.get(row, player.motion[row][0] * 1200.0)
                wave = periodic(row, raw)
                if wave is not None and len(self.waves) < 64:
                    self.waves[row] = wave
            if (
                label == 2
                and len(self.slides) < 64
                and glide_time(player.bank.trajectories[row, 0], meta["dur"])
                is not None
            ):
                slide = slide_template(player, row, meta["dur"])
                if slide is not None:
                    self.slides[row] = slide
            if row in phrase.edges:
                dip, rise, _ = phrase.edges[row]
                if dip < 10.0 and np.isfinite(rise) and len(self.joins) < 128:
                    self.joins[row] = (float(dip), float(rise))
        self.summary = dict(
            vibrato=len(self.waves), slide=len(self.slides), legato=len(self.joins)
        )

    def choose(self, bank, pool, row, interval):
        # No absolute pitch, no future duration. Keep the selected row when
        # suitable. Otherwise find a related gesture within this same capture.
        if row in pool:
            return row
        level = bank.meta[row]["level_db"]

        def cost(i):
            m = bank.meta[i]
            return abs(np.log(max(0.10, m["dur"]) / interval)) + 0.06 * abs(
                m["level_db"] - level
            )

        return min(pool, key=cost)


def active(bridge, trained, player):
    return (
        getattr(bridge, "_technique_mode", "off") in MODES[1:]
        and getattr(trained, "native", None)
        and getattr(trained, "detail", False)
        and getattr(trained, "expressive_detail", False)
        and getattr(player, "techniques", None) is not None
        and bridge._expressive_keys
        and bridge._follow_take
        and bridge._live_ready
        and getattr(bridge, "_live_gain", 1.0) > 0
        and getattr(bridge, "_voice_mode", "solo") != "poly"
    )


def automatic(bridge, art, key, prev, now):
    """Automatic keyboard decisions only. Explicit score labels take priority."""
    p = bridge._live_player
    if (
        art not in ("slide", "legato")
        or prev < 0
        or key == prev
        or not active(bridge, bridge._trained, p)
    ):
        return None
    mode = bridge._technique_mode
    if mode == "legato" or not p.techniques.slides:
        return "legato"
    if mode == "slide":
        return "slide"
    # In Capture, only supported, overlapping leaps. Avoid sliding an octave
    # on a register change or repeating it through every fast passage.
    if art == "slide" and abs(key - prev) <= 9 and p.last_on is not None:
        if now - p.last_on >= 0.18:
            return "slide"
    return "legato"


@dataclass(frozen=True)
class Connected:
    depth: float
    rise: float
    strength: float

    def plan(self, gesture, fps):
        """Release excessive attenuation before shaping the synthesized attack.

        A row chosen for its phrase accent can be detached. Preserve the
        accent, but suppress that row's conflicting dead air on joined keys.
        Leave the decoder drive and the past key untouched.
        """
        goal = gesture.boundary.goal
        t = np.arange(len(goal)) / fps
        body = goal[(t >= 0.085) & (t < 0.145)]
        if not len(body):
            return
        gesture.join += (0.020 - gesture.join) * self.strength
        dip = self.depth * (1 - ramp((t - gesture.join) / self.rise))
        floor = np.median(body) - dip
        weight = (1 - ramp((t - 0.060) / 0.050)) * self.strength
        goal += weight * np.clip(floor - goal, 0.0, 13.0)

    def realize(self, audio, sr, join):
        """Bound the incoming valley and follow the measured recovery time."""
        begin = round(sr * join)
        body = audio[round(0.08 * sr) : round(0.10 * sr)]
        early = audio[begin : begin + round(0.018 * sr)]
        if not len(body) or not len(early):
            return
        a, b = float(early @ early) / len(early), float(body @ body) / len(body)
        if min(a, b) < 1.0e-6:
            return
        dip = 10.0 * np.log10(b / a)
        # A connected attack should neither disappear nor surge. Never
        # reconstruct silence by boosting the noise floor.
        delta = np.clip((dip - self.depth) * self.strength, -3.0, 4.0)
        part = audio[: round(0.10 * sr)]
        if delta > 0:
            delta = min(
                delta, max(0.0, 20.0 * np.log10(0.90 / max(np.max(abs(part)), 1.0e-6)))
            )
        t = np.arange(len(part)) / sr
        window = ramp(t / 0.011) * (
            1 - ramp((t - join - 0.005) / np.clip(self.rise * 1.65, 0.026, 0.068))
        )
        part *= np.exp2(delta * window / 6.0206)


def transfer(bridge, player, gesture, ctl, key, label, strength):
    """Intersect the requested technique with the donor's supported controls."""
    bank = player.techniques
    row = player.row
    interval = float(np.clip(gesture.boundary.interval, 0.12, 1.2))
    fps = ctl[2]
    prev = gesture.previous
    mode = bridge._technique_mode
    if prev >= 0 and bank.joins:
        i = bank.choose(player.bank, bank.joins, row, interval)
        if (
            mode == "legato"
            or label == 2
            or (mode == "capture" and (i == row or abs(prev - key) <= 2))
        ):
            depth, rise = bank.joins[i]
            target = getattr(gesture, "separation", None)
            if target is not None:
                depth = 0.65 * depth + 0.35 * min(target.depth, 10.0)
            gesture.separation = Connected(depth, rise, min(1.0, strength))
            gesture.separation.plan(gesture, fps)
            gesture.tech_join = (int(i), depth, rise)
    if label == 2 and prev >= 0 and bank.slides:
        i = bank.choose(player.bank, bank.slides, row, interval)
        return render_slide(gesture, ctl, key, strength, bank.slides[i])
    if label == 2:
        return ctl
    wheel = getattr(bridge, "_live_vib", None)
    if wheel is None:
        wheel = float(bridge.params.get("vibdepth", 0.0))
    if label != 1 or not bank.waves or wheel <= 0.15:
        return ctl
    if wheel < 0.5 and row not in bank.waves:
        return ctl
    i = bank.choose(player.bank, bank.waves, row, interval)
    w = bank.waves[i]
    # The wheel scales the donor's actual trajectory. Do not add a second LFO.
    gain = min(1.5, strength) * np.interp(wheel, [0.15, 0.5, 1.0], [0.45, 1.0, 1.28])
    return render_wave(gesture, ctl, key, w, gain)


def render_slide(gesture, ctl, key, strength, s, duration=None):
    hz, _, fps = ctl[:3]
    nominal = 440.0 * 2.0 ** ((key - 69) / 12.0)
    pos = np.arange(len(hz)) / fps * FPS
    if duration is not None:
        pos *= s.duration / max(0.05, duration)
    span = np.interp(pos, np.arange(len(s.span)), s.span, right=0.0)
    detail = np.interp(pos, np.arange(len(s.detail)), s.detail, right=0.0)
    cents = 100 * (gesture.previous - key) * span + np.clip(
        strength * detail, -40.0, 40.0
    )
    gesture.tech_slide = (int(s.row), s.duration if duration is None else duration)
    return (nominal * np.exp2(cents / 1200.0), *ctl[1:5], np.zeros(1), *ctl[6:])


def render_wave(gesture, ctl, key, w, gain, delay=0.0, preserve=False):
    hz, _, fps = ctl[:3]
    nominal = 440.0 * 2.0 ** ((key - 69) / 12.0)
    i = w.row
    entry = np.clip(w.entry * gain, -35.0, 35.0)
    if preserve:
        # Delay the bloom, retaining the original pitch entry or full slide.
        if hasattr(gesture, "tech_slide"):
            delay = max(delay, gesture.tech_slide[1] + 0.045)
        start = round(delay * fps)
        entry = np.r_[np.zeros(start), entry]
        t = np.arange(len(entry)) / fps
        mix = ramp((t - delay) / 0.070)
        dry = 1200 * np.log2(
            np.interp(np.arange(len(entry)), np.arange(len(hz)), hz) / nominal
        )
        entry = dry * (1.0 - mix) + entry * mix
    loop = np.clip(w.cycle * gain, -35.0, 35.0)
    # Continue at a consistent phase, including when the worker pads this key.
    n = max(len(hz), len(entry) + len(loop))
    tail = np.arange(n - len(entry)) % len(loop)
    cents = np.r_[entry, loop[tail]]
    cycle = np.roll(loop, -int(tail[-1]))
    gesture.tech_vibrato = (int(i), w.rate, float(np.ptp(loop) / 2))
    return (nominal * np.exp2(cents / 1200.0), *ctl[1:5], cycle, *ctl[6:])
