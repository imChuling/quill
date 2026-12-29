"""Source-relative excitation and target-conditioned energy state for Native keys."""

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import lfilter
from desktop.boundary import ramp
from desktop.drive import ring
from neural.perform import FPS


def smooth(x, s):
    return gaussian_filter1d(x, s * FPS, mode="nearest")


def follow(x, tau):
    """Positive one-pole integration, initialized at the first observation."""
    a = np.exp(-1 / (FPS * tau))
    return lfilter([1 - a], [1, -a], x, zi=[a * x[0]])[0]


def estimate(levels, hop):
    """Proxy in dB/s. Repeated clean tails override a pooled release prior."""
    d = np.asarray(levels, float)
    if (
        d.ndim != 1
        or len(d) * hop < 0.8
        or not 0.001 <= hop <= 0.05
        or not np.isfinite(d).all()
        or np.ptp(d) < 6
    ):
        return None
    z = 10 * np.log10(gaussian_filter1d(10 ** (np.clip(d, -100, 6) / 10), 0.038 / hop))
    peaks, slopes, _, _ = ring(z, hop)
    free = len(slopes) >= 3 and 3 * len(slopes) >= len(peaks)
    v = gaussian_filter1d(d, 0.018 / hop)
    n = round(0.08 / hop)
    falls = (v[:-n] - v[n:])[v[:-n] > np.percentile(v, 90) - 10] / (n * hop)
    if len(falls) < 16:
        return None
    # Terminal motion can include intentional damping, so constrain its role.
    rate = (
        np.median(slopes)
        if free
        else 0.55 * 30 + 0.45 * np.clip(np.percentile(falls, 95) / 3, 12, 70)
    )
    return dict(
        version=1,
        rate=float(np.clip(rate, 6, 60)),
        free=bool(free),
        tails=len(slopes),
        peaks=len(peaks),
    )


def profile(path):
    with np.load(path, allow_pickle=False) as z:
        if not {"reference_db", "reference_level_hop"} <= set(z.files):
            return None
        return estimate(z["reference_db"], float(z["reference_level_hop"].item()))


def receiver(info, key):
    """Legacy upgrade in memory only. Never read the active donor to calibrate T."""
    spec = info.get("support74")
    if spec is None and info.get("behavior_sha256") and key.startswith("ddsp:"):
        from neural.neural_take import USER_STYLES_DIR

        path = USER_STYLES_DIR / (key[5:] + ".npz")
        try:
            if (
                path.resolve().parent == USER_STYLES_DIR.resolve()
                and hashlib.sha256(path.read_bytes()).hexdigest()
                == info["behavior_sha256"]
            ):
                spec = profile(path)
        except (OSError, ValueError, KeyError):
            return None
    if (
        not isinstance(spec, dict)
        or spec.get("version") != 1
        or type(spec.get("rate")) not in (float, int)
        or not 6 <= spec["rate"] <= 60
    ):
        return None
    return Receiver(spec, info.get("continuous"))


class Receiver:
    def __init__(self, spec, surface):
        self.rate = spec["rate"]
        self.free = spec.get("free") is True
        self.tone = None
        if surface:
            p = 10 ** (np.asarray(surface["body"], float)[:, :6] / 10)
            contrast = 10 * np.log10(
                (p[:, 2:].sum(1) + 1e-12) / (p[:, :2].sum(1) + 1e-12)
            )
            self.tone = np.tanh((contrast + 17) / 15)

    def key(self, midi):
        from desktop.acoustics import GRID

        return float(np.interp(midi, GRID, self.tone)) if self.tone is not None else 0.0


@dataclass(frozen=True)
class Gesture:
    relative: np.ndarray
    swing: np.ndarray
    depth: float
    speed: float


def contour(db):
    """Keep within-note movement. Only extend coherent repeated cycles."""
    if len(db) < round(0.36 * FPS):
        return None
    x = smooth(db, 0.012)
    drift = smooth(x, 0.072)
    ac = x - drift
    power = abs(np.fft.rfft(ac * np.hanning(len(ac)), n=2048))
    freq = np.fft.rfftfreq(2048, 1 / FPS)
    k = np.argmax(power * ((freq >= 3.3) & (freq <= 8.4)))
    speed = freq[k]
    lag = round(FPS / speed) if speed else len(ac)
    depth = 0.0
    if len(x) > 3.4 * lag:
        a, b = ac[:-lag], ac[lag:]
        corr = a @ b / max(1e-8, np.linalg.norm(a) * np.linalg.norm(b))
        if corr > 0.52 and min(np.std(v) for v in np.array_split(ac, 3)) > 0.4:
            depth = float(min(6.0, power[k] * 4 / len(ac)))
    return Gesture(
        np.clip(drift - np.median(drift[18:34]), -9, 8),
        np.clip(ac, -8, 8),
        depth,
        float(speed),
    )


class Actions:
    """Small read-only note envelopes built at behavior load, before key time."""

    def __init__(self, bank):
        self.rows = {}
        self.cycle = None
        self.rate = 30.0
        r = getattr(bank, "reference", None)
        if (
            r is None
            or getattr(r, "levels", None) is None
            or not getattr(r, "level_hop", None)
        ):
            return
        d = np.asarray(r.levels, float)
        spec = estimate(d, r.level_hop)
        if spec is None:
            return
        self.rate = spec["rate"]
        self.free = spec["free"]
        for i, m in enumerate(bank.meta):
            n = round(min(6.0, m["dur"] * 0.93) * FPS)
            if n < 0.36 * FPS:
                continue
            times = m["t_on"] + np.arange(n) / FPS
            row = contour(
                np.interp((times - r.level_start) / r.level_hop, np.arange(len(d)), d)
            )
            if row is not None:
                self.rows[i] = row

        sustained = [
            row
            for row in self.rows.values()
            if row.depth > 2.5 and len(row.swing) > 1.4 * FPS
        ]
        if len(sustained) >= 3 and not spec["free"]:
            speeds = [row.speed for row in sustained]
            if np.std(speeds) < 0.12 * np.mean(speeds):
                self.cycle = (
                    float(np.median(speeds)),
                    float(np.median([row.depth for row in sustained])),
                )

    def get(self, g):
        report = getattr(g, "effort_report", None)
        i = report["row"] if report else g.player.row
        # Keep the chosen row. A short plateau supplies no further AM evidence.
        return self.rows.get(i), i


@dataclass(frozen=True)
class State:
    mode: np.ndarray
    tilt: np.ndarray
    rate: float
    impact: bool
    row: int
    depth: float
    cycle: np.ndarray | None = None
    response78: object | None = None


@lru_cache(maxsize=64)
def clock(size):
    return np.arange(size) / FPS


def prepare(g, b, t, midi, velocity, amount):
    if b is None or t is None or amount <= 0 or not hasattr(g, "boundary"):
        return None
    kind = getattr(g, "local_kind", None)
    if kind not in ("sustain", "impact"):
        return None
    amount = min(1.0, amount)
    goal = g.boundary.goal
    if len(goal) < 40:
        return None
    item, row = b.get(g)
    c = t.key(midi)
    age = clock(len(goal))
    if kind == "impact":
        if not hasattr(g, "fall_db_s"):
            return None
        # The mixer's elapsed-time table owns the only exponential decay.
        # No sustained drive and no resetting on buffer wrap.
        rate = round(t.rate, 1)
        g.fall_db_s = round(g.fall_db_s + (rate - g.fall_db_s) * amount, 1)
        tilt = amount * (
            1.5 * np.exp(-age / 0.045) - (3 + 1.1 * c) * (1 - np.exp(-age / 0.22))
        )
        return State(np.zeros_like(age), tilt, g.fall_db_s, True, row, 0.0)
    if item is None or getattr(g, "fall_db_s", 0):
        return None
    n = min(len(item.relative), len(age))
    # The source is known, but the future key duration is not. Beyond
    # observations relax to the last supported body, never to another note.
    idx = np.minimum(np.arange(len(age)), n - 1)
    rel = item.relative[idx]
    fade = ramp((age - age[n - 1] + 0.13) / 0.18)
    rest = np.median(item.relative[max(0, n - round(0.35 * FPS)) : n])
    rel = rel * (1 - fade) + rest * fade
    ac = item.swing[idx] * (1 - fade)
    depth = item.depth
    if b.cycle is not None:
        # Estimate phase from the selected note and pool the clock for short notes.
        freq, depth = b.cycle
        if item.depth > 2.5:
            freq = 0.7 * item.speed + 0.3 * freq
            depth = 0.7 * item.depth + 0.3 * depth
        phase = 2 * np.pi * freq * age
        span = min(n, round(FPS * 0.8))
        angle = np.angle(item.swing[:span] @ np.exp(-1j * phase[:span]))
        ac = depth * np.cos(phase + angle)
        ac[:n] += np.clip(item.swing[:n] - ac[:n], -2, 2) * 0.33 * (1 - fade[:n])
    elif depth > 0.6:
        # Crossfade periodic extrapolation at the phase of the last cycle.
        lag = round(FPS / item.speed)
        period = item.swing[n - lag : n].copy()
        period -= np.linspace(0, period[-1] - period[0], lag)
        ac = ac + fade * (period - period.mean())[(np.arange(len(age)) - n) % lag]
    # E = power. Invert the donor loss for a bounded input-energy proxy,
    # then let the receiver integrate it at its own effective response rate.
    energy = 10 ** (rel / 10)
    tau = min(0.18, 4.343 / b.rate)
    effort = np.clip(energy + tau * FPS * np.diff(energy, prepend=energy[0]), 0, 8)
    effort = follow(effort, 0.017)
    charge = follow(effort, np.clip(4.343 / t.rate, 0.035, 0.23))
    trajectory = 10 * np.log10(charge + 0.02)
    trajectory -= trajectory[20:32].mean()
    # Retain fine donor timing where there is repeated support. Depth and
    # inertia are bounded; do not directly impose the donor's dB envelope.
    ripple = follow(ac, 0.018 + 0.018 * (1 - c) / 2)
    if depth > 0.6:
        ripple = np.clip(ripple * (1.6 + 0.12 * c), -8, 8)
    else:
        ripple *= 0.26 * (1 - fade)
    anchor = goal[20:32].mean()
    target = anchor + trajectory + ripple
    mix = amount * ramp((age - 0.052) / 0.10) * ramp((goal + 36) / 14)
    w = 0.80 if depth > 0.6 else 0.48
    if depth > 0.6:
        # Replace rather than sum unrelated carrier phases in the old envelope.
        # Compensate the smoothing in Boundary on strong repeated motion only.
        delta = mix * np.clip(target - goal, -9.0, 7.0)
    else:
        delta = w * mix * 7 * np.tanh((target - goal) / 7)
    g.boundary.goal = np.clip(goal + delta, -48.0, 11.0)
    pressure = np.tanh((trajectory + 1.3 * ripple) / 5)
    variation = np.tanh((effort - charge) * 0.75)
    tilt = amount * ((2.4 + 1.1 * c) * pressure + 1.7 * variation)
    # Pump each resonant mode throughout the held gesture. Relative colour
    # change is a cue for injection; absolute donor spectra never cross over.
    colour = np.zeros_like(age)
    if hasattr(g, "response71"):
        trace = g.response71[0]
        k = min(len(age), len(trace.valid))
        colour[:k] = trace.colour[:k] * trace.valid[:k]
    touch = np.clip(velocity / 100, 0.25, 1.2)
    pump = np.clip(
        0.36 + 0.31 * pressure + 0.18 * variation + 0.22 * np.tanh(colour / 3),
        0.035,
        0.93,
    )
    cycle = None
    if b.cycle is not None:
        cycle = (
            np.clip(follow(ac, 0.010 + 0.009 * (1 - c)) * (1.25 + 0.13 * c), -6.5, 6.5)
            * amount
        )
    return State(amount * touch * pump, tilt, t.rate, False, row, depth, cycle)


def correct_cycle(y, sr, state):
    """Bound the residual AM error after legacy level smoothing on held keys."""
    hop = round(0.01 * sr)
    n = len(y) // hop
    if n < 18:
        return y
    power = np.mean(y[: n * hop].reshape(n, hop).astype(float) ** 2, axis=1)
    db = 10 * np.log10(1e-10 + gaussian_filter1d(power, 0.8))
    ac = db - gaussian_filter1d(db, 0.075 * sr / hop)
    t = (np.arange(n) + 0.5) * hop / sr
    target = np.interp(t, clock(len(state.cycle)), state.cycle)
    delta = (
        np.clip(0.88 * (target - ac), -4, 2.5)
        * ramp((t - 0.14) / 0.075)
        * ramp((db + 48) / 18)
    )
    return y * np.interp(np.arange(len(y)) / sr, t, 10 ** (delta / 20)).astype(y.dtype)


def colour(partials, state):
    import torch

    n = min(partials.shape[1], len(state.tilt))
    if not n:
        return partials
    d = torch.as_tensor(state.tilt[:n], dtype=partials.dtype, device=partials.device)
    out = partials.clone()
    out[:, :n, 2:] *= torch.exp((np.log(10) / 20) * d)[None, :, None]
    if state.response78 is not None:
        from desktop.target78 import shape
        return shape(out, state.response78)
    return out


def resonate(bank, state, y, sr, midi, velocity, strike):
    if state is None or state.impact:
        return bank.mix(y, sr, midi, velocity, strike)
    # Each asynchronous buffer is a deterministic prefix. A single integral
    # controls the relative power of a mode, with neither raw samples nor noise.
    n = len(y)
    step = round(sr * 0.008)
    m = n // step
    if not m:
        return y
    t = np.arange(n) / sr
    rms = np.sqrt((y[: m * step].reshape(m, step).astype(float) ** 2).mean(1))
    drive = np.interp(t, (np.arange(m) + 0.5) * step / sr, rms)
    out = y.copy()
    base = 440 * 2 ** ((midi - 69) / 12)
    for ratio, gain, loss in bank.modes:
        if base * ratio >= 0.45 * sr:
            continue
        power = state.mode[: min(len(state.mode), int(n * FPS / sr) + 2)] ** 2
        tau = 1 / (2 * loss)
        a = np.exp(-1 / (FPS * tau))
        z = lfilter([1 - a], [1, -a], power, zi=[a * (0.22 * strike) ** 2])[0]
        env = np.sqrt(np.maximum(z, 0))
        out += (
            np.sqrt(2)
            * gain
            * drive
            * np.interp(t, np.arange(len(z)) / FPS, env)
            * np.minimum(1, t / 0.014)
            * np.sin(2 * np.pi * ratio * base * t)
        )
    return out


@lru_cache(maxsize=40)
def release(rate, sr):
    # A damper acts at key-up. Do not replay the last recorded source tail.
    length = np.clip(10 / rate, 0.14, 0.52)
    t = np.arange(round(sr * length)) / sr
    return (10 ** (-rate * t / 20) * (1 - ramp((t / length - 0.16) / 0.84))).astype(
        np.float32
    )


class RingBasis:
    """A short projection of the last sounded samples, not future excitation.
    Build quadrature and release tables off the audio thread, bounded by modes.
    """

    def __init__(self, sr, midi, modes, length):
        self.n = round(0.024 * sr)
        base = 440 * 2 ** ((midi - 69) / 12)
        t = np.arange(-self.n, length) / sr
        table = []
        for ratio, _, loss in ((1.0, 1.0, 0.0),) + modes:
            if base * ratio >= 0.45 * sr:
                continue
            phase = t * (2 * np.pi * base * ratio)
            gain = np.exp(-np.maximum(t, 0) * loss)
            table.extend([np.sin(phase) * gain, np.cos(phase) * gain])
        basis = np.asarray(table, dtype=np.float32)
        window = np.hanning(self.n)
        self.analysis = (basis[:, : self.n] * window * (2 / window.sum())).astype(
            np.float32
        )
        self.wet = ramp(np.arange(length) / (0.017 * sr)).astype(np.float32)
        self.waves = basis[:, self.n :] * self.wet

    def snapshot(self, audio, end):
        if end < self.n or end > len(audio):
            return None
        return np.einsum("ij,j->i", self.analysis, audio[end - self.n : end])

    def mix(self, coeff, x, pos):
        section = slice(pos, pos + len(x))
        x *= 1 - self.wet[section]
        x += np.einsum("i,ij->j", coeff, self.waves[:, section])


tail_basis = lru_cache(maxsize=24)(RingBasis)
