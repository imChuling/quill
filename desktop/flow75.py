"""Within-note control fragments, independent of the receiving instrument.

Extract at B load. No captured samples, absolute pitch, absolute spectrum,
source key sequence or future MIDI duration are available to the renderer.
"""

from dataclasses import dataclass, replace
import numpy as np
from scipy.ndimage import gaussian_filter1d
from desktop.support74 import FPS, clock, follow, ramp, smooth


def innovation(db, rate):
    """Nonnegative input to a leaky power state. Exact free decay gives zero."""
    power = np.exp2(np.clip(db, -40, 10) / 3.01029995664)
    memory = 10 ** (-rate / (10 * FPS))
    z = (power[1:] - power[:-1] * memory) / (1 - memory)
    return np.clip(np.r_[z[0], z], 0, 9)


def pitch_residual(ref, times):
    """Discard pitch centre, glides, note jumps and unvoiced stretches."""
    empty = np.zeros(len(times))
    if not getattr(ref, "pitch_hop", None) or getattr(ref, "hz", None) is None:
        return empty
    hz = np.interp(
        times, np.arange(len(ref.hz)) * ref.pitch_hop, ref.hz, left=np.nan, right=np.nan
    )
    good = np.isfinite(hz) & (hz > 0)
    if good.mean() < 0.86:
        return empty
    ct = 1200 * np.log2(np.where(good, hz, 1) / np.median(hz[good]))
    good &= abs(ct) < 52
    if good.mean() < 0.82:
        return empty
    ix = np.arange(len(times))
    ct = np.interp(ix, ix[good], ct[good])
    residual = smooth(ct, 0.009) - smooth(ct, 0.053)
    valid = ramp((smooth(good.astype(float), 0.026) - 0.78) / 0.22)
    residual *= valid
    # Reject weak tracker jitter and isolated edge deviations.
    rms = np.sqrt(smooth(residual**2, 0.066))
    support = ramp((rms - 1.4) / 2.4) * ramp((17 - rms) / 6)
    return np.clip(residual, -17, 17) * support


def fragment(ref, m, rate):
    if not np.isfinite(m["dur"]) or m["dur"] < 0.72:
        return None
    n = min(round(6.4 * FPS), round((m["dur"] - 0.105) * FPS))
    times = m["t_on"] + clock(n)
    raw = np.interp(
        (times - ref.level_start) / ref.level_hop,
        np.arange(len(ref.levels)),
        ref.levels,
        left=np.nan,
        right=np.nan,
    )
    if not np.isfinite(raw).all():
        return None
    db = smooth(raw, 0.011)
    mid = round(0.15 * FPS)
    centre = np.median(db[mid:])
    if centre < -65:
        return None
    # Discard final cut-offs and silence before constructing a continuation.
    below = np.flatnonzero(db[mid:] < centre - 9)
    if len(below):
        n = mid + below[0]
    if n < round(0.57 * FPS):
        return None
    db = db[:n] - centre
    slow = smooth(db, 0.043)
    drive = follow(innovation(slow, rate), 0.028)
    # A steady monotone fall does not establish continued input.
    body = drive[mid:]
    if np.mean(body > 0.14) < 0.50 or (
        np.ptp(slow[mid:]) > 4 and np.mean(np.diff(slow[mid:]) < 0) > 0.92
    ):
        return None
    # Keep the order of the measured channels. No static timbre in the controls.
    effort = 10 * np.log10(0.08 + drive)
    effort -= np.median(effort[mid:])
    movement = np.clip(db - slow, -3.2, 3.2)
    pitch = pitch_residual(ref, times[:n])
    return np.column_stack([np.clip(effort, -6, 5), movement, pitch])


def candidates(parts):
    win = round(0.122 * FPS)
    entries = [
        (j, a)
        for j, f in parts.items()
        for a in range(round(0.14 * FPS), min(round(0.36 * FPS), len(f) - win - 32), 10)
    ]
    return (
        entries,
        np.array([parts[j][a : a + win] for j, a in entries]),
        np.array([j for j, a in entries]),
    )


def weave(parts, index, length, choices):
    """Extend an observed action with compatible interiors from the same take."""
    out = np.empty((length, 3))
    first = parts[index]
    size = min(length, len(first))
    out[:size] = first[:size]
    history = [index]
    win = round(0.122 * FPS)
    cross = ramp(np.linspace(0, 1, win))[:, None]
    scale = np.array([0.5, 0.65, 0.10])
    used = {index}
    while size < length:
        if len(used) == len(parts):
            used = {history[-1]}
        prev = out[size - win : size]
        # Match both level and direction over the entire overlap, not only
        # the end point. Reuse each candidate at most once per pass.
        entries, starts, ids = choices
        if not entries:
            return None
        costs = np.mean(((starts - prev) * scale) ** 2, axis=(1, 2))
        costs[np.isin(ids, list(used))] = np.inf
        k = int(np.argmin(costs))
        if not np.isfinite(costs[k]):
            return None
        j, a = entries[k]
        used.add(j)
        history.append(j)
        x = parts[j][a:]
        k = min(length - size, len(x) - win)
        out[size - win : size] += cross * (x[:win] - prev)
        out[size : size + k] = x[win : win + k]
        size += k
    return out, tuple(history)


class Motion:
    def __init__(self, bank, actions):
        self.paths = {}
        self.parts = {}
        ref = getattr(bank, "reference", None)
        if ref is None or not getattr(ref, "level_hop", None):
            return
        if (
            not actions.rows
            or actions.cycle is not None
            or getattr(actions, "free", False)
        ):
            return
        for i in actions.rows:
            if len(self.parts) >= 48:
                break
            f = fragment(ref, bank.meta[i], actions.rate)
            if f is not None:
                self.parts[i] = f
        if len(self.parts) < 3:
            return
        # Build once at load. Typical length 6.15 seconds. Bound storage on
        # long recordings; additional rows are left on the legacy path.
        choices = candidates(self.parts)
        for i in self.parts:
            p = weave(self.parts, i, round(6.5 * FPS), choices)
            if p is not None:
                self.paths[i] = p


@dataclass(frozen=True)
class Plan:
    db: np.ndarray
    cents: np.ndarray
    strength: float
    rows: tuple
    context: dict | None = None


def attach(g, bank, receiver, midi, strength, context=None, query=None, gap=None):
    state = getattr(g, "support74", None)
    if not state or state.impact or bank is None or receiver is None or strength <= 0:
        return
    if state.row not in bank.paths or getattr(g, "held_restrike", False):
        return
    path, rows = bank.paths[state.row]
    if context is not None:
        result = (context.render(state.row, query, gap) if gap is not None and hasattr(context, "base")
                  else context.render(state.row, query))
        if result is not None:
            (path, rows), g.context76 = result
    n = min(len(path), len(state.mode))
    if n < 100:
        return
    age = clock(n)
    strength = min(1.0, strength)
    # A short direct response and a slower stored-energy component.
    # The latter is the only component that responds to loss at rest.
    c = receiver.key(midi)
    power = 10 ** (path[:n, 0] / 10)
    stored = follow(power, np.clip(4.343 / receiver.rate, 0.045, 0.38))
    direct = follow(power, 0.025 + 0.01 * (1 - c))
    share = 0.56 + 0.095 * c
    level = 10 * np.log10(share * direct + (1 - share) * stored)
    level -= np.median(level[45:125])
    fine = follow(path[:n, 1], 0.011 + 0.005 * (1 - c))
    db = np.clip(level + (1.28 + 0.18 * c) * fine, -6, 5)
    window = ramp((age - 0.16) / 0.092)
    if n < len(state.mode):
        window *= ramp((age[-1] - age) / 0.18)
    motion = np.tanh((path[:n, 0] + 2 * fine) / 3.4)
    wet = strength * window
    tilt = state.tilt.copy()
    tilt[:n] += wet * (2.7 + 0.8 * c) * motion
    mode = state.mode.copy()
    mode[:n] *= 1 + wet * 0.58 * motion
    g.support74 = replace(state, tilt=np.clip(tilt, -6, 6), mode=np.clip(mode, 0, 1))
    # Do not overlay a new vibrato on a labelled one.
    cents = path[:n, 2] * wet
    if getattr(g, "tech_vibrato", None) is not None:
        cents = np.zeros(n)
    g.flow75 = Plan(db, cents, strength, rows, getattr(g, "context76", None))


def tune(hz, plan):
    n = min(len(hz), len(plan.cents))
    # Leave existing high-depth pitch motion and slides alone.
    log = 1200 * np.log2(np.maximum(hz[:n], 1))
    r = log - smooth(log, 0.055)
    free = ramp((9 - np.sqrt(smooth(r**2, 0.07))) / 6)
    out = hz.copy()
    out[:n] *= np.exp2((plan.cents[:n] * free) / 1200)
    return out


def realize(y, sr, plan):
    """Bound the dB residual after the DDSP envelope, off the audio callback."""
    step = round(0.01 * sr)
    count = min(len(y) // step, int(len(plan.db) * sr / (FPS * step)))
    if count < 20:
        return y
    power = np.mean(y[: count * step].reshape(count, step).astype(float) ** 2, axis=1)
    level = 10 * np.log10(1e-10 + gaussian_filter1d(power, 0.86))
    t = (np.arange(count) + 0.5) * step / sr
    anchor = level[18:40].mean()
    target = np.interp(t, clock(len(plan.db)), plan.db)
    target -= target[18:40].mean()
    wet = ramp((t - 0.165) / 0.12) * ramp((level + 51) / 18) * plan.strength
    change = wet * 4.5 * np.tanh((target - (level - anchor)) / 5.4)
    if plan.context is not None:
        from desktop.movement76 import residual

        change += plan.strength * residual(level + change, t, plan.context)
        if "breath" in plan.context:
            from desktop.breath77 import correction
            change += plan.strength * correction(level + change, t, plan.context)
        if "target78" in plan.context:
            from desktop.target78 import realize as target_response
            change += plan.strength * target_response(level + change, t, plan.context["target78"])
        change = np.clip(change, -5, 5)
    scale = np.interp(
        np.arange(len(y)) / step - 0.5, np.arange(count), 10 ** (change / 20)
    )
    return y * scale.astype(y.dtype)
