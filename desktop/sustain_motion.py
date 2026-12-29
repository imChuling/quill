"""Finite nonstationary sustain from the donor's own control tracks.

Only compact, centered controls are retained. No transposed source audio.
Preparation runs once on load. All arrays used by a worker belong to a key.
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from neural.perform import FPS
from desktop.boundary import ramp

LENGTH = round(3.8 * FPS)


def turns(raw, reference):
    """Pair adjacent measured peaks. Harvest rate and depth, not phase."""
    x = np.asarray(raw, dtype=float)
    filtered = gaussian_filter1d(x, 0.012 * FPS) - gaussian_filter1d(x, 0.072 * FPS)
    peaks = find_peaks(filtered, prominence=7.0, distance=0.095 * FPS)[0]
    valid = []
    for a, b in zip(peaks, peaks[1:]):
        if a < 0.04 * FPS or b > len(x) - 0.04 * FPS:
            continue
        rate = FPS / (b - a)
        dep = np.ptp(filtered[a : b + 1]) / 2
        if 3.5 <= rate <= 9 and 0.75 < rate / reference < 1.28 and 4.5 < dep < 38:
            valid.append([rate, dep])
    return valid


def sequence(pool, n):
    """Traverse contiguous measured segments, alternating direction at ends."""
    if n == 1:
        return np.zeros_like(pool)
    u = pool % (2 * (n - 1))
    return np.minimum(u, 2 * (n - 1) - u)


def evolve(cycle, turns, n):
    # Keep the selected cycle's asymmetric shape and smooth its joins.
    z = np.asarray(turns, float)
    if len(z) < 2:
        return np.resize(cycle, n)
    # Keep the right smoothing boundary fixed for every requested prefix.
    clock = np.arange(max(n, LENGTH)) / FPS
    base = FPS / len(cycle)
    q = sequence(clock * base, len(z))
    times = np.arange(len(z))
    rate, dep = [np.interp(q, times, v / np.median(v)) for v in z.T]
    weight = ramp(clock / 0.22)
    speed = 1 + weight * np.clip(
        gaussian_filter1d(rate, 0.035 * FPS) - 1, -0.105, 0.105
    )
    depth = 1 + weight * np.clip(gaussian_filter1d(dep, 0.04 * FPS) - 1, -0.28, 0.28)
    phase = np.r_[0.0, np.cumsum(speed[:-1])] % len(cycle)
    wave = np.interp(phase, np.arange(len(cycle) + 1), np.r_[cycle, cycle[0]])
    return (wave * depth)[:n]


def drift(p, i, raw):
    """Estimate slow intonation on the same clock as pressure and colour.

    Reject discontinuities and pitch excursions. Cut off modulation-rate
    energy so a donor without verified vibrato cannot generate a new LFO.
    """
    x = p.fine_pitch.get(i)
    if x is None or len(x) < 12:
        x = raw[0]
    x = np.asarray(x, float)
    left, right = round(len(x) * 0.21), round(len(x) * 0.81)
    core = x[left:right]
    if len(core) < 6 or not np.isfinite(core).all() or np.ptp(core) > 86:
        return np.zeros(28)
    rate = len(x) / max(0.14, p.bank.meta[i]["dur"])
    # Keep slow fluctuations. No absolute pitch or absolute detuning.
    smooth = gaussian_filter1d(core, max(1.0, 0.070 * rate))
    y = np.interp(
        np.linspace(10 / 47, 37 / 47, 28) * len(x) - left,
        np.arange(len(smooth)),
        smooth,
    )
    return 6.0 * np.tanh((y - np.median(y)) / 7.5)


class Sustain:
    def __init__(self, p, *, coupled=False):
        self.coupled = coupled
        self.frames = round(6.15 * FPS) if coupled else LENGTH
        self.tails = {}
        self.bodies = {}
        pools = {}
        for i, w in p.techniques.waves.items():
            x = p.fine_pitch.get(i, p.motion[i][0] * 1200.0)
            pools[i] = turns(x, w.rate)
        for i, w in p.techniques.waves.items():
            # Prefer the note itself, then adjacent recordings of the same
            # technique in this take. Exclude outlying rates/levels.
            rows = [i] + [j for j in pools if j != i]
            pairs = [v for j in rows for v in pools[j] if 0.79 < v[0] / w.rate < 1.22]
            self.tails[i] = evolve(w.cycle, pairs, self.frames)
        for i in p.phrase.order:
            if i in p.phrase.quiet or i in p.phrase.lead_in:
                continue
            m = p.bank.meta[i]
            if m["dur"] < 0.40:
                continue
            raw = np.asarray(p.bank.trajectories[i], float)
            if raw.shape != (4, 48) or not np.isfinite(raw).all():
                continue
            # Suppress breath/room changes when estimating spectral motion.
            db = 8.686 * raw[1, 10:38]
            colour = raw[2, 10:38] - 0.16 * raw[3, 10:38]
            if np.ptp(db) > 13.0:
                continue
            self.bodies[i] = np.stack((db - np.median(db), colour - np.median(colour)))
            if coupled:
                self.bodies[i] = np.vstack([self.bodies[i], drift(p, i, raw)])
            if len(self.bodies) >= 64:
                break
        if self.bodies:
            # Build one smooth, paired pressure/brightness sequence from B.
            # Do not replay attacks or sampled pitches. Preserve source clocks.
            blocks = []
            for i, z in self.bodies.items():
                n = round(np.clip(p.bank.meta[i]["dur"] * 0.56, 0.20, 1.6) * FPS)
                block = np.array(
                    [np.interp(np.linspace(0, 27, n), np.arange(28), r) for r in z]
                )
                block *= ramp(
                    np.minimum(np.arange(n), np.arange(n)[::-1]) / (0.080 * FPS)
                )
                blocks.append(block)
            path = gaussian_filter1d(np.hstack(blocks), 0.045 * FPS, axis=1)
            self.bodies = {
                i: path[:, sequence(np.arange(self.frames) + off, path.shape[1])]
                for i, off in zip(
                    self.bodies, np.cumsum([0] + [a.shape[1] for a in blocks[:-1]])
                )
            }

    def extend(self, p, g, ctl, d, key, strength):
        hz, _, fps = ctl[:3]
        if fps != FPS or len(hz) >= self.frames or not len(hz):
            return ctl
        t = np.arange(self.frames) / FPS
        f = np.pad(hz, (0, self.frames - len(hz)), mode="edge")
        if d.wave is not None:
            w = p.techniques.waves[d.wave]
            delay = max(d.delay, d.travel + 0.045) if d.slide is not None else d.delay
            start = round(delay * fps) + len(w.entry)
            gain = min(strength, 1.5) * d.depth / max(0.1, np.ptp(w.cycle) / 2)
            nominal = 440.0 * 2.0 ** ((key - 69) / 12.0)
            if start >= self.frames:
                return ctl
            signal = self.tails[d.wave][: self.frames - start] * gain
            f[start:] = nominal * np.exp2(np.clip(signal, -35.0, 35.0) / 1200.0)
        if self.bodies:
            row = d.wave if d.wave in self.bodies else p.row
            if row not in self.bodies:
                row = list(self.bodies)[p.row % len(self.bodies)]
            db, colour = self.bodies[row][:2]
            weight = ramp((t - 0.40) / 0.38) * min(strength, 1.0)
            if self.coupled:
                nominal = 440.0 * 2 ** ((key - 69) / 12)
                cents = 1200 * np.log2(f / nominal)
                if d.wave is None:
                    # A fixed last observed F0 can leave an off-centre held key.
                    cents *= 1.0 - weight
                drift_cents = self.bodies[row][2] * weight
                recentred = np.clip(cents + drift_cents, -35.0, 35.0)
                late = t > 0.4
                f[late] = nominal * np.exp2(recentred[late] / 1200.0)
            b = g.boundary
            # Gradually replace an old note-tail plateau or unintended drop.
            goal = np.interp(np.arange(self.frames), np.arange(len(b.goal)), b.goal)
            band = goal[(t > 0.18) & (t < 0.36)]
            center = float(np.clip(np.median(band), -15.0, 6.0))
            base = goal + weight * np.clip(center - goal, -5.0, 7.0)
            b.goal = np.clip(base + weight * np.clip(0.82 * db, -2.8, 2.8), -48.0, 11.0)
            g.sustain_colour = weight * np.clip(0.78 * colour, -0.14, 0.14)
            g.sustain_weight = weight
        g.extended = True
        if self.coupled:
            g.long_hold = True
        return (f, *ctl[1:5], np.zeros(1), *ctl[6:])


def colour_plan(g, plan):
    """Add only control motion to the receiver's existing DDSP stage."""
    import torch

    out = plan.clone()
    n = min(out.shape[1], len(g.sustain_colour))
    weight = torch.as_tensor(g.sustain_weight[:n], dtype=out.dtype)
    signal = torch.as_tensor(g.sustain_colour[:n], dtype=out.dtype)
    out[0, :n] = out[0, :n] * (1.0 - weight) + signal
    out[1, :n] *= 1.0 - weight
    out[2, :n] = torch.maximum(out[2, :n], 0.72 * weight)
    return out
