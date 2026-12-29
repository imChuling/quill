"""Learn shared motion of partials from T and drive it with relative actions.

The fit retains short-lag moments and receiver statistics only. No frame
sequence, note ID, donor spectrum or random oscillator enters the fit table.
"""

from dataclasses import replace
from functools import lru_cache

import numpy as np
from scipy.signal import lfilter

from desktop.capture_response import KEYS

N = 8
LAG = 0.024


def differences(x, lag):
    """Two causal, overlapping finite differences in level and local tuning."""

    def delay(d):
        return np.concatenate((np.repeat(x[:1], d, axis=0), x[:-d]))[: len(x)]

    before = delay(lag)
    return np.clip(np.column_stack([x - before, before - delay(3 * lag)]), -2.0, 2.0)


def moments(t, key, a, dy, w, base):
    good = (t > 0.12) & (w[:, 0] > 0.15)
    good[:9] = False
    good[9:] &= t[9:] - t[:-9] < 0.076
    if good.sum() < 12:
        return
    x = differences(a / [2.0, 20.0], 3)[good]
    y = (dy[:, :N] * np.sqrt(w[:, :N]))[good]
    # Equal influence per segment, even with a few very long held notes.
    v = np.column_stack((x, y))
    return key, base[:N], np.cov(v, rowvar=False)


def compress(rows):
    if len(rows) < 4:
        return
    keys, bases, covs = map(np.asarray, zip(*rows))
    table = []
    for key in KEYS:
        dist = abs(keys - key)
        weight = np.exp(-0.5 * (dist / 1.9) ** 2)
        c = np.einsum("i,ijk->jk", weight, covs) / max(1.0e-8, weight.sum())
        # Match the leading two orthogonal target motions to the whitened
        # controls by polar decomposition of their cross-covariance.
        vals, vec = np.linalg.eigh(c[:4, :4])
        white = (vec / np.sqrt(vals.clip(0) + 0.093)) @ vec.T
        val, basis = np.linalg.eigh(c[4:, 4:])
        scales = np.sqrt(val[-2:].clip(0))
        modes = basis[:, -2:] * scales
        cross = white @ c[:4, 4:] @ basis[:, -2:] / (scales + 0.05)
        u, s, v = np.linalg.svd(cross, full_matrices=False)
        # Collapse unsupported directions. A constant note cannot invent motion.
        transform = white @ (u * np.minimum(1, s / 0.36)) @ v @ modes.T
        near = np.argsort(dist, kind="stable")[: min(4, len(rows))]
        center = np.median(bases[near], 0)
        trust = np.exp(-0.5 * (dist.min() / 2.25) ** 2) * min(1, weight.sum() / 1.25)
        mask = np.clip((center + 42) / 13, 0, 1) * trust
        table.append(np.vstack([center, mask, transform.clip(-5, 5)]))
    return dict(version=1, segments=len(rows), table=np.round(table, 5).tolist())


@lru_cache(maxsize=24)
def timeline(n, fps):
    t = np.arange(n) / fps
    # No new modulation on the critical attack path.
    return t, np.clip((t - 0.16) / 0.116, 0, 1).astype(np.float32)[:, None]


class Joint:
    def __init__(self, meta):
        self.table = None
        self.modal = False
        if not isinstance(meta, dict) or meta.get("version") != 1:
            return
        self.modal = bool(meta.get("modal"))
        if "table" in meta:
            import torch

            data = np.asarray(meta["table"], dtype=np.float32)
            if (
                data.shape == (len(KEYS), 6, N)
                and np.isfinite(data).all()
                and (abs(data[:, 2:]) <= 5).all()
                and (abs(data[:, 0]) <= 61).all()
                and data[:, 1].min() >= 0
                and data[:, 1].max() <= 1
            ):
                self.table = torch.from_numpy(data)

    def prime(self, detail, frames, fps):
        """Build receiver-only onset tables once, outside key and audio threads."""
        if self.table is None or detail.table is None:
            return
        import torch

        from desktop.detail90 import ages

        i, r, _ = ages(fps, frames)
        table = detail.table[:, 3:]
        self.attack = (fps, torch.lerp(table[:, i], table[:, i + 1], r))

    def bind(self, response, key):
        if response is None or self.table is None or not KEYS[0] <= key <= KEYS[-1]:
            return
        index = round(key) - int(KEYS[0])
        response.joint = self.table[index]
        if hasattr(self, "attack"):
            response.cached91 = self.attack[0], self.attack[1][index]

    def pump(self, state, touch):
        """Reweight an existing action before the lossy resonator integrates it."""
        if not self.modal or state.impact or touch is None or state.row not in touch.rows:
            return state
        from desktop.detail90 import TIME
        from neural.perform import FPS

        start, local = touch.rows[state.row]
        t = np.arange(len(state.mode)) / FPS
        effort = np.interp(t, TIME, local, right=0)
        rise = np.interp(t, TIME[: len(start)], start, right=0)
        force = effort + rise * np.clip(1 - t / 0.125, 0, 1)
        speed = np.diff(force, prepend=force[:1]) * FPS * 0.027
        # The integral in support74 carries the decay. Positive changes
        # drive a fresh excitation, steady pressure receives less power.
        gain = 1.02 + 0.21 * np.tanh(speed * 0.52) + 0.10 * np.tanh(effort / 2)
        return replace(state, mode=state.mode * gain.clip(0.55, 1.32))


def project(response, db, cents, gain, fps):
    """Use recorded support as a soft limit on brightness and spectral drift."""
    import torch

    from desktop.detail90 import TIME

    table = response.joint
    n = db.shape[1]
    t, gate = timeline(n, fps)
    center, mask = table[:2]
    # Reduce only the excess beyond a dead band, keeping attack contrasts.
    dev = center - db[0, :, :N] - gain[0, :, :N]
    strength = 0.37 if hasattr(response, "grain") else 0.27
    bound = dev.sign() * (dev.abs() - 1.25).clamp(0, 5) * strength
    extra = bound
    if n > int(0.16 * fps) and response.row is not None and response.amount > 0:
        pressure = np.interp(t, TIME, response.row[1], right=0)
        tuning = cents[0, :, 0].detach().numpy().clip(-50, 50)
        controls = differences(
            np.column_stack((pressure / 2, tuning / 20)), max(1, round(LAG * fps))
        )
        move = torch.from_numpy(controls.astype(np.float32)) @ table[2:]
        # A large transition must not be turned into a harmonic attack.
        fade = ((70 - cents[0].abs()) / 32).clamp(0, 1) * torch.from_numpy(gate)
        # 0.90 already supplies moving harmonics. Match only the remaining
        # excursion relative to a causal short-term centre. A source whose
        # movement is stronger than the receiver must not drive it unboundedly.
        values = (db[0, :, :N] + gain[0, :, :N] + bound * mask).detach().numpy()
        first = round(0.092 * fps)
        tail = values[first:]
        a = np.exp(-1 / (fps * 0.063))
        smooth = lfilter([1 - a], [1, -a], tail, axis=0, zi=a * tail[:1])[0]
        present = values.copy()
        present[:first] = 0
        present[first:] = tail - smooth
        current = torch.from_numpy(present).clamp(-4, 4)
        # Strong paired outputs can be anti-correlated. Use a common
        # per-frame limiter, so independent clipping cannot invert that relation.
        # Soft actions need headroom for existing motion. Estimate relative
        # activity from recent differences only, with no future key-up.
        power = np.mean(controls * controls, axis=1)
        running = lfilter([1 - a], [1, -a], power)
        quiet = torch.from_numpy((1 / (1 + (64 * running) ** 2)).astype(np.float32))[:, None]
        desired = move * (0.82 + 1.84 * quiet)
        scale = desired.abs().amax(1, keepdim=True).clamp_min(1.8) / 1.8
        desired = desired / scale
        delta = (desired - current * (1 - 0.72 * quiet)) * response.amount
        extra = bound + fade * delta.clamp(-2.6, 2.6)
    delta = (extra * mask).clamp(-4, 4)
    gain[0, :, :N] += delta
    return gain


@lru_cache(maxsize=24)
def carrier(sr, key, n):
    hz = 440 * 2 ** ((key - 69) / 12)
    return np.exp((2j * np.pi * hz / sr) * np.arange(n))


def response(pair, impact, state, base, phi, t, balance=None):
    """Relative partial energy follows the excitation on a driven doublet."""
    from neural.perform import FPS

    r = min(0.82, pair["ratio"])
    if impact:
        ratio = r * (1 - 0.21 * np.exp(-t / 0.12))
        if balance is not None:
            target = (1-abs(balance))/(1+abs(balance))
            ratio += (target-ratio)*.75*(1-np.exp(-t/.10))
            if balance < 0:
                phi = -phi
        norm = np.sqrt(1 + ratio * ratio)
        return base.real * ((1 + ratio) / norm * np.cos(phi) - 1) - base.imag * (
            1 - ratio
        ) / norm * np.sin(phi)
    drive = np.interp(t * FPS, np.arange(len(state.mode)), state.mode)
    side = r * (0.19 - 0.125 * np.clip(drive, 0, 1))
    return side * (base.real * np.cos(2 * phi) - base.imag * np.sin(2 * phi))
