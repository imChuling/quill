"""Capture residual partial motion and transfer the unpitched effort independently."""

from functools import lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter1d

from desktop.capture_response import KEYS

N = 8


def residual(t, key, dx, dy, w, base):
    # Estimate only variance not explained by pitch and effort. Restrict each
    # row to a contiguous, reliable run, so gaps cannot look like turbulence.
    ok = (t >= 0.152) & (w[:, 0] > 0.25)
    ix = np.flatnonzero(ok)
    if len(ix) < 26:
        return
    ix = max(np.split(ix, np.flatnonzero(np.diff(t[ix]) > 0.009) + 1), key=len)
    if len(ix) < 26:
        return
    u = dx[ix]
    h = dy[ix, :N] * np.sqrt(w[ix, :N])
    h -= h.mean(0)
    h -= u @ np.linalg.solve(u.T @ u + np.eye(2) * 0.20, u.T @ h)
    c = h.T @ h / len(h)
    lag = np.mean(h[2:] * h[:-2], 0)
    return key, base[:N], c, lag


def fit(rows):
    if len(rows) < 4:
        return
    k, base, cov, lag = map(np.asarray, zip(*rows))
    table = []
    for key in KEYS:
        dist = abs(k - key)
        weight = np.exp(-0.5 * (dist / 1.85) ** 2)
        mass = weight.sum()
        weight /= max(1e-10, mass)
        # Cap influences of isolated tracking errors before pooling.
        center = np.median(base[np.argsort(dist)[:4]], 0)
        trust = np.clip((center + 39) / 12, 0, 1) * min(1, mass / 1.5)
        limit = np.median(np.diagonal(cov, axis1=1, axis2=2), 0) * 3 + 0.04
        scale = np.minimum(1, np.sqrt(limit / (np.diagonal(cov, axis1=1, axis2=2) + 1e-8)))
        c = np.einsum("i,ijk,ij,ik->jk", weight, cov, scale, scale)
        val, vec = np.linalg.eigh(c)
        modes = vec[:, -3:] * np.sqrt(val[-3:].clip(0)) * trust[:, None]
        rho = (weight @ (lag * scale**2)) / (c.diagonal() + 1e-6)
        # Correlation at 16 ms determines the bandwidth of the smooth controls.
        table.append(np.vstack([rho.clip(0.04, 0.91), modes.T.clip(-3.2, 3.2)]))
    return dict(version=1, segments=len(rows), table=np.round(table, 5).tolist())


def split_balance(x, sr, pair):
    # Recover the sign discarded by the unordered peak ratio. Reject
    # inconsistent doublets. Use only the two measured modal frequencies.
    if not pair.get("gap") or not pair.get("hz"):
        return
    n = round(0.88 * sr)
    hz = pair["hz"] + np.array([-0.5, 0.5]) * pair["gap"]
    frames = x[: 60 * n]
    frames = frames[: len(frames) // n * n].reshape(-1, n)
    if len(frames) < 3:
        return
    a = abs(
        frames @ (np.hanning(n)[:, None] * np.exp(2j * np.pi * np.arange(n)[:, None] * hz / sr))
    )
    mask = (a.min(1) > a.max(1) * 0.24) & (a.max(1) > a.max() * 0.04)
    diff = (a[mask, 1] - a[mask, 0]) / (a[mask].sum(1) + 1e-9)
    if len(diff) >= 3:
        return dict(version=1, balance=round(float(np.median(diff)), 5), segments=len(diff))


@lru_cache(maxsize=96)
def controls(slot, width, fps):
    # A fixed prefix for every decoding pass, independent of the final note
    # length. This smooth control never enters the audio stream as noise.
    rng = np.random.default_rng(93173 + slot)
    x = gaussian_filter1d(rng.standard_normal((round(6 * fps), 3)), width * fps / 1000, axis=0)
    x -= gaussian_filter1d(x, 0.065 * fps, axis=0)
    # A handful of smooth fluctuations in a short note can be spuriously
    # correlated. Whiten in overlapping windows, once per control bank.
    length = round(fps * 0.60)
    w = np.hanning(length)[:, None]
    x = np.pad(x / (x.std(0) + 1e-6), ((length, length), (0, 0)), mode="reflect")
    out = np.zeros_like(x)
    for start in range(0, len(x) - length + 1, length // 2):
        u = x[start : start + length]
        u = u - (w * u).sum(0) / w.sum()
        val, v = np.linalg.eigh((u.T * w[:, 0]) @ u / w.sum())
        out[start : start + length] += w * (u @ ((v / np.sqrt(val + 0.09)) @ v.T))
    return out[length:-length].astype(np.float32)


class Grain:
    def __init__(self, meta):
        self.table = None
        self.balance = None
        if not isinstance(meta, dict) or meta.get("version") != 1:
            return
        if "balance" in meta:
            b = meta["balance"]
            if type(b) in (float, int) and abs(b) <= 0.65:
                self.balance = b
            return
        try:
            a = np.asarray(meta.get("table"), np.float32)
        except (TypeError, ValueError):
            return
        if a.shape == (len(KEYS), 4, N) and np.isfinite(a).all() and abs(a).max() <= 3.21:
            self.table = a

    def bind(self, response, key, velocity):
        if self.table is None or response is None or not hasattr(response, "joint"):
            return
        i = round(key) - int(KEYS[0])
        if not 0 <= i < len(KEYS):
            return
        response.grain = self.table[i]
        response.slot = int((round(key) * 7 + velocity) % 12)


def texture(response, gain, cents, fps):
    import torch

    n = gain.shape[1]
    if n <= 0.16 * fps or response.impact:
        return
    rho, modes = response.grain[0], response.grain[1:]
    power = np.sum(modes**2, axis=0)
    if power.sum() < 0.001:
        return
    r = np.clip((rho @ power) / power.sum(), 0.04, 0.91)
    width = int(np.clip(round(8 / np.sqrt(-np.log(r)) / 3) * 3, 6, 24))
    drive = controls(response.slot, width, fps)
    m = min(n, len(drive))
    t = np.arange(m) / fps
    fade = np.clip((t - 0.16) / 0.11, 0, 1) * np.clip((5.98 - t) / 0.20, 0, 1)
    d = drive[:m] @ modes
    # Retain the shape of simultaneous partial changes. Large slides
    # exceed the support of our local stationarity assumption.
    fade *= np.clip((76 - np.abs(cents[0, :m, 0].numpy())) / 35, 0, 1)
    # Shrink the residual most for receivers with little independent motion.
    amount = 0.36 + 0.31 * min(1.0, power[:5].sum() / 3.0)
    d *= (fade * amount / np.maximum(1, abs(d).max(1) / 3.1))[:, None]
    gain[0, :m, :N] += torch.from_numpy(d)


@lru_cache(maxsize=18)
def grid(m, hop, sr, linked):
    t = (np.arange(m) + 0.5) * hop / sr
    window = (t >= 0.10) & (t <= 0.138)
    k = np.where(t < 0.105, 0.36 if linked else 0.70, 0.81)
    k *= np.clip((1.90 - t) / 0.27, 0, 1) * np.clip((t - 0.006) / 0.017, 0, 1)
    return (
        t,
        window,
        np.clip((0.132 - t) / 0.045, 0, 1) * 0.75,
        np.clip((t - 0.14) / 0.08, 0, 1) * 0.42,
        k,
    )


def effort(y, sr, plan, touch, modal):
    """Correct residual pressure error after synthesis, before modal beating."""
    if plan is None or plan.target is None or plan.amount <= 0:
        return
    from desktop.detail90 import TIME
    from desktop.motion89 import AGES, clock

    hop = round(0.006 * sr)
    m = min(len(y) // hop, round(1.96 * sr / hop))
    if m < 24:
        return
    frames = y[: m * hop].reshape(m, hop)
    t, window, early, late, k = grid(m, hop, sr, plan.linked)
    rms = np.einsum("ij,ij->i", frames, frames) / hop
    db = 10 * np.log10(gaussian_filter1d(rms, 1.9) + 1e-12)
    anchor = db[window].mean()
    if anchor < -58:
        return
    origin = np.interp(t, AGES, plan.target)
    row = touch.rows.get(plan.row) if touch is not None else None
    if row is not None:
        # First shoulder and fast changes come from independent level measurements.
        u = np.interp(t, TIME[:18], row[0])
        origin += (u - origin) * early
        origin += late * np.interp(t, TIME, row[1], right=0)
    delta = origin - origin[window].mean() - (db - anchor)
    # Never try to cancel a resonator's beat or fill a natural decay.
    if modal:
        delta = gaussian_filter1d(delta, 5.5)
    gate = np.clip((db + 64) / 18, 0, 1)
    gain = gaussian_filter1d(delta.clip(-4.1, 4.1) * gate * k, 1.7)
    gain *= plan.amount * (0.54 if modal else 1.0)
    size = min(round(1.96 * sr), len(y))
    y[:size] *= np.interp(clock(sr, size), t, np.exp(0.115129 * gain))
