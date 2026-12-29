"""Estimate receiver-only *changes* of partials around a stable tone.

All calibration observations come from the timbre recording at import time.
Only bounded slopes and support travel with T, never note indices or PCM.
At key down the performance interface consists of one relative energy curve.
"""

from contextvars import ContextVar
from functools import lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter1d

from desktop.acoustics import FPS, PARTS, observations

ACTIVE = ContextVar("quill_phase_response", default=None)
NAMES = ("attack", "hold", "intensity", "change")
ANCHOR = 0.18


def drivers(t, db):
    """Relative to an early body frame. Level shifts, including gain, cancel."""
    hit = np.exp(-t / 0.072)
    held = 1 - np.exp(-np.maximum(t - 0.14, 0) / 0.35)
    ref = np.interp(ANCHOR, t, db)
    rise = db - np.interp(t - 0.06, t, db)
    x = np.column_stack([hit, held, np.tanh((db - ref) / 8.0), np.tanh(rise / 5.0)])
    return x - np.array([np.interp(ANCHOR, t, v) for v in x.T])


def examples(obs):
    if obs is None:
        return
    notes, pitch, age, level, weight, db = obs
    batches = []
    for i in np.unique(notes):
        idx = np.flatnonzero(notes == i)
        t = age[idx]
        if len(t) < 5 or t[0] > 0.10 or t[-1] < ANCHOR:
            continue
        ref = idx[np.argmin(abs(t - ANCHOR))]
        if abs(age[ref] - ANCHOR) > 0.026:
            continue
        strong = np.clip((db[ref] + 45.0) / 18.0, 0.0, 1.0)
        valid = np.minimum(weight[idx], weight[ref]) * strong
        # Do not ascribe ordinary pitch changes, crossings or unsupported
        # harmonics to an effort change. Give each note about one vote.
        valid *= np.clip(1 - abs(pitch[idx] - pitch[ref]) / 0.65, 0, 1)[:, None]
        if not valid.any():
            continue
        dx = drivers(t, level[idx])
        dy = (db[idx] - db[ref]).clip(-16.0, 16.0)
        batches.append((np.full(len(idx), len(batches)), dx, dy, valid))
    if len(batches) >= 5:
        return tuple(np.concatenate(a) for a in zip(*batches))


def estimate(x, y, w):
    reg = np.diag([0.30, 0.35, 0.46, 0.55])[: x.shape[1], : x.shape[1]]

    def solve(a):
        normal = np.einsum("nh,ni,nj->hij", a, x, x) + reg
        rhs = np.einsum("nh,nh,ni->hi", a, y, x)
        return np.linalg.solve(normal, rhs[..., None])[..., 0].T.clip(-9.0, 9.0)

    beta = solve(w)
    return solve(w / np.sqrt(1 + ((y - x @ beta) / 4.0) ** 2))


def fit(data):
    if data is None:
        return
    ids, x, y, w = data
    if len(np.unique(ids)) < 4:
        return
    # Leave complete notes out of the support estimate. Compare age only
    # against the joint model so energy cannot win by encoding just time.
    predictions = [np.zeros_like(y), np.zeros_like(y)]
    for fold in range(3):
        keep = (ids % 3) != fold
        for n, z in zip((2, 4), predictions):
            z[~keep] = x[~keep, :n] @ estimate(x[keep, :n], y[keep], w[keep])
    errors = np.stack([(w * abs(y - z)).sum(0) for z in (0, *predictions)])

    # The age-only estimator is a useful prior in its own right. Shrink
    # toward it, not silence. Pool across partials for short recordings.
    def support(null, test):
        ratio = (null - test) / (null + 0.12)
        pooled = (null - test).sum() / (null.sum() + 0.12)
        return np.clip(0.65 * ratio + 0.35 * pooled, -0.5, 0.5)

    age = estimate(x[:, :2], y, w)
    full = estimate(x, y, w)
    contribution = np.clip(0.40 + 3 * support(errors[1], errors[2]), 0.05, 0.95)
    strength = np.clip(0.87 + 2 * support(errors[0], errors[1]), 0.18, 1.0)
    full[:2] = age + (full[:2] - age) * contribution
    full[:2] *= strength
    full[2:] *= contribution
    return dict(version=1, notes=int(len(np.unique(ids))), slopes=full.round(5).tolist())


def learn(audio, sr, style):
    from desktop.fidelity import attack_support
    data = examples(observations(audio, sr, style))
    profile = fit(data)
    if profile is not None:
        profile["attack_support"] = attack_support(data)
    return profile


def table(profile):
    if not isinstance(profile, dict) or profile.get("version") != 1:
        return
    try:
        slopes = np.asarray(profile.get("slopes"), dtype=float)
    except (ValueError, TypeError, OverflowError):
        return
    if slopes.shape == (len(NAMES), PARTS) and np.all(np.abs(slopes) <= 9):
        return slopes


@lru_cache(maxsize=12)
def _axes(count, fps):
    # Cache only immutable, signal-independent time functions, never B or T.
    source = np.arange(count) / fps
    t = np.arange(max(2, round(count * FPS / fps))) / FPS
    age = drivers(t, np.zeros_like(t))[:, :2].copy()
    lag = t - .06
    join = np.clip((t - .035) / .09, 0., 1.)
    for a in (source, t, age, lag, join):
        a.flags.writeable = False
    return source, t, age, lag, join


def _controls(level, fps, joined):
    source, t, age, lag, join = _axes(len(level), fps)
    db = np.interp(t, source, gaussian_filter1d(level, .016 * fps, mode="nearest"))
    x = np.empty((len(t), 4))
    x[:, :2] = age
    x[:, 2] = np.tanh((db - np.interp(ANCHOR,t,db))/8.)
    x[:, 3] = np.tanh((db - np.interp(lag,t,db))/5.)
    for col in (2,3):
        x[:, col] -= np.interp(ANCHOR,t,x[:,col])
    if joined:
        x[:, 0] *= .42
        x[:, 2:] *= join[:, None]
    return x


def prepare(g, slopes, fps):
    """Compute once on key down. Worker and attack see identical prefixes."""
    if slopes is None or not hasattr(g, "identity_drive"):
        return
    import torch

    level = g.boundary.goal
    if len(level) < round(0.25 * fps) or not np.all(np.isfinite(level)):
        return
    # Sample the already selected B trajectory, not future MIDI. Avoid
    # exciting a second attack in the middle of a continuous connection.
    x = _controls(level, fps, g.previous >= 0)
    effect = x @ slopes
    g.phase_response = torch.as_tensor(3.0 * np.tanh(effect / 3.0), dtype=torch.float32)
    g.linked["phase_response"] = True


def apply(dynamic, body, support):
    """Use only partials supported in the played register. Preserve RMS downstream."""
    delta = ACTIVE.get()
    if delta is None:
        return dynamic
    n = min(dynamic.shape[1], len(delta))
    out = dynamic.clone()
    trust = support[:, :n] * ((body[:, :n] + 40.0) / 18.0).clamp(0.0, 1.0)
    out[:, :n] += trust * delta[:n]
    return out
