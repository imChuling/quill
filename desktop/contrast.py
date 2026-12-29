"""Paired spectral differences for the receiving instrument only.

The population model runs once at capture. At performance time only the
receiver's tables and relative actions are needed. No donor audio enters here.
"""
from pathlib import Path

import numpy as np
import torch

from desktop.continuum import GRID, PARTS, FPS, descriptors, observations


def features(keys, shape):
    h = shape[:, :8].clip(-45., 0.)
    # Broad spectral context disambiguates partials of equal strength.
    context = np.stack([h[:, :2].mean(1), h[:, 2:5].mean(1), h[:, 5:].mean(1),
                        h[:, ::2].mean(1)-h[:, 1::2].mean(1), h.std(1)], -1)
    extra = (context + [12, 18, 23, 0, -10]) / 10.
    return np.concatenate([descriptors(keys, shape),
                           np.broadcast_to(extra[:, None], (*shape.shape, 5))], -1).clip(-4, 4)


def pairs(note, pitch, age, level, db, valid):
    """Contrast note bodies at fixed pitch and phases within the same note.

    Training and capture use identical units. The level feature is invariant
    to a constant gain change, and the rate uses only earlier observations.
    """
    keys, group = np.unique(pitch, return_inverse=True)
    _, ids = np.unique(note, return_inverse=True)
    starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
    limits = np.r_[starts[1:], len(ids)]
    # Compare similar ages across notes. Avoid bias from slow attacks and
    # long releases in the proxy for the player's effort.
    bodies = []
    dynamic = []
    for a, b in zip(starts, limits):
        ix = np.arange(a, b)
        use = ix[(age[ix] >= .115) & (age[ix] <= .43)]
        if not len(use):
            use = ix[-1:]
        bodies.append((group[a], np.median(level[use]), np.median(db[use], axis=0),
                       valid[use].mean(0)))
        if b-a < 3:
            continue
        t = age[ix]
        u = level[ix]
        velocity = u-np.interp(t-.060, t, u)
        drivers = np.stack([np.zeros_like(u), np.tanh((u-np.median(level[use]))/8),
                            np.exp(-t/.072), 1-np.exp(-np.maximum(t-.14, 0)/.35),
                            np.tanh(velocity/5.)], -1)
        ref = int(np.argmin(abs(t-.18)))
        for j in range(len(t)):
            if j == ref:
                continue
            dynamic.append((group[a], drivers[j]-drivers[ref], db[a+j]-db[a+ref],
                            np.minimum(valid[a+j], valid[a+ref])/(len(t)-1)))
    different = []
    for g in range(len(keys)):
        sequence = sorted((r for r in bodies if r[0] == g), key=lambda r: r[1])
        for lo, hi in zip(sequence[:len(sequence)//2], reversed(sequence)):
            gap = hi[1]-lo[1]
            if gap >= 2.:
                different.append((g, [2*np.tanh(gap/18.), 0., 0., 0., 0.],
                                  hi[2]-lo[2], np.minimum(lo[3], hi[3])))
    if not different and not dynamic:
        return None
    group, x, y, w = map(np.asarray, zip(*(different+dynamic)))
    return keys, group, x, y, w


def predict(keys, body, path):
    shapes = ((32, 15), (32,), (16, 32), (16,), (5, 16), (5,))
    x = features(keys, body)
    with np.load(path, allow_pickle=False) as data:
        for i, shape in enumerate(shapes):
            a = data[f'w{i}']
            if a.shape != shape or not np.isfinite(a).all() or np.max(abs(a)) > 20:
                raise ValueError("Invalid contrast model")
            x = x @ a.T if i % 2 == 0 else np.tanh(x+a)
    return 8.*x


def learn(audio, sr, style, continuous, path):
    if not continuous or not Path(path).is_file():
        return None
    obs = observations(audio, sr, style)
    if obs is None:
        return None
    note, pitch, age, level, weight, db = obs
    data = pairs(note, np.rint(pitch), age, level, db.clip(-45, 0),
                 weight * np.bincount(note)[note, None])
    if data is None:
        return None
    keys, group, x, y, w = data
    body = np.asarray(continuous["body"])
    prior = predict(GRID, body, path)
    ids = np.clip(keys[group].astype(int)-int(GRID[0]), 0, len(GRID)-1)
    # Jointly estimate the residuals; trust a repeated pattern more than
    # a single loud accent. Nearby registers share evidence continuously.
    error = y - (prior[ids]*x[:, None]).sum(-1)
    w = w / np.sqrt(1 + (error/5.)**2)
    window = np.exp(-.5*((GRID[:, None]-keys[group])/6.)**2)
    local = .22 + .78*window
    normal = np.einsum('gn,nh,ni,nj->ghij', local, w, x, x, optimize=True)
    normal += np.diag([3., 5., 6., 5., 8.])
    score = np.einsum('gn,nh,ni->ghi', local, w*error, x, optimize=True)
    slopes = prior + np.linalg.solve(normal, score[..., None])[..., 0]
    return dict(version=1, slopes=slopes.clip(-8., 8.).round(3).tolist(),
                pairs=int(np.count_nonzero(x[:, 0])), phases=int(np.count_nonzero(x[:, 0] == 0)))


class Contrast:
    """Pitch-dependent response to touch and rising/falling excitation."""

    def __init__(self, data):
        table = torch.as_tensor(data["slopes"], dtype=torch.float32)
        if (data.get("version") != 1 or table.shape != (len(GRID), PARTS, 5)
                or not torch.all(table.abs() <= 8)):
            raise ValueError("Invalid contrast profile")
        self.slopes = table
        self.gesture_gain = 1.

    def __call__(self, left, mix, effort, pressure, strike, sustain, gesture, axis):
        table = torch.lerp(self.slopes[left], self.slopes[left+1], mix)
        touch, flow, start, hold, speed = table.unbind(-1)
        delay = min(pressure.shape[1], max(1, round(.060*FPS)))
        previous = torch.cat([pressure[:, :1].expand(-1, delay, -1),
                              pressure[:, :-delay]], 1)
        rise = torch.tanh((pressure-previous)*1.6)
        # Keep the neutral note body anchored at the capture reference.
        # Loudness and the existing exciter already carry the donor accent.
        # Limit sustained colour offsets and prefer changes of drive.
        delta = (.58*effort*touch + .27*pressure*flow + .73*rise*speed
                 + .50*((strike-.082)*start+(sustain-.108)*hold))
        if gesture is not None:
            # Retain receiver-specific deviations, leaving global brightness
            # to Excitation. No transfer of the donor's harmonic envelope.
            shape = flow + strike*start + .5*rise*speed
            shape = shape - shape.mean(-1, keepdim=True)
            shape = shape - (shape*axis).sum(-1, keepdim=True)*axis
            delta = delta + .22*self.gesture_gain*gesture*shape.clamp(-2., 2.)
        # Fade in sustained flow after the onset. Preserve touch at the
        # neutral drive and the same prefix in attack and sustain passes.
        return delta + (sustain*3.).clamp(0., 1.)*.78*pressure*flow
