"""Learn a bounded residual for one private DDSP decoder from stable notes.

The fit separates a smooth body response in absolute frequency from changes
specific to each harmonic as the player changes register. No source audio,
note order, gain, or performance trajectory is needed at playback.
"""

import json

import numpy as np
import torch

from desktop.match import partials
from neural.ddsp import SR

_GRID = np.arange(24, 109, 0.25)
_COUNT = 30
_LIMIT = 8.0


def _midi(f):
    return 69 + 12 * np.log2(f / 440.0)


def _kernel(a, b, width):
    return np.exp(-0.5 * ((a[:, None] - b[None, :]) / width) ** 2)


def _smooth(x, target, weight, query, width, ridge):
    """Weighted kernel ridge fit. Fewer supporting observations shrink toward zero."""
    gram = _kernel(x, x, width)
    gram.flat[:: len(x) + 1] += ridge / weight
    return _kernel(query, x, width) @ np.linalg.solve(gram, target)


def estimate(f, residual, confidence):
    pitch = _midi(f)
    octave = 12 * np.log2(np.arange(1, residual.shape[1] + 1))
    frequency = pitch[:, None] + octave
    full = _GRID[:, None] + octave
    # Pool observations into half-semitone bins. Repeated notes cannot dominate
    # the inferred resonances, even in a long take with an ostinato.
    bins, labels = np.unique(np.round(frequency.ravel() * 2), return_inverse=True)
    labels = labels.ravel()
    mass = np.bincount(labels, weights=confidence.ravel())
    valid = mass > 0
    avg = (
        np.bincount(labels, weights=(residual * confidence).ravel())[valid]
        / mass[valid]
    )

    def body(x):
        return _smooth(
            bins[valid] / 2, avg, mass[valid].clip(max=5), x.ravel(), 0.94, 2.0
        ).reshape(x.shape)

    local = residual - body(frequency)
    field = np.zeros_like(full)
    for k, weights in enumerate(confidence.T):
        use = weights > 0
        if not use.any():
            continue
        field[:, k] = _smooth(pitch[use], local[use, k], weights[use], _GRID, 1.15, 1.4)
    # Outside the measured register do not impose an extrapolated response.
    gap = np.abs(_GRID[:, None] - pitch).min(1)
    envelope = np.exp(-0.5 * (gap / 3.0) ** 2)[:, None]
    return body(full) * envelope, field * envelope


@torch.inference_mode()
def learn(dec, audio, rate, style, drive):
    count = min(_COUNT, dec.n_harm)
    with np.load(style, allow_pickle=False) as src:
        try:
            pairs = partials(
                audio,
                rate,
                src["reference_hz"],
                float(src["reference_hop"]),
                json.loads(str(src["meta"])),
                count,
                0.46 * SR,
            )
        except ValueError:
            return None
    f = np.array([float(p) for p, _ in pairs])
    if len(f) < 5 or np.ptp(_midi(f)) < 3:
        return None
    hz = torch.tensor(f, dtype=torch.float32)[:, None, None].expand(-1, 60, 1)
    h = dec(hz, torch.full_like(hz, drive))[1][:, -10:, :count].mean(1).numpy()
    obs = np.zeros_like(h)
    active = np.zeros_like(h)
    for i, (_, v) in enumerate(pairs):
        obs[i, : len(v)] = v
        active[i, : len(v)] = 1

    def unit(x):
        return x / np.linalg.norm(x, axis=1, keepdims=True).clip(min=1e-7)

    target, pred = unit(obs), unit(h * active)
    residual = 20 * np.log10((0.002 + target) / (0.002 + pred))
    weight = active * np.minimum(1.0, np.maximum(target, pred) / 0.025)
    # Interleave notes in pitch order: selection never uses the external
    # recording or any target score. Only the residual fit is cross-validated.
    losses = []
    options = [(0.0, 0.0), (0.0, 1.2), (0.7, 1.4), (1.0, 0.0)]
    order = np.argsort(f)
    residual = np.clip(residual, -14, 14)
    for j in range(3):
        test = order[j::3]
        train = np.setdiff1d(order, test)
        body, field = estimate(f[train], residual[train], weight[train])
        ix = (
            np.rint((_midi(f[test]) - _GRID[0]) * 4).astype(int).clip(0, len(_GRID) - 1)
        )

        def loss(a, b):
            adjust = np.clip(a * body[ix] + b * field[ix], -_LIMIT, _LIMIT)
            trial = unit(pred[test] * 10 ** (adjust / 20))
            error = np.abs(np.sqrt(trial) - np.sqrt(target[test]))
            return float(error.sum(1).mean())

        losses.append([loss(*pair) for pair in options])
    costs = np.array(losses)
    winner = int(costs.mean(0).argmin())
    if (
        costs[:, winner].mean() >= 0.98 * costs[:, 0].mean()
        or np.sum(costs[:, winner] < costs[:, 0]) < 2
    ):
        return None
    body, field = estimate(f, residual, weight)
    a, b = options[winner]
    return dict(
        version=1,
        notes=len(f),
        body=body * a,
        field=field * b,
        choice=options[winner],
        cv_ratio=float(costs[:, winner].mean() / costs[:, 0].mean()),
    )


def encode(data, body=1.0, field=1.0):
    if data is None:
        return None
    db = (body * data["body"] + field * data["field"]).clip(-_LIMIT, _LIMIT)
    return dict(
        version=1,
        notes=data["notes"],
        choice=data["choice"],
        cv_ratio=data["cv_ratio"],
        tenths_db=np.rint(db * 10).astype(int).tolist(),
    )


class Response:
    """Forward hook private to one CPU keyboard voice. Never runs in PortAudio."""

    def __init__(self, profile, count):
        db = torch.as_tensor(profile["tenths_db"], dtype=torch.float32)
        if (
            profile["version"] != 1
            or db.shape != (len(_GRID), min(count, _COUNT))
            or not torch.isfinite(db).all()
            or db.abs().max() > _LIMIT * 10
        ):
            raise ValueError("Invalid DDSP resonance profile")
        self.table = torch.ones(len(_GRID), count)
        self.table[:, : db.shape[1]] = torch.pow(10.0, db / 200.0)
        self.k = torch.arange(1, count + 1, dtype=torch.float32)

    def __call__(self, module, args, output):
        f0 = args[0]
        amp, h, noise = output
        pos = ((69 - _GRID[0] + 12 * torch.log2(f0.clamp_min(1.0) / 440.0)) * 4).clamp(
            0, len(_GRID) - 1
        )
        lo = pos.long().squeeze(-1).clamp(max=len(_GRID) - 2)
        updated = h * torch.lerp(
            self.table[lo], self.table[lo + 1], pos - lo.unsqueeze(-1)
        )
        # DDSP normalizes before its Nyquist mask. Preserve the L2 energy of
        # audible partials after both operations, including on pitch bends.
        mask = f0 * self.k < SR / 2

        def level(x):
            return (x * mask).norm(dim=-1, keepdim=True) / (
                x.sum(-1, keepdim=True) + 1e-7
            )

        return amp * (level(h) + 1e-9) / (level(updated) + 1e-9), updated, noise
