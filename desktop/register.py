"""Personal timbre over pitch. Only statistics of the receiving recording are used.
The DDSP oscillator still follows the MIDI / player F0, including below the base floor.
"""

import numpy as np
import torch
from desktop.generalize import GRID, LIMIT, unit
from neural.ddsp import HOP, SR


def estimate(hz, partials, mask):
    """Fit partial-order means, then smooth residuals in absolute frequency.
    Group repeated pitches to avoid overweighting ostinatos. The final term
    represents local deviations with respect to both sources of evidence.
    """
    p = 69 + 12 * np.log2(hz / 440.0)
    groups, idx = np.unique(np.rint(p), return_inverse=True)
    w = mask / np.bincount(idx)[idx, None]
    # Stabilize very weak partials. Keep the acoustic dynamic range finite.
    db = 20 * np.log10(np.maximum(unit(partials), 0.002))
    mass = w.sum(0)
    order = (w * db).sum(0) / np.maximum(1.0, mass)
    residual = (db - order).clip(-16.0, 16.0)
    offset = 12 * np.log2(np.arange(1, LIMIT + 1))
    # Fit a smooth spectral envelope to the residual after removing harmonic order.
    x = p[:, None] + offset
    bins = np.arange(18, 134, 0.5)
    ix = np.clip(np.round(2 * (x - 18)).astype(int), 0, len(bins) - 1)

    def pool(y):
        return np.bincount(ix.ravel(), weights=y.ravel(), minlength=len(bins))

    kernel = np.exp(-0.5 * ((bins[:, None] - bins) / 2.4) ** 2)
    body = (kernel @ pool(w * residual)) / (kernel @ pool(w) + 2.0)

    def response(keys):
        return np.interp(keys[:, None] + offset, bins, body)

    local = (db - order - response(p)).clip(-12, 12)
    distance = GRID[:, None] - p
    near = np.exp(-0.5 * (distance / 2.25) ** 2)
    shape = order + response(GRID) + (near @ (local * w)) / (near @ w + 1.5)
    trust = np.clip(mass / 3, 0, 1)
    shape[:, mass < 1.0] = -60
    # Gradually strengthen the broad prior across gaps, then relinquish
    # control outside the measured register. No extrapolated narrow peaks.
    gap = np.abs(distance).min(1)
    support = (0.82 + 0.18 * np.clip(gap / 3.0, 0, 1)) * np.exp(
        -0.5 * (gap / 11.0) ** 2
    )
    return unit(10 ** (shape / 20)), trust * support[:, None]


def learn(obs):
    hz, h, mask = obs
    distinct = len(np.unique(np.rint(69 + 12 * np.log2(hz / 440.0))))
    if len(hz) < 5 or distinct < 3:
        return None
    target, trust = estimate(hz, h, mask)
    return dict(
        version=1,
        pitches=distinct,
        notes=len(hz),
        level=np.rint(10000 * target).astype(int).tolist(),
        trust=np.rint(trust * 100).astype(int).tolist(),
    )


class Register:
    def __init__(self, data, clarity):
        shape = torch.as_tensor(data["level"], dtype=torch.float32) / 10000.0
        trust = torch.as_tensor(data["trust"], dtype=torch.float32) / 100.0
        if (
            data["version"] != 1
            or shape.shape != (len(GRID), LIMIT)
            or trust.shape != shape.shape
            or not torch.isfinite(shape).all()
            or not torch.isfinite(trust).all()
            or shape.min() < 0
            or shape.max() > 1
            or trust.min() < 0
            or trust.max() > 1
        ):
            raise ValueError("Invalid register data")
        self.shape, self.trust = shape, trust
        self.state = clarity.state
        self.weight = 0.72

    def __call__(self, module, args, output):
        ctx = self.state.get()
        if ctx is None or ctx[1] is None:
            return output
        prefix, f = ctx
        amp, h, noise = output
        pos = ((69 - GRID[0] + 12 * torch.log2(f.clamp_min(1.0) / 440.0)) * 2).clamp(
            0, len(GRID) - 1
        )
        lo = pos.long().squeeze(-1).clamp(max=len(GRID) - 2)
        fraction = pos - lo.unsqueeze(-1)

        def look(table):
            return torch.lerp(table[lo], table[lo + 1], fraction)

        a = h[:, :, :LIMIT]
        scale = a.norm(dim=-1, keepdim=True).clamp_min(1.0e-7)
        target = look(self.shape)
        # No new partials at Nyquist or in bands masked by Clarity.
        ratio = (target + 0.003) / (a / scale + 0.003)
        # Preserve the receiver's own attack and velocity response. The same
        # causal, prefix-relative ramp is used by both MIDI buffers. Gesture
        # colour is applied later, so a new donor keeps its relative motion.
        time = (torch.arange(a.shape[1], dtype=a.dtype) - prefix) * (HOP / SR)
        elapsed = time.clamp_min(0.0)
        sustained = 1.0 - 0.75 * torch.exp(-elapsed / 0.055)
        strength = look(self.trust) * self.weight * sustained[None, :, None]
        adjusted = h.clone()
        adjusted[:, :, :LIMIT] = a * torch.exp2(
            strength * torch.log2(ratio).clamp(-3, 3)
        )

        def rms(x):
            return x.norm(dim=-1, keepdim=True) / (x.sum(-1, keepdim=True) + 1e-7)

        return amp * (rms(h) + 1e-8) / (rms(adjusted) + 1e-8), adjusted, noise
