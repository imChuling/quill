"""Fit local spectral changes predicted by two continuous controls only.

Differentiate within each note to suppress the static resonances, microphone
response and note-specific offsets. A pitch change and a change in excitation
can have very different effects on each partial. Do not transfer a donor's
harmonic amplitudes, spectrum, or waveform.
"""

import numpy as np
import torch

LAG = 10


def learn(freq, loud, note, frame, confidence, residual, fold):
    if len(note) < 100:
        return None
    # Three analysis steps (36 ms) approximate the decoder lag of 40 ms.
    left = np.arange(len(note) - 3)
    left = left[
        (note[left] == note[left + 3]) & (frame[left + 3] - frame[left] == 9) & (frame[left] > 8)
    ]
    if len(left) < 50:
        return None
    right = left + 3
    weight = np.minimum(confidence[left], confidence[right])
    delta_pitch = 12 * np.log2(freq[right] / freq[left])
    delta_level = loud[right] - loud[left]
    features = np.stack([delta_pitch / 0.25, delta_level / 0.25], axis=1).clip(-2, 2)
    true = residual[right] - residual[left]

    def solve(which):
        weighted = weight * which[:, None]
        gram = np.einsum("ni,nj,nk->kij", features, features, weighted)
        rhs = np.einsum("ni,nk,nk->ki", features, true, weighted)
        sol = np.linalg.solve(gram + np.diag([24.0, 24.0]), rhs[..., None])[..., 0].T
        return sol.clip(-5, 5)

    errors = []
    for i in range(3):
        test = fold[left] == i
        if not test.any():
            return None
        b = solve(~test)

        def score(e):
            return np.sum(weight[test] * np.abs(e[test])) / max(weight[test].sum(), 1.0e-4)

        errors.append([score(true), score(true - features @ b)])
    a, b = np.array(errors).T
    if b.sum() >= 0.995 * a.sum() or sum(b < a) < 2:
        return None
    return dict(
        ratio=float(b.sum() / a.sum()), slopes=solve(np.ones(len(left), bool)).round(4).tolist()
    )


def apply(slopes, f, l):
    # Only the current and previously decoded control frames. Both initial
    # and sustain passes are identical even if the control horizon differs.
    p = 12 * torch.log2(f.clamp_min(1.0) / 440.0)

    def change(x):
        return x - torch.cat([x[:, :1].expand(-1, min(LAG, x.shape[1]), -1), x[:, :-LAG]], dim=1)

    # Two first differences have a different scale from absolute spectral
    # variation. Dampen when the note jumps, e.g. during a new key prefix.
    dp = change(p)
    dl = change(l)
    u = (dp / 0.25).clamp(-2, 2) * slopes[0] + (dl / 0.25).clamp(-2, 2) * slopes[1]
    return (0.55 * u).clamp(-3, 3) * torch.exp(-0.5 * (dp / 0.65) ** 2)
