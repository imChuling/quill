"""Estimate one bounded native DDSP loudness operating point per captured instrument.

This is the drive required for the right harmonic colour at neutral dynamics.
Pitch, note order, timing and absolute recording gain are never stored here.
"""

import json

import numpy as np
import torch

from desktop.match import partials
from neural.ddsp import SR


@torch.inference_mode()
def calibrate(dec, audio, rate, style):
    default = dict(drive=0.16, calibration_notes=0)
    with np.load(style, allow_pickle=False) as src:
        try:
            pairs = partials(
                audio,
                rate,
                src["reference_hz"],
                float(src["reference_hop"]),
                json.loads(str(src["meta"])),
                min(10, dec.n_harm),
                0.45 * SR,
            )
        except ValueError:
            return default
    if len(pairs) < 5:
        return default
    # The source fundamental can be weak. Compare entire normalized vectors,
    # with a floor near -54 dB to avoid fitting the microphone's noise.
    hz = torch.tensor([p for p, _ in pairs], dtype=torch.float32)[:, None, None].expand(-1, 60, 1)
    target = torch.zeros(len(pairs), min(10, dec.n_harm))
    mask = torch.zeros_like(target)
    for i, (_, v) in enumerate(pairs):
        target[i, : len(v)] = torch.tensor(v)
        mask[i, : len(v)] = 1

    def normalize(x):
        x = x * mask
        return 20 * torch.log10(0.002 + x / x.norm(dim=1, keepdim=True).clamp_min(1e-7))

    def error(d):
        harmonics = dec(hz, torch.full_like(hz, d))[1][:, -10:, : mask.shape[1]].mean(1)
        delta = (normalize(harmonics) - normalize(target)).abs()
        return ((delta * mask).sum(1) / mask.sum(1)).numpy()

    # Interleave notes sorted by pitch. Require improvement in both halves,
    # and regularize toward the original keyboard setting on short captures.
    order = np.argsort(hz[:, 0, 0].numpy())
    folds = [order[::2], order[1::2]]
    first = error(0.16)
    best = first.mean()
    drive = 0.16
    final = first
    for d in (-0.04, 0.06, 0.26, 0.36, 0.46, 0.56):
        cost = error(d)
        score = cost.mean() + 0.65 * (d - 0.16) ** 2
        if score < best and all(cost[j].mean() < first[j].mean() for j in folds):
            best, drive, final = score, d, cost
    return dict(
        drive=drive,
        calibration_notes=len(pairs),
        harmonic_error_before=float(first.mean()),
        harmonic_error_after=float(final.mean()),
    )
