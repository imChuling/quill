"""Inharmonic residual of a captured *instrument*. Fit only the existing noise bands.

Off-harmonic measurements include modulation sidebands and room reflections.
No independent noise generator and no sample playback. A cross-note gate rejects
a response that does not improve held-out local spectral balance.
"""

import json

import numpy as np
import soxr
import torch
from scipy.ndimage import gaussian_filter1d

from desktop.resonance import Response
from neural.ddsp import SR


def residual(samples, hz):
    # Treat noise relative to local sound energy. Discard harmonic main lobes
    # with a guard widening in the high register to allow for moving partials.
    n = samples.shape[-1]
    freqs = np.fft.rfftfreq(1024, 1 / SR)
    power = np.abs(np.fft.rfft(samples * np.hanning(n), 1024)) ** 2
    power /= power.sum(1, keepdims=True).clip(min=1.0e-10)
    h = hz[:, None]
    dist = np.abs(freqs - h * np.round(freqs / h))
    guard = np.minimum(0.37 * h, 1.9 * SR / n + 0.010 * freqs)
    mask = (dist >= guard) & (freqs > 55)
    bank = np.maximum(0.0, 1.0 - abs(freqs[:, None] - np.arange(17) * 500) / 500)
    weight = mask @ bank
    # Median across windows below downweights accidental pitched contamination.
    return 10 * np.log10(1.0e-9 + (power * mask) @ bank / weight.clip(min=1)), weight


@torch.inference_mode()
def learn(model, audio, rate, style, drive, profile):
    if not profile:
        return None
    with np.load(style, allow_pickle=False) as z:
        rows = json.loads(str(z["meta"]))
        track = z["reference_hz"]
        hop = float(z["reference_hop"])
    if len(rows) < 7:
        return None
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    y = soxr.resample(audio, rate, SR)
    frames = []
    levels = np.array([m["level_db"] for m in rows])
    for i, m in enumerate(rows[:: max(1, len(rows) // 80)]):
        if m["level_db"] < np.median(levels) - 14:
            continue
        for loc in [0.32, 0.50, 0.68]:
            t = m["t_on"] + loc * m["dur"]
            j = round(t / hop)
            hz = track[max(0, j - 3) : j + 4]
            if (
                len(hz) != 7
                or not np.isfinite(hz).all()
                or min(hz) < 125
                or max(hz) > 1.016 * min(hz)
            ):
                continue
            k = round(t * SR)
            if k < 384 or k + 384 > len(y):
                continue
            x = y[k - 384 : k + 384]
            if np.std(x) < 0.001:
                continue
            frames.append((i, np.median(hz), x))
    if len(frames) < 12:
        return None
    ids, f, x = map(np.asarray, zip(*frames))
    if len(set(ids)) < 7:
        return None
    hz = torch.as_tensor(f, dtype=torch.float32)[:, None, None].expand(-1, 46, 1)
    hook = model.dec.register_forward_hook(Response(profile, model.dec.n_harm))
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(507)
            pred = model(hz, torch.full_like(hz, drive), noise_gain=0.6, noise_gate_db=-1.0)[
                :, -896:-128
            ].numpy()
    finally:
        hook.remove()
    truth, w = residual(x, f)
    synth, _ = residual(pred, f)
    # About 8 kHz the anti-alias filter can dominate. Downweight extreme bands.
    usable = w > 3
    diff = np.where(usable, truth - synth, np.nan)
    # Aggregate at note level. Suppress background-dependent residuals near DC.
    data = np.stack(
        [
            np.ma.median(np.ma.masked_invalid(diff[ids == i]), axis=0).filled(0.0)
            for i in np.unique(ids)
        ]
    )
    data = np.nan_to_num(data)

    def fit(matrix):
        beta = gaussian_filter1d(np.median(matrix, axis=0), 0.82)
        beta[0] = 0.0
        return np.clip(beta * 0.72, -5.0, 4.0)

    scores = []
    for i in range(3):
        test = np.arange(len(data)) % 3 == i
        raw = data[test]
        scores.append([np.mean(abs(raw)), np.mean(abs(raw - fit(data[~test])))])
    a, b = np.array(scores).T
    if b.mean() >= 0.97 * a.mean() or (b < a).sum() < 2:
        return None
    return dict(
        version=1, notes=len(data), ratio=float(b.mean() / a.mean()), db=fit(data).round(3).tolist()
    )


class Residual:
    def __init__(self, profile, bands):
        db = np.asarray(profile["db"], float)
        if (
            profile["version"] != 1
            or db.shape != (17,)
            or not np.isfinite(db).all()
            or abs(db).max() > 5.0
        ):
            raise ValueError("Invalid captured residual")
        self.gain = torch.tensor(
            10 ** (np.interp(np.linspace(0, 16, bands), np.arange(17), db) / 20),
            dtype=torch.float32,
        )

    def __call__(self, module, args, output):
        amp, h, noise = output
        return amp, h, noise * self.gain
