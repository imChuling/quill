"""Estimate how one *receiving* instrument changes colour with dynamics and attack.

The compact response contains regression coefficients only. There are no
per-note tables, donor harmonics, timing sequences, or recorded waveforms.
"""

import json
from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d

from desktop.resonance import Response
from neural.ddsp import HOP, SR

ONSET = ContextVar("quill_key_attack", default=None)
PARTS = 18
FPS = SR / HOP


def _observe(y, rate, starts, freq):
    """Pitch-synchronous peak measurements with confidence from off-harmonic energy."""
    center = starts[:, None] * rate
    offset = np.arange(-256, 256) / 64.0
    x = center + offset * rate / freq[:, None]
    idx = np.floor(x).astype(int).clip(0, len(y) - 2)
    windows = y[idx] + (y[idx + 1] - y[idx]) * (x - idx).clip(0, 1)
    ft = abs(np.fft.rfft(windows * np.hanning(len(offset)), n=1024, axis=1))
    k = np.arange(1, PARTS + 1)
    # Use the strongest bin within a quarter of one partial spacing.
    h = ft[:, 16 * k[:, None] + np.arange(-3, 4)].max(2)
    floor = 0.5 * (ft[:, 16 * k - 8] + ft[:, 16 * k + 8])
    ok = k * freq[:, None] < min(0.44 * rate, 0.46 * SR)
    confidence = ok * np.clip((h - floor) / (h + 1.0e-6), 0, 1)
    return h * ok, confidence, ok


def _normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1.0e-8)


@torch.inference_mode()
def learn(model, audio, rate, style, drive, resonance):
    """Evaluate short-time changes after accounting for the fitted 0.13 response."""
    if not resonance or model.dec.n_harm < PARTS:
        return None
    with np.load(style, allow_pickle=False) as z:
        rows = json.loads(str(z["meta"]))
        track = z["reference_hz"]
        hop = float(z["reference_hop"])
        levels = z["reference_db"]
        step = float(z["reference_level_hop"])
        t0 = float(z["reference_level_start"])
    if len(rows) < 8:
        return None
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    # Use the same relative control convention at all recording gains.
    centre = np.median([r["level_db"] for r in rows])
    t = np.arange(130) / FPS
    controls = []
    for row in rows[:: max(1, len(rows) // 90)]:
        length = row["dur"]
        key = round(row["midi"])
        if length < 0.125 or row["level_db"] < centre - 16 or not 40 <= key <= 94:
            continue
        expected = 440 * 2 ** ((key - 69) / 12)
        time = t + row["t_on"]
        hz = np.interp(time / hop, np.arange(len(track)), track)
        good = (abs(hz / expected - 1) < 0.046) & (t < 0.81 * length) & (t >= 0.012)
        if good.sum() < 18:
            continue
        hz = np.interp(t, t[good], hz[good])
        db = np.interp((time - t0) / step, np.arange(len(levels)), levels) - centre
        ctl = (drive + gaussian_filter1d(db, 2) / 18).clip(-1.2, 0.95)
        controls.append((time, hz, ctl, good, key))
    if len(controls) < 7 or len(set(c[-1] for c in controls)) < 3:
        return None
    times, freq, loud, ok, keys = [np.array(v) for v in zip(*controls)]
    f, l = [torch.tensor(x, dtype=torch.float32)[:, :, None] for x in (freq, loud)]
    filt = Response(resonance, model.dec.n_harm)
    pred = filt(model.dec, (f, l), model.dec(f, l))[1][:, :, :PARTS].numpy()
    note, j = np.where(ok & (np.arange(len(t)) % 3 == 0))
    h, w, active = _observe(audio, rate, times[note, j], freq[note, j])
    pred = _normalize(pred[note, j] * active)
    h = _normalize(h)
    w *= np.minimum(1.0, h / 0.025)
    # Give each note a comparable total weight irrespective of duration.
    w *= (14 / np.maximum(8, np.bincount(note)[note]))[:, None]
    err = (20 * np.log10((h + 0.003) / (pred + 0.003))).clip(-10, 10)
    # A stable term, a dynamic slope across levels, and a short early transient.
    # Centre the slope at this receiver's calibrated neutral decoder setting.
    energy = ((loud[note, j] - drive) * 2).clip(-1, 1)
    early = np.exp(-t[j] / 0.055)
    x = np.stack([np.ones(len(early)), energy, early], axis=1)

    def fit(selected):
        wt = w * selected[:, None]
        gram = np.einsum("nk,ni,nj->kij", wt, x, x)
        rhs = np.einsum("nk,nk,ni->ki", wt, err, x)
        return np.linalg.solve(gram + np.diag([95.0, 38.0, 16.0]), rhs[..., None])[..., 0].T

    # Block by semitone so repeated pitches never occur on both sides.
    # Validate the extra response only; the decoder already saw this take.
    fold = np.unique(keys, return_inverse=True)[1][note] % 3
    from desktop.modulation import learn as motion_fit

    motion = motion_fit(freq[note, j], loud[note, j], note, j, w, err, fold)
    losses = []
    options = np.array([[0, 0, 0], [0, 1, 1], [1, 1, 1], [0, 0, 1], [1, 0, 0]])
    for i in range(3):
        train = fold != i
        beta = fit(train)

        def loss(choice):
            correction = (x[~train] @ (beta * choice[:, None])).clip(-4, 4)
            adj = _normalize(pred[~train] * 10 ** (correction / 20))
            return float(
                (abs(np.sqrt(h[~train]) - np.sqrt(adj)) * w[~train]).sum()
                / w[~train].sum().clip(min=1e-8)
            )

        losses.append([loss(opt) for opt in options])
    losses = np.asarray(losses)
    winner = losses.mean(0).argmin()
    if (
        losses[:, winner].mean() >= 0.994 * losses[:, 0].mean()
        or sum(losses[:, winner] < losses[:, 0]) < 2
    ):
        if motion is None:
            return None
        winner = 0
    beta = fit(np.ones(len(x), bool)) * options[winner][:, None]
    return dict(
        version=1,
        notes=len(controls),
        drive=float(drive),
        support=[int(keys.min()), int(keys.max())],
        choice=options[winner].tolist(),
        ratio=float(losses[:, winner].mean() / losses[:, 0].mean()),
        motion=motion,
        beta=np.round(beta, 4).tolist(),
    )


class Voicing:
    def __init__(self, data, n):
        values = np.asarray(data["beta"], dtype=float)
        a, b = map(float, data["support"])
        if (
            data["version"] != 1
            or values.shape != (3, PARTS)
            or n < PARTS
            or not np.isfinite(values).all()
            or abs(values).max() > 20
            or not 40 <= a < b <= 94
            or not -0.04 <= data["drive"] <= 0.56
        ):
            raise ValueError("Invalid native timbre response")
        self.beta = torch.as_tensor(values, dtype=torch.float32)
        self.neutral = data["drive"]
        self.register = (a, b)
        self.k = torch.arange(1, n + 1, dtype=torch.float32)
        self.slopes = None
        if data.get("motion"):
            vals = np.asarray(data["motion"]["slopes"])
            if vals.shape != (2, PARTS) or not np.isfinite(vals).all() or abs(vals).max() > 5:
                raise ValueError("Invalid motion slopes")
            self.slopes = torch.as_tensor(vals, dtype=torch.float32)

    def __call__(self, module, args, output):
        ctx = ONSET.get()
        f, l = args[:2]
        amp, h, noise = output
        a, b = self.register
        pitch = 69 + 12 * torch.log2(f.clamp_min(1.0) / 440.0)
        support = torch.exp(-0.5 * ((pitch - pitch.clamp(a, b)) / 3.0) ** 2)
        mean, slope, attack = self.beta
        db = mean + ((l - self.neutral) * 2).clamp(-1, 1) * slope
        if ctx is not None:
            offset, weight = ctx
            t = (torch.arange(f.shape[1], dtype=torch.float32) - offset) / FPS
            early = torch.where(t >= 0, torch.exp(-t / 0.055), 0.0)
            db = db + early[None, :, None] * weight * attack
        if self.slopes is not None:
            from desktop.modulation import apply

            db = db + apply(self.slopes, f, l)
        adjusted = h.clone()
        adjusted[:, :, :PARTS] *= torch.pow(10.0, support * db.clamp(-4, 4) / 20.0)
        mask = f * self.k < SR / 2

        def energy(x):
            return (x * mask).norm(dim=-1, keepdim=True) / (x.sum(-1, keepdim=True) + 1.0e-7)

        return amp * (energy(h) + 1.0e-9) / (energy(adjusted) + 1.0e-9), adjusted, noise


class Instrument:
    """Apply a private voice's calibration only inside the current key's decode."""

    def __init__(self, dec, info):
        from desktop.residual_fit import Residual

        self.colour = Voicing(info["voicing"], dec.n_harm) if info.get("voicing") else None
        self.residual = Residual(info["residual"], dec.n_noise) if info.get("residual") else None

    @contextmanager
    def key(self, prefix, weight):
        token = ONSET.set((prefix, weight))
        try:
            yield
        finally:
            ONSET.reset(token)

    def __call__(self, module, args, output):
        if ONSET.get() is None:
            return output
        if self.colour:
            output = self.colour(module, args, output)
        if self.residual:
            output = self.residual(module, args, output)
        return output
