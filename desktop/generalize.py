"""Choose a private DDSP starting point by sound, then fit a register-dependent
harmonic balance. No instrument label, note sequence or samples needed at play time.
"""

import json

import numpy as np
import torch

from desktop.match import partials
from neural.ddsp import DDSP, SR
from neural.neural_take import UI_TIMBRE_F0_FLOOR, ui_harm_max

LIMIT = 32
GRID = np.arange(24, 109, 0.5)


def measurements(audio, rate, style):
    with np.load(style, allow_pickle=False) as z:
        rows = json.loads(str(z["meta"]))
        notes = partials(
            audio,
            rate,
            z["reference_hz"],
            float(z["reference_hop"]),
            rows,
            LIMIT,
            0.46 * SR,
        )
    if len(notes) < 4:
        raise ValueError(
            "Auto needs four stable pitched notes. Choose a base or record a longer phrase."
        )
    hz = np.array([f for f, _ in notes])
    obs = np.zeros((len(notes), LIMIT))
    mask = np.zeros_like(obs)
    for j, (_, v) in enumerate(notes):
        obs[j, : len(v)] = v
        mask[j, : len(v)] = 1
    return hz, unit(obs), mask


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(min=1e-7)


def distance(x, y):
    # Hellinger distance on normalized partial energy, plus a quiet-partial term.
    return np.linalg.norm(x - y, axis=-1) + 0.14 * np.linalg.norm(
        np.sqrt(x) - np.sqrt(y), axis=-1
    )


@torch.inference_mode()
def predict(dec, base, obs, drive):
    hz, _, mask = obs
    floor = UI_TIMBRE_F0_FLOOR.get(base, 0)
    pitch = torch.tensor(np.maximum(hz, 1.035 * floor), dtype=torch.float32)[
        :, None, None
    ].expand(-1, 60, 1)
    h = dec(pitch, torch.full_like(pitch, drive))[1][:, -10:, :LIMIT].mean(1).numpy()
    cap = ui_harm_max(base, SR)
    if cap:
        h[:, cap:] = 0
    return unit(h * mask)


def rank(paths, obs):
    """Compare all available checkpoints on identical pitch and level probes."""
    hz, target, mask = obs
    scores = {}
    with torch.random.fork_rng(devices=[]):
        for base, path in paths.items():
            model = DDSP(dropout=0.0)
            model.load_state_dict(
                torch.load(path, map_location="cpu", weights_only=True)
            )
            model.eval()
            errors = []
            for drive in (-0.04, 0.16, 0.36, 0.56):
                pred = predict(model.dec, base, obs, drive)
                err = distance(target, pred)
                errors.append(np.mean(err) * 0.7 + np.median(err) * 0.3)
            # A voice far below its learned register is a poor extrapolator.
            floor = UI_TIMBRE_F0_FLOOR.get(base, 0)
            under = np.maximum(0, np.log2(max(1, floor) / hz))
            score = min(errors) + 0.24 * np.mean(under)
            if np.isfinite(score):
                scores[base] = round(float(score), 6)
    if not scores:
        raise ValueError("No usable DDSP starting model")
    return dict(sorted(scores.items(), key=lambda item: item[1]))


def choose(trials):
    """Do not switch on a harmonic match alone or trade away playback quality."""
    anchor = trials.get("violin")
    if not anchor:
        return min(trials, key=lambda k: trials[k]["cost"])
    eligible = ["violin"]
    for key, trial in trials.items():
        if (
            trial["played"] <= anchor["played"]
            and trial["selection"] <= anchor["selection"]
            and trial["cost"] < 0.99 * anchor["cost"]
        ):
            eligible.append(key)
    return min(eligible, key=lambda k: trials[k]["cost"])


def estimate(notes, residual, weights, query):
    # One broad harmonic profile retains odd/even structure. A local term
    # resolves register changes without interpolating a performance timeline.
    gap = np.abs(query[:, None] - notes)
    local = np.exp(-0.5 * (gap / 2.2) ** 2)
    mean = (residual * weights).sum(0) / (weights.sum(0) + 1.2)
    correction = (local @ ((residual - mean) * weights)) / (local @ weights + 1.5)
    support = np.exp(-0.5 * (gap.min(1) / 6.0) ** 2)[:, None]
    return (mean + correction) * support


def balance(model, base, obs, info):
    """Select only a correction supported across disjoint recorded pitch groups."""
    from desktop.resonance import Response
    from desktop.voicing import Instrument

    hz, target, mask = obs
    keys = 69 + 12 * np.log2(hz / 440)
    unique, group = np.unique(np.rint(keys), return_inverse=True)
    if len(unique) < 3 or len(keys) < 5:
        return None
    hooks = []
    try:
        if info.get("resonance"):
            hooks.append(
                model.dec.register_forward_hook(
                    Response(info["resonance"], model.dec.n_harm)
                )
            )
        response = Instrument(model.dec, info)
        hooks.append(model.dec.register_forward_hook(response))
        with response.key(0, 1.0):
            pred = predict(model.dec, base, obs, info["drive"])
    finally:
        for hook in hooks:
            hook.remove()
    w = mask * np.clip(np.maximum(target, pred) / 0.05, 0, 1)
    # Equalize repeated pitches. Never synthesize energy in unsupported partials.
    w /= np.sqrt(np.bincount(group)[group])[:, None]
    r = np.clip(20 * np.log10((target + 0.003) / (pred + 0.003)), -20, 20)
    options = np.array([0.0, 0.5, 0.85, 1.1])
    loss = []
    for j in range(3):
        test = group % 3 == j
        fit = ~test
        delta = estimate(keys[fit], r[fit], w[fit], keys[test])
        loss.append(
            [
                distance(
                    target[test],
                    unit(pred[test] * 10 ** (np.clip(f * delta, -14, 12) / 20)),
                ).mean()
                for f in options
            ]
        )
    loss = np.array(loss)
    best = loss.mean(0).argmin()
    if (
        not best
        or loss[:, best].mean() >= 0.975 * loss[:, 0].mean()
        or (loss[:, best] < loss[:, 0]).sum() < 2
    ):
        return None
    db = np.clip(estimate(keys, r, w, GRID) * options[best], -14, 12)
    return dict(
        version=1,
        notes=len(keys),
        pitches=len(unique),
        scale=float(options[best]),
        ratio=float(loss[:, best].mean() / loss[:, 0].mean()),
        tenths_db=np.rint(10 * db).astype(int).tolist(),
    )


class Balance:
    def __init__(self, profile, count):
        db = torch.as_tensor(profile["tenths_db"], dtype=torch.float32)
        if (
            profile["version"] != 1
            or db.shape != (len(GRID), LIMIT)
            or count < LIMIT
            or not torch.isfinite(db).all()
            or db.min() < -140
            or db.max() > 120
        ):
            raise ValueError("Invalid automatic timbre profile")
        self.table = torch.ones(len(GRID), count)
        self.table[:, :LIMIT] = torch.pow(10.0, db / 200.0)
        self.k = torch.arange(1, count + 1, dtype=torch.float32)

    def __call__(self, module, args, output):
        amp, h, noise = output
        f = args[0]
        pos = ((69 - GRID[0] + 12 * torch.log2(f.clamp_min(1.0) / 440.0)) * 2).clamp(
            0, len(GRID) - 1
        )
        lo = pos.long().squeeze(-1).clamp(max=len(GRID) - 2)
        new = h * torch.lerp(self.table[lo], self.table[lo + 1], pos - lo.unsqueeze(-1))
        active = f * self.k < SR / 2

        def rms(v):
            return (v * active).norm(dim=-1, keepdim=True) / (
                v.sum(-1, keepdim=True) + 1.0e-7
            )

        return amp * (rms(h) + 1.0e-8) / (rms(new) + 1.0e-8), new, noise


@torch.inference_mode()
def audition(model, base, valid, drive):
    """Score whole windows at the keyboard's operating level, including noise."""
    from desktop.clarity import Clarity
    from neural.ddsp import multiscale_spectral_loss

    f, l, y = valid
    q = Clarity(base, model, "balanced")
    pre = model.dec.register_forward_pre_hook(q.register)
    post = model.dec.register_forward_hook(q)
    try:
        with torch.random.fork_rng(devices=[]), q.key(0):
            torch.manual_seed(981)
            loud = drive + 0.55 * torch.tanh(
                0.48 * (l - l.mean(1, keepdim=True)) / 0.55
            )
            x = model(f, loud, noise_gain=0.6, noise_gate_db=-1.0)
    finally:
        pre.remove()
        post.remove()

    def scale(z):
        return z * 0.08 / z.square().mean(1, keepdim=True).clamp_min(1e-9).sqrt()

    return float(multiscale_spectral_loss(scale(x), scale(y)))
