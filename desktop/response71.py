"""Receiver-calibrated slow dynamics. No waveform, pitch or T identity in B.

A take supplies relative excursions only. Measure the remaining imbalance after
the existing receiver projection, then adjust supported upper/lower partials.
The level and harmonic paths operate on note workers, never the audio callback.
"""

from dataclasses import dataclass
import numpy as np
from desktop.boundary import ramp
from desktop.effort68 import FPS
from desktop.sequence70 import slow


@dataclass(frozen=True)
class Target:
    level: np.ndarray
    colour: np.ndarray
    weight: np.ndarray
    valid: np.ndarray


def robust(paths, size):
    # Fewer notes remain at late ages. Fade before losing common support.
    x = np.full((len(paths), size), np.nan, dtype=np.float32)
    for k, path in enumerate(paths):
        n = min(size, len(path))
        x[k, :n] = path[:n]
    count = np.sum(np.isfinite(x), axis=0)
    ok = count >= 3
    centre = np.zeros(size, np.float32)
    weight = centre.copy()
    if ok.any():
        z = x[:, ok]
        med = np.nanmedian(z, axis=0)
        centre[ok] = med
        mad = np.nanmedian(abs(z - med), axis=0)
        weight[ok] = 1 / (1 + (mad / 4) ** 2)
    mass = slow(weight, 0.045)
    return slow(centre * weight, 0.045) / np.maximum(0.2, mass), mass


class Contours:
    def __init__(self, seq, meta, colour):
        # Use a fixed minimum horizon to avoid many short attacks dominating
        # the early part of a sustained movement.
        self.targets = {}
        rows = [i for i in seq.rows if seq.items[i].end >= 0.72]
        self.support = len(rows)
        if not rows:
            return
        size = min(int(FPS * 1.6), max(len(seq.items[i].level) for i in rows))
        t = np.arange(size) / FPS
        levels = [seq.items[i].level for i in rows]
        level, weight = robust(levels, size)
        balances = {}
        if colour is not None and len(colour) > 1:
            for i in seq.rows:
                v = seq.body[i].balance[: min(size, len(seq.items[i].level))]
                if not np.any(v):
                    continue
                mask = np.isfinite(
                    np.interp(
                        (meta[i]["t_on"] + t[: len(v)]) * 100,
                        np.arange(len(colour)),
                        colour,
                        left=np.nan,
                        right=np.nan,
                    )
                )
                balances[i] = np.where(mask, v, np.nan)
        tone, trust = robust([balances[i] for i in rows if i in balances], size)
        for i in seq.rows:
            item = seq.items[i]
            own = np.clip((item.end - t) / 0.14, 0, 1)
            own = own * own * (3 - 2 * own)
            # Same source index as the existing selector, with partial pooling
            # towards the supported within-take trajectory.
            common = np.clip(weight * 0.84, 0, 1)
            base = np.pad(
                item.level[:size], (0, max(0, size - len(item.level))), mode="edge"
            )
            energy = slow(level * common + base * (1 - common), 0.036)
            valid = np.zeros(size)
            value = np.zeros(size)
            if i in balances:
                v = balances[i]
                valid[: len(v)] = np.isfinite(v)
                value[: len(v)] = np.nan_to_num(v)
            valid = slow(valid * own, 0.038)
            blend = trust * 0.78
            a = valid * (1 - blend)
            b = blend + a
            z = (value * a + tone * blend) / np.maximum(0.18, b)
            # End before a low-confidence tail and leave the first DDSP
            # attack pass entirely unchanged.
            env = ramp((t - 0.16) / 0.095) * ramp((size / FPS - t) / 0.13)
            self.targets[i] = Target(
                energy,
                slow(z, 0.028),
                (env * np.maximum(own, weight)).astype(np.float32),
                (env * np.clip(b * 1.25, 0, 1)).astype(np.float32),
            )

    def attach(self, gesture, amount):
        report = getattr(gesture, "sequence_report", None)
        if report is None or amount <= 0:
            return
        target = self.targets.get(report["row"])
        if target is not None:
            gesture.response71 = (
                target,
                min(1.0, float(amount)),
                self.level,
                self.colour,
            )

    level = True
    colour = True


def shape_level(goal, plan):
    """Work on a private note target. Leave attack, fast movement and rests intact."""
    target, strength, enabled, _ = plan
    n = min(len(goal), len(target.weight))
    if not enabled or n <= 40:
        return goal
    raw = goal[:n]
    base = raw[20:32].mean()
    actual = slow(raw, 0.043)
    error = target.level[:n] - (actual - base)
    d = 3.8 * np.tanh(error / 3.8) * strength * target.weight[:n]
    d = np.minimum(d, 3.0 * ramp((raw + 27) / 12))
    result = goal.copy()
    result[:n] = np.where(target.weight[:n] > 0, (raw + d).clip(-48, 11), raw)
    return result


def calibrate(partials, trust, slope, plan, receiver=None):
    """Inference-only CPU hook. Input has shape (1, frames, harmonic orders).

    The first-pass buffer stays bit-identical. A power-preserving projection
    follows this hook. Do not lift silent partials or extrapolate across gaps.
    """
    target, strength, _, enabled = plan
    n = min(partials.shape[1], len(target.valid))
    if (
        not enabled
        or n <= 40
        or partials.shape[0] != 1
        or partials.shape[-1] < 6
        or partials.device.type != "cpu"
        or not target.valid[:n].any()
    ):
        return partials
    values = partials.detach().numpy()[0, :n]
    conf = trust.detach().numpy()[0, :n, :6]
    power = values[:, :6] ** 2
    lo = power[:, :2].sum(axis=1)
    hi = power[:, 2:].sum(axis=1)
    floor = np.maximum(lo + hi, 1e-12)
    # Measure locally around the *receiver's own* attack. Its absolute timbre
    # and the existing velocity-dependent response are never supplied by B.
    ratio = 10 * np.log10((hi + 1e-14) / (lo + 1e-14))
    voiced = (lo > floor * 0.006) & (hi > floor * 0.0005) & (floor > 1.0e-10)
    anchor = ratio[20:35][voiced[20:35]]
    if len(anchor) < 10:
        return partials
    actual = slow(np.clip(ratio - np.median(anchor), -14, 14), 0.035)
    # Expected upper/lower differential for a 9 dB change in this T.
    # Weight using the active partials so weak or absent bands cannot decide.
    weights = power[20:35].mean(axis=0)
    beta = slope.detach().numpy()[:6]
    sensitivity = np.dot(weights[2:], beta[2:]) / max(
        1e-12, weights[2:].sum()
    ) - np.dot(weights[:2], beta[:2]) / max(1e-12, weights[:2].sum())
    response = np.tanh(sensitivity / 6)
    desired = (0.72 + 0.24 * response) * target.colour[
        :n
    ] + 0.24 * response * target.level[:n]
    evidence = np.sum(conf * power, axis=1) / floor
    gate = slow(voiced.astype(np.float32) * np.minimum(1, evidence * 2), 0.035)
    if receiver is None:
        delta = 4.6 * np.tanh((desired - actual) / 4.6) * target.valid[:n] * strength * gate
    else:
        from desktop.nonlinear72 import differential
        delta = differential(target, receiver, actual, response, gate, n) * target.valid[:n] * strength
    # Opposing broad bands retain relative relationships within each group.
    # RMS restoration in Spectrum bounds the output and preserves DDSP power.
    gain = np.exp2(delta / 12.0412)
    out = partials.clone()
    v = out.detach().numpy()[0, :n]
    v[:, :2] /= gain[:, None]
    v[:, 2:] *= gain[:, None]
    return out
