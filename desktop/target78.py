"""Target-specific acoustic response and cross-piece modulation calibration."""

from dataclasses import dataclass, replace
import numpy as np
from scipy.ndimage import gaussian_filter1d
from desktop.breath77 import AGES, SHIFT, inputs
from desktop.support74 import ramp, FPS

WEIGHTS = np.array(
    [
        [0.02888453, 0.02869703],
        [0.01874238, -0.00446845],
        [0.0016249, -0.00763427],
        [-0.03075351, -0.04731844],
        [-0.04031226, -0.06293906],
        [-0.00816266, -0.01251321],
        [-0.03350254, -0.04655571],
        [-0.08590488, 0.1596751],
        [-0.0179279, -0.52463703],
        [0.02389974, 0.03665645],
        [0.03874946, -0.00882479],
    ]
)


def design(stats, x, age):
    centre, mid, beta = stats
    rel = x - centre
    local = rel @ beta
    prior = mid + local + SHIFT[age]
    # No target prefix, note length, key number or instrument names.
    a = age / 4.0
    features = np.array([1.0, a, *x, mid[0] + 1.25, mid[2] + 0.5, local[0], local[2]])
    return prior[[0, 2]], features


def predict(stats, x, age, weights=WEIGHTS):
    prior, f = design(stats, x, age)
    return prior + np.clip(f @ weights, [-0.35, -0.55], [0.35, 0.55])


def target_table(info):
    """Receiver coefficients per dB of relative drive, not source spectra."""
    acoustic = info.get("acoustics")
    if not acoustic or not info.get("capture_spectrum"):
        return None
    try:
        slopes = np.asarray(acoustic["beta"][0], float)
        mask = np.asarray(acoustic["trust"], float)
        if (
            slopes.shape != (18,)
            or mask.shape != (89, 18)
            or not np.isfinite(slopes).all()
            or not np.isfinite(mask).all()
        ):
            return None
        return np.clip(slopes / 9, -0.8, 0.8), np.clip(mask, 0, 1)
    except (KeyError, TypeError, ValueError, IndexError):
        return None


@dataclass(frozen=True)
class Response:
    drive: np.ndarray
    slope: np.ndarray
    trust: np.ndarray
    strength: float


def prepare(action, model, table, midi, q, gap, mode):
    """Bind a fresh plan to this note only. Leave the original B and T immutable."""
    plan = getattr(action, "flow75", None)
    if (
        plan is None
        or not plan.context
        or "breath" not in plan.context
        or getattr(model, "stats", None) is None
    ):
        return
    x = inputs(q.step, q.elapsed, gap)
    if mode == "neutral":
        x = model.stats[0]
    centre, mid, beta = model.stats
    local = (x - centre) @ beta
    prior = mid + local + SHIFT
    f = np.array([1.0, 0.0, *x, mid[0] + 1.25, mid[2] + 0.5, local[0], local[2]])
    residual = f @ WEIGHTS + np.arange(5)[:, None] * 0.25 * WEIGHTS[1]
    # Development check: residual transfer was unstable on fast motion.
    # Preserve that estimate and reduce shrinkage of strongly modulated takes.
    blend = float(model.steady)
    shift = np.zeros((len(AGES), 2))
    if mode != "prior":
        shift[:, 1] = blend * np.clip(residual[:, 1], -0.55, 0.55)
    scales = np.exp(prior[:, [0, 2]] + shift)
    scales = np.clip(scales, [0.055, 0.15], [1.4, 2.0])
    meta = dict(
        mode=mode,
        steady=blend,
        fast=scales[:, 0].tolist(),
        slow=scales[:, 1].tolist(),
        spectral=False,
    )
    if table is not None and mode not in ("level", "persist"):
        slope, trust = table
        confidence = trust[int(np.clip(midi - 20, 0, 88))]
        action.support74 = replace(
            action.support74,
            response78=Response(plan.db, slope, confidence, plan.strength),
        )
        meta["spectral"] = True
    if mode != "spectrum":
        action.flow75 = replace(plan, context=dict(plan.context, target78=meta))
    action.target78 = meta


def shape(partials, response):
    """At the decoder, match the T-specific change in relative harmonic level.
    The caller restores harmonic RMS. No excitation of missing partials."""
    import torch

    n = min(len(response.drive), partials.shape[1])
    if n <= 55 or partials.shape[-1] != 18:
        return partials
    a = partials[:, :n]
    ref = a.norm(dim=-1, keepdim=True).clamp_min(1.0e-7)
    h = a / ref
    # Geometric centre per partial, no pitch table or gain taken from B.
    log = h.clamp_min(0.002).log()
    diff = log - log[:, 50:].mean(1, keepdim=True)
    z = response.drive[:n]
    z = z - z[50:].mean()
    control = np.clip(z, -3.0, 3.0)[:, None] * response.slope
    wet = ramp((np.arange(n) / FPS - 0.21) / 0.17)
    weight = response.strength * wet[:, None] * (0.34 + 0.44 * response.trust)
    target = a.new_tensor(control * (np.log(10) / 20))
    delta = (target - diff).clamp(-0.28, 0.28) * a.new_tensor(weight)
    # Suppress correction of near-null harmonics.
    out = partials.clone()
    out[:, :n] = a * torch.exp(delta * (h / 0.018).clamp(max=1))
    return out


def realize(db, t, profile):
    """Worker-side output feedback. Preserve the onset, sign and ordering.
    Operates on the current synthesis buffer, with no MIDI lookahead."""
    if len(t) < 57:
        return 0.0
    slow = gaussian_filter1d(db, 5)
    fine = db - slow
    broad = slow - gaussian_filter1d(slow, 31)
    delta = np.zeros_like(db)
    for band, curve, floor, limit in [
        (fine, "fast", 0.055, 0.92),
        (broad, "slow", 0.15, 1.25),
    ]:
        desired = np.interp(t, AGES, profile[curve])
        spread = np.sqrt(gaussian_filter1d(band * band, 15))
        gain = np.clip(desired / np.maximum(spread, floor), 0.34, 2.0)
        delta += np.clip(band * (gain - 1), -limit, limit) * ramp(spread / floor)
    return (
        (0.36 + 0.52 * profile["steady"])
        * ramp((t - 0.49) / 0.20)
        * ramp((db + 44) / 15)
        * np.clip(delta, -1.65, 1.65)
    )
