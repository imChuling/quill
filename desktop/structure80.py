"""Single-take conditional curves. All fitting happens before MIDI input."""

from functools import lru_cache
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import lfilter
from desktop.position79 import features
from desktop.drive import pulses
from desktop.support74 import estimate

# Relative levels after the onset. No target key duration is required.
AGE = np.arange(11) * 0.08 + 0.14


def examples(bank):
    ref = getattr(bank, "reference", None)
    hop = getattr(ref, "level_hop", None)
    if not hop or getattr(ref, "levels", None) is None or not bank.meta:
        return {}
    spec = estimate(ref.levels, hop)
    if not spec or spec["free"]:
        return {}
    db = np.asarray(ref.levels, float)
    notes = sorted(bank.meta, key=lambda m: m["t_on"])
    starts = np.array([m["t_on"] - ref.level_start for m in notes])
    grid = np.arange(len(db)) * hop
    narrow = 10 * np.log10(
        gaussian_filter1d(10 ** (0.1 * db.clip(-100, 12)), 0.018 / hop)
    )
    marks = []
    pulses(narrow, hop, starts, positions=marks)
    stops = {j: (a, b) for j, a, b in marks if abs(a * hop - starts[j]) <= 0.20}
    slow = gaussian_filter1d(db, 0.042 / hop)
    rows = {"sustain": [], "pulsed": []}
    for i, m in enumerate(notes[:512]):
        dt = starts[i] - starts[i - 1] if i else 0.42
        if dt <= 0:
            continue
        step = round(m["midi"]) - round(notes[i - 1]["midi"]) if i else 0
        x = features(step, dt, dt - notes[i - 1]["dur"] if i else 2.0)
        if i in stops:
            a, b = stops[i]
            # One falling flank only. Never introduce another attack under a held key.
            t = np.minimum(
                AGE - 0.14 + max(0.085, grid[a] - starts[i]), grid[b] - starts[i]
            )
            z = np.interp(starts[i] + t, grid, narrow)
            if z[0] - z[-1] >= 6:
                rows["pulsed"].append((x, np.minimum.accumulate(z - z[0]).clip(-20, 0)))
        elif m["dur"] >= 0.70:
            end = min(
                m["dur"],
                starts[i + 1] - starts[i] if i + 1 < len(notes) else m["dur"],
                grid[-1] - starts[i],
            )
            if end < 0.70:
                continue
            # Right censor near release. Do not treat key release as an expressive dip.
            z = np.interp(starts[i] + np.minimum(AGE, end - 0.14), grid, slow)
            if z.min() > -62 and np.ptp(z) < 14:
                rows["sustain"].append((x, (z - z[0]).clip(-8, 7)))
    return rows


def fit(rows):
    """Joint time regression with adjacent velocity regularization."""
    if len(rows) < 3:
        return None
    x, z = map(np.stack, zip(*rows))
    centre = x.mean(0)
    x = x - centre
    base = np.median(z, axis=0)
    # Fit deviations with robust clipping. Penalize curvature in successive
    # time coefficients, using a tiny eigenproblem at behavior load.
    d = np.diff(np.eye(len(AGE)), n=2, axis=0)
    eig, v = np.linalg.eigh(x.T @ x)
    scale, u = np.linalg.eigh(d.T @ d)
    residual = np.clip(z - base, -5, 5)
    beta = v @ ((v.T @ x.T @ residual @ u) / (2.5 + eig[:, None] + 4 * scale)) @ u.T
    return centre, base, beta, len(rows)


def learn(bank):
    return {
        kind: model
        for kind, rows in examples(bank).items()
        if (model := fit(rows)) is not None
    }


def predict(model, x, kind, mode):
    centre, base, beta, n = model
    z = base.copy()
    if mode != "mean":
        z += np.clip((x - centre) @ beta, -3.0, 3.0)
    z -= z[0]
    if kind == "pulsed":
        z = np.minimum.accumulate(z).clip(-20, 0)
    else:
        z = z.clip(-8, 7)
    if mode == "permute":
        z[1:] = z[:0:-1].copy()
    return z


def prepare(action, models, receiver, q, gap, strength, mode):
    kind = getattr(action, "local_kind", None)
    if (
        not models
        or kind not in models
        or receiver is None
        or q is None
        or gap is None
        or strength <= 0
    ):
        return
    model = models[kind]
    z = predict(model, features(q.step, q.elapsed, gap), kind, mode)
    action.structure80 = dict(
        kind=kind,
        n=model[-1],
        db=z.tolist(),
        rate=float(receiver.rate),
        amount=float(min(1.0, strength)),
        dynamic=mode != "static",
    )


@lru_cache(maxsize=6)
def grid(n, k):
    # Repeated preview and full buffers share this immutable worker grid.
    return np.arange(n * k) / k - 0.5, np.arange(n)


def render(y, sr, plan):
    """Follow target energy on the sustain worker. Leave fast motion and the attack alone."""
    k = round(0.01 * sr)
    n = min(len(y) // k, 340)
    if n < 54:
        return y
    t = (np.arange(n) + 0.5) * k / sr
    x = y[: n * k].reshape(n, k)
    power = np.einsum("ij,ij->i", x, x) / k
    db = 10 * np.log10(gaussian_filter1d(power, 3.4) + 1e-12)
    if np.mean(db[11:17]) < -56:
        return y
    level = db - np.mean(db[11:17])
    target = np.interp(t, AGE, plan["db"])
    # Difference of two causal power followers. A ringing T stores more
    # energy through a withdrawn gesture. Limit compensation for quiet tails.
    if plan["dynamic"]:
        tau = np.clip(1.6 / plan["rate"], 0.022, 0.22)
        a = np.exp(-0.01 / tau)
        e = 10 ** (0.1 * target)
        stored = lfilter([1 - a], [1, -a], e, zi=[a * e[0]])[0]
        target = 10 * np.log10(0.28 * e + 0.72 * stored)
    pulse = plan["kind"] == "pulsed"
    change = (target - level).clip(-8, 0 if pulse else 4.5)
    if pulse:
        # Preserve a depleted tail. A compensating boost would sound like a new onset.
        change = np.minimum.accumulate(change)
    wet = np.clip((t - 0.14) / 0.115, 0, 1) * np.clip((3.25 - t) / 1.65, 0, 1)
    if pulse:
        wet = np.clip((t - 0.14) / 0.115, 0, 1)
    else:
        wet *= np.clip((db + 66) / 15, 0, 1)
    gain = 10 ** (
        0.05
        * plan["amount"]
        * (0.78 if pulse else 0.67)
        * wet
        * gaussian_filter1d(change, 2.4)
    )
    out = y.copy()
    u, v = grid(n, k)
    out[: n * k] *= np.interp(u, v, gain)
    if pulse:
        out[n * k :] *= gain[-1]
    return out
