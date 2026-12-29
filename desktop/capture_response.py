"""Single-take adaptation. Only T carries spectral statistics. B supplies relative
changes in energy indexed by elapsed key time, never a waveform or note sequence.
"""

from contextvars import ContextVar

import numpy as np
from scipy.ndimage import gaussian_filter1d

from desktop.boundary import ramp

ACTIVE = ContextVar("quill_single_take", default=False)
KEYS = np.arange(20, 109)
PARTS = 18


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1.0e-8)


def pool(obs):
    """Robust centre on normalized amplitudes, equal weight per played note.
    Avoid the log-floor bias of averaging partials near deep spectral nulls.
    """
    if obs is None:
        return
    ids, pitch, age, level, weight, db = obs
    a = np.power(10.0, db / 20.0)
    values = []
    for row in np.unique(ids):
        ix = (ids == row) & (age >= 0.063) & (level > -14)
        if ix.sum() < 2:
            continue
        centre = np.median(pitch[ix])
        ix &= abs(pitch - centre) < 0.52
        if ix.sum() < 2:
            continue
        w = weight[ix]
        ok = w.sum(0) > 0
        h = normalize(np.median(a[ix], axis=0) * ok)
        if h.max() > 0.1 and np.isfinite(h).all():
            values.append((centre, h, ok))
    if len(values) < 5:
        return
    p, h, m = map(np.asarray, zip(*values))
    groups = np.rint(p).astype(int)
    keys = np.unique(groups)
    if len(keys) < 3:
        return
    result = []
    for k in keys:
        v = h[groups == k]
        d = np.linalg.norm(v - np.median(v, axis=0), axis=1)
        confidence = 1 / (1 + (d / 0.35) ** 2)
        support = m[groups == k] * confidence[:, None]
        result.append(normalize((support * v).sum(0) / support.sum(0).clip(min=1.0e-6)))
    return keys, np.array(result), np.array([m[groups == k].any(0) for k in keys])


def predict(keys, h, mask, query, width):
    dist = np.abs(query[:, None] - keys)
    kernel = np.exp(-0.5 * (dist / width) ** 2)
    # Pool over harmonic order across gaps. Nearest pitch information dominates
    # within register. Never infer extra overtones from unmeasured zeros.
    prior = (h * mask).sum(0) / mask.sum(0).clip(min=1)
    mass = kernel @ mask
    shape = (kernel @ (h * mask) + 0.32 * prior) / (mass + 0.32)
    confidence = np.minimum(1.0, mask.sum(0) / 3.0) * (0.55 + 0.45 * mass / (mass + 0.4))
    confidence *= np.exp(-0.5 * (dist.min(1)[:, None] / 10.0) ** 2)
    return normalize(shape), confidence


def fit(obs):
    data = pool(obs)
    if data is None:
        return
    k, h, m = data

    def loss(width):
        pred = []
        for i, q in enumerate(k):
            use = k != q
            shape, _ = predict(k[use], h[use], m[use], k[i : i + 1], width)
            pred.append(normalize(shape[0] * m[i]))
        return float(np.mean(np.linalg.norm(np.array(pred) - h, axis=1)))

    width = min((0.85, 1.8, 3.6, 7.0), key=loss)
    error = loss(width)
    shape, trust = predict(k, h, m, KEYS, width)
    # Leave-one-pitch prediction measures reliability *between* keys only.
    # It should not average out a recorded resonance on the key itself.
    trust *= np.clip(1.15 - 1.85 * error, 0.12, 0.75)
    for i, key in enumerate(k):
        if KEYS[0] <= key <= KEYS[-1]:
            j = key - KEYS[0]
            shape[j] = h[i]
            trust[j] = 0.87 * m[i]
    return dict(
        version=1,
        pitches=len(k),
        width=width,
        error=round(error, 5),
        shape=shape.round(5).tolist(),
        trust=trust.round(5).tolist(),
    )


class Spectrum:
    """Receiver-only correction after normal DDSP articulation. Preserve RMS."""

    def __init__(self, data, clarity, acoustic=None):
        import torch

        self.table = torch.as_tensor([data["shape"], data["trust"]], dtype=torch.float32)
        if (
            data["version"] != 1
            or self.table.shape != (2, len(KEYS), PARTS)
            or not torch.isfinite(self.table).all()
            or self.table.min() < 0
            or self.table.max() > 1
        ):
            raise ValueError("Invalid captured spectrum")
        self.state = clarity.state
        self.slope = acoustic.beta[0] if acoustic is not None else None

    def __call__(self, module, args, output):
        drive = ACTIVE.get()
        if drive is False:
            return output
        import torch
        from neural.ddsp import SR, HOP

        ctx = self.state.get()
        if ctx is None or ctx[1] is None:
            return output
        off, hz = ctx
        amp, h, noise = output
        a = h[:, off:, :PARTS]
        if a.shape[1] == 0 or a.shape[-1] != PARTS:
            return output
        pos = (69 - KEYS[0] + 12 * torch.log2(hz[:, off:].clamp_min(1.0) / 440.0)).clamp(
            0, len(KEYS) - 1
        )
        ix = pos.long().squeeze(-1).clamp(max=len(KEYS) - 2)
        target, trust = torch.lerp(self.table[:, ix], self.table[:, ix + 1], pos - ix.unsqueeze(-1))
        # Keep the model's onset, touch and rapid changes. Interpolate direction
        # rather than multiplying fragile small harmonics by unbounded gains.
        age = torch.arange(a.shape[1], dtype=a.dtype)[None, :, None] * (HOP / SR)
        # Lower confidence at an unobserved key. Leave the existing
        # continuous DDSP register response in charge across large gaps.
        reliable = ((trust - 0.55) / 0.32).clamp(0.0, 1.0)
        mix = trust * (0.08 + 0.92 * reliable) * (0.86 - 0.68 * torch.exp(-age / 0.066))

        def norm(v):
            return v.norm(dim=-1, keepdim=True).clamp_min(1.0e-8)

        target = target * (a / (a + 0.00004))
        projected = target * norm(a) / norm(target)
        new = torch.lerp(a, projected, mix)
        plan = None
        extra = []
        if isinstance(drive, tuple):
            drive, plan, *extra = drive
        if self.slope is not None and isinstance(drive, np.ndarray):
            from desktop.resonant_actions import color
            new = color(new, trust, drive, self.slope)
            if plan is not None:
                from desktop.response71 import calibrate
                if extra and extra[0] is not None:
                    new = calibrate(new, trust, self.slope, plan, extra[0])
                else:
                    new = calibrate(new, trust, self.slope, plan)
        if len(extra)>1 and extra[1] is not None:
            from desktop.support74 import colour
            new = colour(new,extra[1])
        if len(extra)>2:
            receiver, key = extra[2]
            new = receiver.spectrum(key, new, age)
        if len(extra)>3 and extra[3] is not None:
            new = extra[3].shape(new, hz[:, off:], SR / HOP)
        changed = h.clone()
        changed[:, off:, :PARTS] = new * (norm(a) / norm(new))
        ratio = changed.sum(-1, True) / h.sum(-1, True).clamp_min(1.0e-8)
        return amp * ratio, changed, noise


TIME = np.arange(0.0, 1.501, 0.01)


class Phrasing:
    """Estimate the progression of a held gesture, with right-censored notes.
    Learn adjacent increments using the same set of notes at both endpoints.
    """

    def __init__(self, bank):
        self.curves = {}
        self.prior = None
        ref = getattr(bank, "reference", None)
        if ref is None or not 0.001 <= getattr(ref, "level_hop", 0) <= 0.05:
            return
        db = np.asarray(ref.levels, float)
        if db.size < 20 or not np.isfinite(db).all():
            return
        db = gaussian_filter1d(db, 0.023 / ref.level_hop)
        floor = np.percentile(db, 85) - 21
        events = sorted(enumerate(bank.meta), key=lambda v: v[1]["t_on"])
        for j, (i, m) in enumerate(events):
            start = m["t_on"]
            stop = min(
                m["dur"], events[j + 1][1]["t_on"] - start if j + 1 < len(events) else np.inf
            )
            ix = (TIME + start - ref.level_start) / ref.level_hop
            valid = (TIME < stop - 0.045) & (ix >= 0) & (ix < len(db) - 1)
            if not valid[10] or valid.sum() < 22:
                continue
            y = np.interp(ix, np.arange(len(db)), db)
            centre = np.mean(y[8:13])
            if centre < floor:
                continue
            # Cut at the first deep valley instead of replaying a renewal.
            valid &= np.minimum.accumulate(np.where(TIME < 0.1, 0, y - centre)) > -16
            self.curves[i] = np.where(valid, np.clip(y - centre, -12, 8), np.nan)
        if len(self.curves) < 3:
            return
        x = np.array(list(self.curves.values()))
        delta = np.diff(x, axis=1)
        support = np.isfinite(delta).sum(0)
        pooled = np.nansum(delta.clip(-0.34, 0.34), axis=0) / (support + 1.5)
        base = gaussian_filter1d(np.r_[0, np.cumsum(pooled)], 3)
        self.prior = base - base[10]

    def apply(self, g, row, fps, strength):
        if self.prior is None or strength <= 0 or not hasattr(g, "boundary"):
            return
        if getattr(g, "fall_db_s", 0) or getattr(g, "local_kind", None) == "impact":
            return
        b = g.boundary
        target = b.goal
        if len(target) < 0.22 * fps:
            return
        link = getattr(g, "linked", None) or {}
        selected = link.get("unified_row", link.get("row", row))
        curve = self.curves.get(selected)
        if curve is None:
            return
        # Partial pooling only where the actual selected event was observed.
        # Use a shared *relative* anchor to preserve accent and join depth.
        last = TIME[np.isfinite(curve)][-1]
        if last < 0.22:
            return
        t = np.arange(len(target)) / fps
        observed = np.nan_to_num(curve)
        shape = 0.93 * observed + 0.07 * self.prior
        shape -= np.mean(shape[10:15])
        anchor = np.mean(target[(t >= 0.10) & (t <= 0.14)])
        if anchor < -32:
            return
        blend = ramp((t - 0.14) / 0.065) * ramp((last - t) / 0.115)
        residual = anchor + np.interp(t, TIME, shape) - target
        correction = min(1.0, strength) * blend * 5.0 * np.tanh(residual / 5.0)
        correction = np.minimum(correction, 2.8 * ramp((target + 35) / 12))
        b.goal = (target + correction).clip(-48.0, 10.0)
