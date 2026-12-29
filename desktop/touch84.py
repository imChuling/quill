"""Continuous articulation evidence. Fit on B load, colour from T only at playback."""

from functools import lru_cache

import numpy as np
from scipy.ndimage import uniform_filter1d

from desktop.decision82 import features


# Time relative to the local minimum, not to a potentially delayed note tag.
TIMES = np.array([0, 10, 20, 35, 55, 80], float)
GRID = np.arange(-120, 121, 5)
WIDTH = np.array([1.25, 0.88, 0.70, 1.30, 3.4])


def observe(ref, t, step):
    """Reject plateau changes, isolated notches and unsupported pitch steps."""
    a = (t - ref.level_start + GRID * 0.001) / ref.level_hop
    if not np.isfinite(a).all() or a[0] < 0 or a[-1] >= len(ref.levels) - 1:
        return
    i = a.astype(int)
    y = ref.levels[i] + (a - i) * (ref.levels[i + 1] - ref.levels[i])
    if not np.isfinite(y).all():
        return
    # Require both end pitches; allow a tracker outage at a deep withdrawal.
    h = ref.pitch_hop
    j = np.rint((t + GRID * 0.001) / h).astype(int)
    if j[0] < 0 or j[-1] >= len(ref.hz):
        return
    hz = ref.hz[j]
    ok = np.isfinite(hz) & (hz > 0)
    if min(ok[:9].sum(), ok[-9:].sum()) < 6:
        return
    jump = 12 * np.log2(np.median(hz[-9:][ok[-9:]]) / np.median(hz[:9][ok[:9]]))
    if abs(jump - step) > 1.15 or jump * step <= 0:
        return
    left, right = np.median(y[:8]), np.median(y[-8:])
    if min(left, right) < -62 or abs(left - right) > 10:
        return
    # Contrast with the weaker side. Do not turn a change of dynamics
    # or register into a fictitious break in the excitation.
    base = min(left, right)
    fine = uniform_filter1d(y, 3, mode="nearest")
    broad = uniform_filter1d(y, 7, mode="nearest")
    center = 16 + np.argmin(fine[16:33])
    depth = max(0.0, base - fine[center])
    wide = max(0.0, base - broad[center])
    if depth - wide > 5 or (not ok[10:-10].all() and wide < 8):
        return
    if depth > 5 and min(np.mean(fine[:8]), np.mean(fine[-8:])) - fine[center] < 4:
        return
    # A continuous observation can be useful without a hard label.
    trace = (base - np.interp(GRID[center] + TIMES, GRID, fine)).clip(0, 18)
    confidence = 1.0 / (1.0 + 0.12 * (depth - wide) ** 2 + 0.012 * (left - right) ** 2)
    label = (
        "restart"
        if wide >= 9 and depth >= 11
        else "connected" if depth <= 5 and ok.all() else "unknown"
    )
    return trace, float(confidence), label


def kernel(x, train):
    d = (train - x) / WIDTH
    return np.exp(-0.5 * np.einsum("ij,ij->i", d, d))


class Touch:
    def __init__(self, rows):
        self.rows = rows
        self.weight = 0.0
        self.skill = None
        self.base = None
        pool = [r for r in rows if r[4] == "connected"]
        self.connected = (
            np.average([r[2] for r in pool], axis=0, weights=[r[3] for r in pool])
            if len(pool) >= 2
            else None
        )
        if len(rows) < 4:
            return
        self.x = np.array([r[1] for r in rows])
        self.z = np.stack([r[2] for r in rows])
        self.w = np.array([r[3] for r in rows])
        self.base = np.average(self.z, axis=0, weights=self.w)
        if len(rows) < 10:
            return
        # Out-of-block predictions of the whole recovery. Exclude adjacent
        # transitions that may share a plateau. Freeze the gate at load.
        losses = []
        ids = np.arange(len(rows))
        for block in np.array_split(ids, 4):
            train = (ids < block[0] - 1) | (ids > block[-1] + 1)
            base = np.average(self.z[train], axis=0, weights=self.w[train])
            for i in block:
                w = kernel(self.x[i], self.x) * self.w * train
                local = base + w @ (self.z - base) / (1.2 + w.sum())
                errors = np.stack([self.z[i] - base, self.z[i] - local])
                losses.append(np.mean(errors**2, axis=1) * self.w[i])
        prior, local = np.mean(losses, 0)
        self.skill = float(1 - local / prior) if prior > 1e-5 else 0.0
        self.weight = float(np.clip((self.skill - 0.015) / 0.13, 0.0, 1.0))

    @classmethod
    def fit(cls, player):
        rows = []
        for o in player.decision82.items:
            if not o.edge or o.x[0] > 9:
                continue
            ref = player.bank.reference
            v = observe(ref, player.bank.meta[o.row]["t_on"], o.x[0] * o.x[1])
            if v is not None:
                rows.append((o.row, o.x, *v))
        return cls(rows)

    def estimate(self, x, mode="on"):
        if self.base is None:
            return
        scale = 0.0 if mode == "stable" else 1.0 if mode == "always" else self.weight
        if not scale:
            return self.base
        w = kernel(x, self.x) * self.w
        return self.base + scale * (w @ self.z - w.sum() * self.base) / (1.2 + w.sum())

    def plan(self, g, amount, mode):
        d = getattr(g, "decision82", None)
        if (
            self.base is None
            or not d
            or not d["joined"]
            or not 0 < abs(d["step"]) <= 9
            or amount <= 0
            or getattr(g, "local_kind", None) != "sustain"
        ):
            return
        z = self.estimate(features(d["step"], d["elapsed"], d["past"]), mode)
        # The original slide planner has first refusal. On an audible glide
        # prefer the connected subset over a generic deep valley.
        if hasattr(g, "tech_slide"):
            if self.connected is None:
                return
            z = 0.25 * z + 0.75 * self.connected
        g.touch84 = dict(
            db=z.tolist(),
            stable=self.base.tolist(),
            mode=mode,
            weight=self.weight,
            skill=self.skill,
            count=len(self.rows),
            amount=float(min(1.0, amount)),
        )


@lru_cache(maxsize=6)
def grid(sr):
    t = np.arange(round(0.102 * sr)) * 1000 / sr
    wet = (
        np.sin(np.minimum(1, t / 14) * np.pi / 2) ** 2
        * np.sin(np.clip((102 - t) / 36, 0, 1) * np.pi / 2) ** 2
    )
    return t, wet


def render(w, sr, midi, plan, receiver, material, motion):
    """Shape only the incoming voice before its existing 103 ms splice."""
    if (
        receiver is None
        or receiver.free
        or len(w) < 0.155 * sr
        or not 32 <= midi <= 94
        or not material
        or sr < 12000
        or plan["amount"] <= 0
    ):
        return
    t, wet = grid(sr)
    y = w[: len(t)]
    k = round(0.010 * sr)
    blocks = w[: 15 * k].reshape(15, k)
    db = 10 * np.log10(1e-12 + np.einsum("ij,ij->i", blocks, blocks) / k)
    body = db[11:].mean()
    if body < -56 or db[2:6].mean() < -62:
        return
    # The incoming voice first becomes exposed during the old note's fade.
    # Let stored energy soften abrupt recoveries, using T's own decay time.
    z = np.asarray(plan["db"])
    stored = np.exp(-np.diff(TIMES) * 0.001 * np.clip(receiver.rate, 5, 90))
    response = z.copy()
    for i, a in enumerate(stored, 1):
        response[i] += 0.55 * a * (response[i - 1] - response[i])
    target = np.interp(np.arange(10) * 10 - 15, TIMES, response)
    # The existing transition already expresses separation and velocity.
    # Transfer curvature around its own endpoints, not an absolute level.
    # A local withdrawal deeper than the take norm stays a withdrawal.
    baseline = np.interp(np.arange(10)*10-15, [0.,80.], [response[0],response[-1]])
    amount = float(plan["amount"])
    deviation = np.clip(z[0] - plan.get("stable", z)[0], -4., 4.)
    delta = (.64*(baseline-target) - .30*deviation*np.linspace(1.,0.,10)).clip(-2.,2.)
    amt = amount * 0.83
    change = amt * wet * np.interp(t, np.arange(10)*10+5, delta)
    power = float(y @ y)
    # B supplies no spectral values. Change the upper partials according
    # to T's measured colour vs. energy and direction of change.
    slope, _, n = material
    if plan["mode"] != "energy84":
        speed = np.gradient(-target)
        tilt = (slope * (-target) + float(motion or 0) * np.tanh(speed)).clip(-3.0, 2.0)
        tilt *= min(1.0, n / 6)
        width = max(3, round(sr / (5 * 440 * 2 ** ((midi - 69) / 12))) | 1)
        low = uniform_filter1d(y, width, mode="reflect")
        high = y - low
        ratio = (
            np.exp2(amt * wet * np.interp(t, np.arange(10) * 10 + 5, tilt) / 6.0206)
            - 1.0
        )
        # Remove the projection on the original tone to avoid extra gain.
        projection = float(high @ y) / (float(y @ y) + 1e-10)
        y += ratio * (high - projection * y)
    # Anchor onset energy with a smooth, windowed correction. Do not
    # normalize whole notes, add energy to silence, or touch the splice.
    gain = np.exp2(change / 6.0206)
    shaped = y * gain
    correction = np.clip((power - float(shaped @ shaped)) /
                         (2 * float((wet * shaped) @ shaped) + 1e-10), -.16, .16)
    gain *= 1 + wet * correction
    peak = max(1e-8, float(np.max(abs(y))))
    y *= np.minimum(gain, max(1., .9 / peak))
