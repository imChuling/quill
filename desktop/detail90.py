"""Per-key interaction between relative motion and a captured resonator."""

from functools import lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter1d

from desktop.capture_response import KEYS, PARTS
from desktop.fit90 import KNOTS

STEP = 0.008
TIME = np.arange(0.008, 1.66, STEP)


class Touch:
    """Local B trajectories. Strip level, suppress release and censor short notes."""

    def __init__(self, bank, free):
        self.rows = {}
        ref = getattr(bank, "reference", None)
        hop = getattr(ref, "level_hop", 0)
        if free or not hop or not 0.001 <= hop <= 0.015:
            return
        z = np.asarray(ref.levels, float)
        if z.ndim != 1 or len(z) < 12 or not np.isfinite(z).all():
            return
        stamp = getattr(ref, "level_start", 0) + np.arange(len(z)) * hop
        db = 10 * np.log10(gaussian_filter1d(10 ** (np.clip(z, -100, 12) / 10), 0.006 / hop))
        quiet = np.percentile(db, 85) - 19
        for i, n in enumerate(bank.meta):
            start = n.get("t_on", -1)
            end = min(n.get("dur", 0), stamp[-1] - start) - 0.055
            if start < 0 or end < 0.17:
                continue
            t = TIME[end > TIME]
            u = np.interp(start + t, stamp, db)
            anchor = np.mean(u[(t >= 0.10) & (t <= 0.16)])
            if anchor < quiet:
                continue
            v = u - anchor
            stop = np.flatnonzero((t > 0.15) & (v < -13))
            if stop.size:
                v = v[: stop[0]]
            residual = (v - gaussian_filter1d(v, 0.056 / STEP)).clip(-4, 4)
            env = np.zeros_like(TIME)
            env[: len(v)] = residual * np.clip((len(v) * STEP - t[: len(v)]) / 0.07, 0, 1)
            self.rows[i] = (v[:18].clip(-22, 7), env)


@lru_cache(maxsize=8)
def ages(fps, n):
    import torch

    t = np.arange(n) / fps
    p = np.interp(t, KNOTS, np.arange(len(KNOTS)))
    i = np.minimum(p.astype(int), len(KNOTS) - 2)
    return (
        torch.from_numpy(i),
        torch.tensor(p - i, dtype=torch.float32)[:, None],
        torch.tensor(np.clip((t - 0.06) / 0.09, 0, 1), dtype=torch.float32)[:, None],
    )


class Receiver:
    def __init__(self, spec):
        self.bank = self.table = None
        self.upper = []
        if not isinstance(spec, dict) or spec.get("version") != 1:
            return
        if "modes" in spec:
            from desktop.modal73 import Bank

            self.bank = Bank(spec)
            for m in (spec.get("upper") or [])[:3]:
                if (
                    len(m) == 4
                    and all(type(x) in (int, float) and np.isfinite(x) for x in m)
                    and 4.5 < m[0] < 15
                    and 0 < m[1] <= 0.025
                    and 11 <= m[2] <= 44
                    and m[3] >= 3
                ):
                    self.upper.append(tuple(m[:3]))
        if "table" in spec:
            import torch

            table = np.asarray(spec["table"], np.float32)
            if (
                table.shape == (len(KEYS), 3 + len(KNOTS), PARTS)
                and np.isfinite(table).all()
                and np.max(abs(table)) < 100
                and table[:, 0].min() >= 0
                and table[:, 0].max() <= 1
            ):
                self.table = torch.from_numpy(table)

    def resonator(self, old, state):
        """Use measured loss on sustained drive. Keep the new strike gain for impacts."""
        from copy import copy

        if state.impact:
            return self.bank
        driven = copy(old)
        modes = {ratio: (gain, loss) for ratio, gain, loss in self.bank.modes}
        driven.modes = []
        for ratio, gain, loss in old.modes:
            _, d = modes.get(ratio, (gain, loss))
            # Average modal power at equal input depends on decay time.
            driven.modes.append((ratio, gain * np.clip(np.sqrt(loss / d), 0.7, 1.12), d))
        return driven

    def contact(self, y, sr, key, state, strike, touch):
        """Transient only. No additional oscillator in the sustain or release."""
        if not self.upper or len(y) < 0.10 * sr:
            return
        f = 440 * 2 ** ((key - 69) / 12)
        n = min(len(y), round(0.135 * sr))
        drive = np.sqrt(2 * np.mean(y[: round(0.072 * sr)] ** 2))
        if drive < 1.0e-5:
            return
        t = np.arange(n) / sr
        amount = 1.0
        if not state.impact:
            # Rapidly rising pressure excites a short contact, soft joins less.
            amount = 0.22
            if touch is not None and state.row in touch.rows:
                v = touch.rows[state.row][0]
                amount += 0.38 * np.clip((np.mean(v[5:10]) - np.mean(v[:2])) / 14, 0, 1)
            amount *= strike
        window = np.minimum(1, t / 0.003) * np.clip((0.135 - t) / 0.024, 0, 1)
        wave = np.zeros(n)
        for ratio, gain, decay in self.upper:
            if f * ratio < min(7700, 0.42 * sr):
                wave += np.sin(2 * np.pi * f * ratio * t) * np.exp(-decay * t) * gain
        y[:n] += drive * amount * window * wave

    def prepare(self, key, motion, touch, impact):
        if self.table is None or not KEYS[0] <= key <= KEYS[-1]:
            return
        data = self.table[int(round(key)) - int(KEYS[0])]
        row = touch.rows.get(motion.row) if touch and motion and not impact else None
        return Response(data, key, motion, row, impact)


class Response:
    def __init__(self, data, key, motion, row, impact):
        self.data = data
        self.base = 440 * 2 ** ((key - 69) / 12)
        self.amount = motion.amount if motion else 0
        self.row = row
        self.impact = impact
        self.linked = bool(motion and motion.linked)
        self.contact = 0
        if impact and motion and motion.strike is not None:
            self.contact = np.clip((0.055 - motion.strike) / 0.04, 0, 1) * self.amount

    def shape(self, h, hz, fps):
        import torch

        trust, effort, pitch = self.data[:3]
        table = self.data[3:]
        n = h.shape[1]
        i, r, held = ages(fps, n)
        cached = getattr(self, "cached91", None)
        if cached is not None and cached[0] == fps and n <= len(cached[1]):
            target = cached[1][:n]
        else:
            target = torch.lerp(table[i], table[i + 1], r)
        db = 8.68589 * torch.log(
            (h / h.norm(dim=-1, keepdim=True).clamp_min(1.0e-8)).clamp_min(1.0e-5)
        )
        correction = (target - db).clamp(-6, 6) * (0.56 - 0.19 * held)
        # Input is the played pitch after expression, never the donor's key.
        # Suppress large slides, for which a local derivative is unreliable.
        cents = 1731.234 * torch.log(hz.clamp_min(1) / self.base)
        d = (cents / 25).clamp(-1.4, 1.4) * ((70 - cents.abs()) / 30).clamp(0, 1)
        change = pitch * d * 0.60 * held
        if self.row is not None:
            u = np.interp(np.arange(n) / fps, TIME, self.row[1], right=0)
            power = torch.as_tensor(u, dtype=h.dtype)[:, None] / 3
            change = change + effort * power * (0.84 * self.amount) * (0.38 + 0.62 * held)
        elif self.impact:
            change = change + effort * (1 - held) * self.contact * 0.34
        gain = (correction + change.clamp(-2.1, 2.1)) * trust
        if hasattr(self, "joint"):
            from desktop.joint91 import project

            gain = project(self, db, cents, gain, fps)
        if hasattr(self, "grain"):
            from desktop.grain92 import texture
            texture(self, gain, cents, fps)
        return h * torch.exp(gain.clamp(-4, 4) * 0.11512925)

    def onset(self, y, sr):
        if self.row is None or self.amount <= 0 or len(y) < 0.145 * sr:
            return
        # Independent of the duration of the async continuation.
        hop = round(0.004 * sr)
        x = y[: 35 * hop].reshape(35, hop)
        v = gaussian_filter1d(np.mean(x * x, 1), 1.4)
        db = 10 * np.log10(v + 1.0e-12)
        anchor = db[25:34].mean()
        if anchor < -65:
            return
        u = (np.arange(len(v)) + 0.5) * hop / sr
        diff = np.interp(u, TIME[:18], self.row[0]) - (db - anchor)
        change = diff.clip(-3.5, 3.5) * np.clip((0.135 - u) / 0.045, 0, 1)
        change *= np.clip((db + 68) / 20, 0, 1) * self.amount * (0.34 if self.linked else 0.65)
        n = len(x) * hop
        y[:n] *= np.interp(np.arange(n) / sr, u, np.exp(0.115129 * change))
