"""Single-capture gesture distributions for music outside the recorded score.

The target is a joint distribution over observed motions, never a mean
waveform. No access to song position, audio, target tone, future key events
or external annotations. Adapt only at bank load, keep state per player.
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import cdist

from desktop.boundary import ramp
from neural.perform import FPS

from desktop.arc import Arc, MODE

MODES = ("label_transfer", "label_palette", MODE)


def context(step, elapsed, previous):
    """Interval, speed, repetition, turn and change of pace observed so far."""
    dt = max(0.055, elapsed)
    prior, lag = previous if previous is not None else (0.0, dt)
    return np.array(
        [
            np.tanh(step / 3.4),
            min(abs(step) / 5, 1.6),
            1.15 * float(abs(step) < 0.55),
            np.clip(np.log2(dt / 0.44), -1.8, 1.8),
            0.78 * float(prior * step < -0.55),
            0.58 * np.tanh(prior / 3.4),
            0.63 * np.clip(np.log2(dt / max(lag, 0.055)), -1.8, 1.8),
        ]
    )


def features(path, level, edge):
    # Do not mistake the attack for steady pitch modulation. Measure
    # dynamics, speed of pitch movement and roughness jointly in real time.
    start = round(0.092 * FPS)
    x = np.asarray(path.cents[start : round(0.84 * FPS)])
    y = np.asarray(path.level[start : round(0.84 * FPS)])
    fine = x - gaussian_filter1d(x, 0.054 * FPS)
    micro = y - gaussian_filter1d(y, 0.054 * FPS)
    mid = len(y) // 2
    drift = np.mean(y[mid:]) - np.mean(y[:mid])
    return np.array(
        [
            np.std(fine),
            np.std(micro),
            np.std(y),
            np.mean(abs(np.diff(fine))) * FPS,
            drift,
            level,
            edge,
        ]
    )


class Transfer:
    @classmethod
    def fit(cls, c):
        if c is None:
            return
        rows = []
        xs = []
        ys = []
        length = []
        prev = None
        for n, i in enumerate(c.nav.rows):
            if n == 0:
                continue
            dt = c.nav.time[n] - c.nav.time[n - 1]
            step = round(c.nav.pitch[n]) - round(c.nav.pitch[n - 1])
            if dt < 0.055 or dt > 2.6:
                prev = None
                continue
            x = context(step, dt, prev)
            prev = (step, dt)
            if i not in c.contours:
                continue
            raw = c.contours[i]
            if len(raw.cents) < round(0.24 * FPS):
                continue
            y = features(raw, c.nav.level[n], c.outgoing.get(i, 10.0))
            if not np.isfinite(y).all():
                continue
            rows.append(int(i))
            xs.append(x)
            ys.append(y)
            length.append(len(raw.level) / FPS)
        if len(rows) < 5:
            return
        # Bound memory independently of recording length.
        use = np.linspace(0, len(rows) - 1, min(len(rows), 192), dtype=int)
        obj = cls(
            np.array(rows)[use],
            np.array(xs)[use],
            np.array(ys)[use],
            np.array(length)[use],
        )

        obj.arc = Arc.fit(obj, c.nav)
        return obj

    def __init__(self, rows, x, y, length):
        self.rows, self.x, self.y, self.length = rows, x, y, length
        self.arc = None
        self.center = np.median(y, axis=0)
        mad = np.median(abs(y - self.center), axis=0)
        self.scale = np.maximum(1.48 * mad, [3.8, 0.36, 1.0, 115.0, 2.0, 3.5, 6.0])
        z = np.clip((y - self.center) / self.scale, -2.5, 2.5)
        # Smooth similarity of *whole* gestures. Retain contrasts such
        # as quiet vibrato vs forceful plain notes without mixing phases.
        self.z = z * np.array([1.25, 0.86, 0.82, 0.54, 0.60, 0.68, 1.0])
        dist = cdist(self.z, self.z, "sqeuclidean")
        self.kernel = np.exp(-dist / 10.0)
        self.base = 0.26 + 0.74 * ramp((length - 0.245) / 0.32)
        self.reset()

    def reset(self):
        if self.arc is not None:
            self.arc.reset()
        self.prior = None
        self.balance = np.zeros(len(self.rows))
        self.last = None
        self.last_mode = None
        self.count = 0

    def distribution(self, cue, velocity, conditional, eligible=None):
        """Shrink weak contextual support toward the marginal of this capture."""
        prior = self.base.copy()
        if eligible is not None:
            prior *= eligible
        prior /= prior.sum()
        if cue is None or not conditional:
            return prior
        distance = np.sum((self.x - cue) ** 2, axis=1)
        local = np.exp(-0.5 * distance / 0.83**2) * self.base
        if eligible is not None:
            local *= eligible
        # A velocity outside the middle band is a soft request for an accent.
        force = np.clip((velocity - 86) / 30.0, -1.0, 1.0)
        local *= np.exp(force * np.clip(self.y[:, 5] / 5.0, -1, 1))
        return (local + 1.8 * prior) / (local.sum() + 1.8)

    def choose(self, p, mode, key, velocity, now):
        fresh = (
            p.last_on is None
            or p.last_pitch is None
            or (p.last_off is not None and now - p.last_off >= 1.2)
            or mode != self.last_mode
        )
        step, dt = 0, 0.45
        if fresh:
            self.reset()
            cue = None
        else:
            step = key - p.last_pitch
            dt = now - p.last_on
            cue = context(step, dt, self.prior)
            self.prior = (step, dt)
        self.last_mode = mode
        arc = self.arc if mode == MODE else None
        if arc is not None:
            w = arc.listen(self, step, dt, cue, velocity)
        else:
            w = self.distribution(cue, velocity, mode in ("label_transfer", MODE))
        self.weights = w
        self.expected = w @ self.y
        target = self.kernel @ w
        # Discounted kernel herding. Match the conditional target at this
        # note and repay small deficits of under-represented earlier actions.
        score = target + 0.57 * self.balance + 0.095 * np.log(w * len(w) + 0.15)
        if self.last is not None:
            score[self.last] -= 0.22
        else:
            score += 0.18 * ramp((self.length - 0.45) / 0.63)
        chosen = int(score.argmax())
        self.balance = np.clip(
            0.74 * self.balance + target - self.kernel[:, chosen], -1.0, 1.0
        )
        if arc is not None:
            arc.commit(self, w, chosen, dt)
        self.last = chosen
        self.count += 1
        return int(self.rows[chosen])

    def realize(self, g, ctl, router, row):
        """Maintain the selected ripple phase. Bound small residual corrections."""
        played = getattr(g, "linked", None)
        if (
            not played
            or g.local_kind != "sustain"
            or self.last is None
            or self.rows[self.last] != row
        ):
            return ctl
        path = router.extended.get(row, router.contours[row])
        n = min(len(path.level), len(g.boundary.goal), len(ctl[0]))
        if n < 0.32 * FPS:
            return ctl
        # The controller carries a measured residual, not a new oscillator.
        # Shrink its depth toward the expected motion for this context.
        f = ctl[0].copy()
        x = path.cents[:n]
        y = path.level[:n]
        xp = x - gaussian_filter1d(x, 0.054 * FPS)
        yp = y - gaussian_filter1d(y, 0.054 * FPS)
        t = np.arange(n) / FPS
        w = g.flow_weight[:n] * (1 - ramp((t - played["end"] + 0.11) / 0.106))
        expected = self.expected
        pitch_gain = np.clip(
            0.13 + 0.28 * (expected[0] - np.std(xp[24:])) / (np.std(xp[24:]) + 2),
            -0.15,
            0.32,
        )
        energy_gain = np.clip(
            0.13 + 0.22 * (expected[1] - np.std(yp[24:])) / (np.std(yp[24:]) + 0.2),
            -0.12,
            0.29,
        )
        # Smooth saturation of the *change* only, retaining original slides.
        df = w * 4 * np.tanh(pitch_gain * xp / 4)
        f[:n] *= np.exp2(df / 1200)
        slow = np.clip(0.075 * (y - np.median(y[24:])), -0.46, 0.46)
        dy = w * (slow + 0.52 * np.tanh(energy_gain * yp / 0.52))
        g.boundary.goal[:n] = np.clip(g.boundary.goal[:n] + dy, -48.0, 9.0)
        if self.last_mode == MODE and self.arc is not None:
            self.arc.apply(g)
        return (f, *ctl[1:])
