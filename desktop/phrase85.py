"""Causal energy articulation. The take supplies relative gestures only."""

from functools import lru_cache
import numpy as np

# Clock time, not fractions of an unknown future duration.
AGES = np.array([0.012, 0.036, 0.066, 0.094, 0.13, 0.20, 0.29, 0.43, 0.60, 0.78, 0.96])
HOLD = 0.65
MIN_NOTES = 6


def observe(ref, t, length):
    """Within-note dB relative to the settled onset. Censor before release."""
    if not np.isfinite([t, length]).all() or length < 0.205 or ref.level_hop <= 0:
        return
    # Measure the end separately so the release never predicts the sustain.
    times = np.r_[AGES, length - 0.135, length - 0.075, length - 0.030]
    index = (
        t - ref.level_start + times[:, None] + np.arange(-0.01, 0.011, 0.005)
    ) / ref.level_hop
    use = np.r_[AGES + 0.075 <= length, True, True, True]
    if index[use].min() < 0 or index[use].max() >= len(ref.levels) - 1:
        return
    j = index[use].astype(int)
    values = ref.levels[j] + (index[use] - j) * (ref.levels[j + 1] - ref.levels[j])
    if not np.isfinite(values).all():
        return
    z = np.full(len(times), np.nan)
    z[use] = np.median(values, axis=1)
    if z[4] < -56 or max(z[2:4]) < -62:
        return
    # Subtract the recent platform, not the note's maximum. Suppress
    # isolated level troughs and changes which already reversed direction.
    release = min(z[-3] - z[-1], 2 * (z[-2] - z[-1]))
    return np.clip(z[:-3] - z[4], -14.0, 9.0), float(np.clip(release, 0, 16))


def center(rows):
    if not rows:
        return np.zeros(len(AGES))
    z = np.array(rows)
    return np.array(
        [
            np.median(a[np.isfinite(a)]) if np.isfinite(a).sum() >= 3 else 0.0
            for a in z.T
        ]
    )


class Phrase:
    def __init__(self, rows):
        self.count = len(rows)
        self.holds = sum(long for _, long, _, _ in rows)
        self.base = center([r[2] for r in rows])
        self.tail = []
        for sustained in (False, True):
            drops = [d for _, long, _, d in rows if long == sustained]
            self.tail.append(float(np.median(drops)) if len(drops) >= 3 else 0.0)
        self.shapes = {}
        for state in ("entry", "link", "run", "renew"):
            group = [z for s, _, z, _ in rows if s == state]
            out = self.base.copy()
            if len(group) >= 3:
                # Partial pooling on the part supported by every admitted note.
                n = len(group)
                out[:5] += (center(group) - self.base)[:5] * n / (n + 3)
            self.shapes[state] = out

    @classmethod
    def fit(cls, player):
        ref = getattr(player.bank, "reference", None)
        if ref is None or getattr(ref, "levels", None) is None:
            return cls([])
        meta = player.bank.meta
        rows = []
        last = None
        run = 0
        for o in player.decision82.items:
            m = meta[o.row]
            t = m["t_on"]
            gap = t - last[0] - last[1] if last else np.inf
            dt = t - last[0] if last else 0
            run = run + 1 if -0.08 <= gap < 0.11 else 0
            state = cls.state(run, dt)
            last = (t, o.duration)
            length = o.duration
            if o.row + 1 < len(meta):
                length = min(length, meta[o.row + 1]["t_on"] - t)
            result = observe(ref, t, length)
            if result is not None:
                rows.append((state, length >= HOLD, *result))
        return cls(rows)

    @staticmethod
    def state(run, dt):
        if not run:
            return "entry"
        if dt >= HOLD:
            return "renew"
        return "link" if run == 1 else "run"

    def plan(self, player, g, gap, amount, mode="on"):
        d = getattr(g, "decision82", None)
        if (
            not d
            or self.count < MIN_NOTES
            or amount <= 0
            or getattr(g, "local_kind", None) != "sustain"
        ):
            return
        now = player.last_on
        last = getattr(player, "history85", None)
        run = 0
        dt = d["elapsed"]
        if last and gap < 0.11 and abs(now - last[0] - dt) < 0.003:
            run = last[1] + 1
        player.history85 = (now, run)
        state = self.state(run, dt)
        z = self.base if mode == "stable85" else self.shapes[state]
        g.phrase85 = dict(
            state=state,
            curve=z.tolist(),
            drop=self.tail,
            amount=float(min(amount, 1.0)),
            connected=bool(d["joined"]),
            slide=hasattr(g, "tech_slide"),
            mode=mode,
        )


# Avoid allocating a seconds-long gain vector on the synchronous attack path.
@lru_cache(maxsize=12)
def clock(sr, n):
    return np.arange(n, dtype=np.float32) / sr


class Curve:
    def __init__(self, sr, db, drop):
        self.sr = sr
        self.db = db
        self.drop = drop
        self.gain = np.exp2(np.r_[0.0, db, 0.0] / 6.0206)
        self.time = np.r_[0.0, AGES, 1.35]

    def anchor(self, y, plan):
        """Measure only the already synthesized attack, before publishing a note."""
        k = round(0.010 * self.sr)
        if len(y) < 15 * k:
            return
        blocks = y[: 15 * k].reshape(15, k)
        power = np.einsum("ij,ij->i", blocks, blocks) / k
        body = power[11:15].mean()
        if body < 1.0e-6:
            return
        actual = 10 * np.log10(
            (
                1.0e-12
                + np.array(
                    [
                        power[1:3].mean(),
                        power[3:5].mean(),
                        power[5:8].mean(),
                        power[8:11].mean(),
                    ]
                )
            )
            / body
        )
        # Correct only what the old envelope has not already expressed.
        scale = plan["amount"] * (0.18 if plan["slide"] else 0.62)
        adjust = scale * np.clip(np.asarray(plan["curve"][:4]) - actual, -3.0, 3.0)
        adjust[0] *= 0.45
        self.db[:4] = self.db[4] + adjust
        self.gain[1:5] = np.exp2(self.db[:4] / 6.0206)

    def apply(self, y):
        n = min(len(y), round(self.sr * 1.35))
        y[:n] *= np.interp(clock(self.sr, n), self.time, self.gain)

    def tails(self, tail):
        # Never mutate the shared damper table. Tail selection uses actual
        # key age at release, not a score duration or the next MIDI key.
        x = np.minimum(clock(self.sr, len(tail)) / 0.115, 1.0)
        ramp = x * x * (3.0 - 2.0 * x)
        return tuple(
            tail * np.exp2((-d / 6.0206) * ramp) if d else tail for d in self.drop
        )


def response_curve(plan, receiver, material, sr):
    if (
        not receiver
        or receiver.free
        or not material
        or sr < 12000
        or plan["amount"] <= 0
    ):
        return
    z = np.array(plan["curve"])
    rate = float(np.clip(receiver.rate, 5.0, 90.0))
    if not np.isfinite(rate) or not np.isfinite(z).all():
        return
    amt = plan["amount"]
    # Leave headroom for recovery and for the receiver's own dynamics.
    sustain = np.clip(0.18 * z[4:], -1.5, 1.2)
    db = np.r_[np.zeros(4), sustain] - max(0.0, float(sustain.max())) * 0.7
    # A slow receiver stores more energy between control knots.
    for i, a in enumerate(np.exp(-np.diff(AGES) * rate), 1):
        db[i] += 0.40 * a * (db[i - 1] - db[i])
    db = np.clip(db, -7.0, 1.4)
    drops = np.minimum(8.0, 0.60 * np.array(plan["drop"])) * (0.65 + 0.35 * rate / 90)
    return Curve(sr, amt * db, amt * drops)
