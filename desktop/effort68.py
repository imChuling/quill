"""Measured energy and harmonic motion independent of pitch modulation.

Capture stores a single relative balance track, no harmonic templates in B.
Detectors run on load. Only the receiving T maps an action into partials.
"""

from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter1d as smooth
from desktop.boundary import ramp
from neural.perform import FPS

# Each decision is conditional on a note still sounding at this age.
AGES = np.array([0.28, 0.44, 0.66, 0.92, 1.28, 1.78, 2.5, 3.5, 5.0])
STEP = 0.01


def balance(audio, sr, hz, hop, rows):
    """At 100 Hz, relative upper/lower harmonic energy on stable pitched spans."""
    from desktop.voicing import _observe

    if audio.ndim != 1 or not len(hz) or len(audio) < 2:
        return np.zeros(0, np.float32)
    t = np.arange(0, len(audio) / sr, STEP)
    freq = np.interp(t / hop, np.arange(len(hz)), hz, left=np.nan, right=np.nan)
    valid = np.flatnonzero((freq >= 83) & (freq <= 1500))
    out = np.full(len(t), np.nan, np.float32)
    for a in range(0, len(valid), 384):
        ids = valid[a : a + 384]
        h, c, _ = _observe(audio, sr, t[ids], freq[ids])
        # Use only the first six orders to minimize register-dependent clipping.
        power = (h[:, :6] * c[:, :6]) ** 2
        low, high = power[:, :2].sum(1), power[:, 2:].sum(1)
        good = (
            (low > 1e-9)
            & (high > low * 0.0004)
            & (high < low * 50)
            & (freq[ids] * 6 < min(0.43 * sr, 7050))
        )
        out[ids[good]] = 10 * np.log10(high[good] / low[good])
    centered = np.full_like(out, np.nan)
    for row in rows:
        a, b = np.searchsorted(t, [row["t_on"], row["t_on"] + row["dur"]])
        y = out[a:b]
        ok = np.isfinite(y)
        if ok.sum() >= 18:
            centered[a:b] = np.clip(y - np.median(y[ok]), -15, 15)
    return centered


def periodic(x, minimum):
    """Local oscillation evidence without a vibrato or tongue label."""
    mask = np.zeros(len(x))
    for n in (90, 60):
        if len(x) < n:
            continue
        windows = np.lib.stride_tricks.sliding_window_view(x, n)
        idx = np.unique(np.r_[np.arange(0, len(windows), 9), len(windows) - 1])
        z = windows[idx]
        u = np.arange(n) - (n - 1) / 2
        z = z - z.mean(1)[:, None] - (z @ u / (u @ u))[:, None] * u
        wave = np.abs(np.fft.rfft(z * np.hanning(n), n=512))
        for a, k, v in zip(idx, wave.argmax(1), z):
            f = k / (512 * STEP)
            if not 3.3 <= f <= 8.3 or f * n * STEP < 2.55:
                continue
            lag = round(1 / (STEP * f))
            one, two = v[:-lag], v[lag:]
            if one @ two < 0.58 * max(1e-8, np.linalg.norm(one) * np.linalg.norm(two)):
                continue
            sd = np.std(v)
            if sd < minimum:
                # A quiet ripple needs sustained, phase-coherent support across
                # the long window. Keep its measured scale when transferred.
                if n < 90 or sd < 0.095 or minimum > 0.5:
                    continue
                phi = 2 * np.pi * f * STEP * u
                phase = np.column_stack((np.sin(phi), np.cos(phi)))
                fitted = phase @ np.linalg.lstsq(phase, v, rcond=None)[0]
                if np.linalg.norm(fitted) < 0.93 * np.linalg.norm(v):
                    continue
            if max(abs(v)) > 3.1 * sd:
                continue
            if min(np.std(s) for s in np.array_split(v, 3)) < 0.42 * sd:
                continue
            # The whole FFT window can start well before the actual pulse.
            # Trim its ends using local variance over about one half-cycle.
            local = (
                smooth(x[a : a + n] ** 2, 0.20 * lag)
                - smooth(x[a : a + n], 0.20 * lag) ** 2
            )
            span = np.flatnonzero(local > (0.58 * sd) ** 2)
            if len(span) and span[-1] - span[0] >= 1.9 * lag:
                mask[a + span[0] : a + span[-1] + 1] = 1.0
    return mask


@dataclass(frozen=True)
class Contour:
    end: float
    entry: float
    level: np.ndarray
    brightness: np.ndarray
    blend: np.ndarray
    am: bool
    tilt: bool


def observe(db, colour=None):
    """Measure a displacement sustained for 60 ms, or a returning pulsation."""
    x = np.asarray(db, float)
    if x.ndim != 1 or len(x) < 24 or not np.isfinite(x).all():
        return
    x = smooth(x, 1.3)
    anchor = x[8:13].mean()
    stop = np.flatnonzero(x[12:] < anchor - 13.0)
    if len(stop):
        x = x[: 12 + stop[0]]
    if len(x) < 24:
        return
    # Exclude attack before smoothing so an initial silence never counts as a swell.
    x[:10] = x[10]
    body = smooth(x, 5.0)
    base = body - body[10:15].mean()
    ripple = x - smooth(x, 9.0)
    am = np.zeros(len(x))
    am[9:] = periodic(ripple[9:], 0.32)
    tilt = np.zeros_like(am)
    tone = np.zeros_like(am)
    if colour is not None:
        c = np.asarray(colour, float)[: len(x)]
        good = np.isfinite(c)
        good[:9] = False
        for a, b in np.flatnonzero(np.diff(np.r_[False, good, False])).reshape(-1, 2):
            if b - a < 60:
                continue
            r = smooth(c[a:b], 1.35) - smooth(c[a:b], 9.0)
            tilt[a:b] = periodic(r, 0.65)
            tone[a:b] = r
    # Low-passed contour plus the *observed* returning ripple only.
    amp = base.clip(-8, 6) + smooth(am, 3.0) * np.clip(x - body, -3.0, 3.0)
    edge = np.flatnonzero((am + tilt) > 0)
    shifts = np.flatnonzero(
        np.convolve((abs(base) > 2.2).astype(int), np.ones(6), mode="valid") >= 6
    )
    shifts = shifts[shifts >= 15]
    first = min(edge[0] if len(edge) else np.inf, shifts[0] if len(shifts) else np.inf)
    entry = max(first * STEP, 0.15)
    end = (len(x) - 1) * STEP
    t = np.arange(0, end, 1 / FPS)
    blend = ramp((t - 0.125) / 0.095) * ramp((end - t) / min(0.135, 0.27 * end))

    def interp(v):
        return np.interp(t, np.arange(len(v)) * STEP, v).astype(np.float32)

    return Contour(
        end,
        entry,
        interp(amp),
        interp(np.clip(tone, -4.0, 4.0) * smooth(tilt, 3.0)),
        blend.astype(np.float32),
        bool(am.any()),
        bool(tilt.any()),
    )


def extract(meta, ref, colour=None):
    if ref is None or not 0.001 <= getattr(ref, "level_hop", 0) <= 0.05:
        return {}
    x = np.asarray(ref.levels, float)
    if x.ndim != 1 or len(x) < 12 or not np.isfinite(x).all():
        return {}
    floor = np.percentile(x, 85) - 24
    out = {}
    for i, m in enumerate(meta):
        if m["dur"] < 0.29 or m["level_db"] < floor:
            continue
        # Keep 60 ms free at release and never run into the next event.
        span = min(m["dur"], 6.1)
        if i + 1 < len(meta) and meta[i + 1]["t_on"] > m["t_on"]:
            span = min(span, meta[i + 1]["t_on"] - m["t_on"])
        t = m["t_on"] + np.arange(0, span - 0.06, STEP)
        if len(t) < 24:
            continue
        db = np.interp(
            (t - ref.level_start) / ref.level_hop,
            np.arange(len(x)),
            x,
            left=x[0] if t[0] >= 0 and ref.level_start <= 0.025 else np.nan,
            right=np.nan,
        )
        if db[8:13].mean() < floor:
            continue
        c = None
        if colour is not None and len(colour):
            c = np.interp(
                t / STEP, np.arange(len(colour)), colour, left=np.nan, right=np.nan
            )
        item = observe(db, c)
        if item:
            out[i] = item
    return out


def history(meta, i):
    if not i:
        return (0.0, 0.0)
    a, b = meta[i - 1], meta[i]
    dt = b["t_on"] - a["t_on"]
    if dt <= 0 or dt - a["dur"] >= 1.2:
        return (0.0, 0.0)
    return b["midi"] - a["midi"], np.log2(max(0.06, dt) / 0.42)


def features(cues):
    x = np.asarray(cues, float)
    d = x[..., 0]
    t = np.tanh(x[..., 1])
    a = np.tanh(abs(d) / 3.0)
    return np.stack(
        (t, a, np.tanh(d / 3.0), (abs(d) < 0.55).astype(float), a * t, t * t), axis=-1
    )


def logistic(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))


def shared(examples):
    """Penalized logistic hazard by note age. Never includes instrument or pitch."""
    design = []
    target = []
    for fit in examples:
        i, j = np.nonzero(fit.risk)
        if not len(i):
            continue
        design.append(np.column_stack((np.eye(len(AGES))[j], features(fit.cues[i]))))
        target.append(fit.hit[i, j])
    x = np.vstack(design)
    y = np.concatenate(target)
    beta = np.zeros(x.shape[1])
    penalty = np.diag(np.r_[np.full(len(AGES), 2.0), np.full(6, 12.0)])
    for _ in range(8):
        p = logistic(x @ beta)
        beta += np.linalg.solve(
            (x.T * (p * (1 - p))) @ x + penalty, x.T @ (y - p) - penalty @ beta
        )
    return beta


def load_prior():
    from neural import neural_take
    import json

    f = neural_take.USER_STYLES_DIR.parent / "effort68.json"
    try:
        if f.is_file() and f.stat().st_size < 4096:
            data = json.loads(f.read_text())
            beta = np.asarray(data["weights"], float)
            if (
                data["schema"] == "effort68-a"
                and beta.shape == (len(AGES) + 6,)
                and np.max(abs(beta)) < 12
            ):
                return beta
    except (OSError, ValueError, KeyError, TypeError, OverflowError, RecursionError):
        pass
    return None


class Timing:
    """Discrete first-event hazard. Censored windows never count as negatives."""

    def __init__(self, cues, end, entry):
        self.cues = np.asarray(cues, float).reshape(-1, 2)
        step = np.asarray(entry)[:, None]
        prev = np.r_[0, AGES[:-1]]
        self.hit = (step > prev) & (step <= AGES)
        self.risk = (step > prev) & ((np.asarray(end)[:, None] >= AGES) | self.hit)
        self.base = (self.hit.sum(0) + 0.5) / (self.risk.sum(0) + 1.0)
        self.shared = None
        self.support = self.risk.sum(0)

    def adapt(self, beta):
        # A scalar deviation for this B, anchored by eight pseudo-observations
        # at typical incidence. Estimate from every observed opportunity.
        self.shared = beta
        logits = beta[:-6] + (features(self.cues) @ beta[-6:])[:, None]
        b = 0.0
        for _ in range(6):
            pred = logistic(logits + b)
            b += (np.sum((self.hit - pred) * self.risk) - 2 * b) / (
                2 + np.sum(pred * (1 - pred) * self.risk)
            )
        self.offset = b
        return self

    def predict(self, cue):
        z = (self.cues - cue) / [2.4, 0.92]
        w = np.exp(-0.5 * np.sum(z * z, axis=1))
        if self.shared is None:
            p = (w @ self.hit + 3 * self.base) / (w @ self.risk + 3)
        else:
            logits = self.shared[:-6] + (features(cue) @ self.shared[-6:])
            p = logistic(logits + self.offset)
        return w, p


class Effort:
    def __init__(self, p, colour=None):
        h = p.held_actions
        self.items = extract(p.bank.meta, p.bank.reference, colour)
        self.rows = [int(i) for i in h.rows if i in self.items]
        self.timing = Timing(
            [history(p.bank.meta, i) for i in self.rows],
            [self.items[i].end for i in self.rows],
            [self.items[i].entry for i in self.rows],
        )
        prior = load_prior()
        if prior is not None:
            self.timing.adapt(prior)
        self.events = [
            (k, i, int(np.searchsorted(AGES, self.items[i].entry)))
            for k, i in enumerate(self.rows)
            if self.items[i].entry <= AGES[-1]
        ]
        # Cache static candidate penalties and drive targets outside note-on.
        self.weight = np.array(
            [min(1.0, self.items[i].end / 0.80) for _, i, _ in self.events]
        )
        self.indices = np.array([k for k, _, _ in self.events], dtype=int)
        self.bins = np.array([j for _, _, j in self.events], dtype=int)
        self.targets = {
            i: np.tanh(c.level / 5.0 + c.brightness / 4.0)
            for i, c in self.items.items()
        }
        self.conditional = True
        self.spectral = True

    def select(self, q):
        if not self.events:
            return
        w, p = self.timing.predict((q.step, q.pace))
        if not self.conditional:
            p = self.timing.base
            w = np.ones_like(w)
        # Compare complete trajectories, never concatenate pieces of different keys.
        mass = p * np.cumprod(np.r_[1.0, 1.0 - p[:-1]])
        scores = (w[self.indices] + 0.12) * mass[self.bins] * self.weight
        k, row, j = self.events[int(np.argmax(scores))]
        # A well-matched straight tone competes with active examples.
        null = self.timing.risk[:, j] & ~self.timing.hit[:, j]
        rival = np.max(w[null], initial=0.0)
        if p[j] < 0.12 or w[k] < 0.08 or (p[j] < 0.50 and rival > w[k] + 0.18):
            return
        return row, float(p[j])

    def apply(self, q, g, amount):
        if (
            not amount
            or getattr(g, "held_trace", None) is None
            or getattr(g, "fall_db_s", 0)
        ):
            return
        selected = self.select(q)
        if selected is None:
            return
        row, prob = selected
        c = self.items[row]
        goal = g.boundary.goal
        n = min(len(c.level), len(goal))
        if n < 0.22 * FPS:
            return
        # Never compete with a confirmed pitch turn's measured level ripple.
        locked = (
            getattr(g, "tech_vibrato", None) is not None
            or "wave" in g.held_trace
            or (getattr(g, "path_report", None) or {}).get("spans")
        )
        u = c.blend[:n] * min(1.0, amount) * min(1.0, 0.45 + prob)
        if locked:
            u *= 0.35
        anchor = goal[20:32].mean()
        if anchor < -31 or not np.isfinite(goal[:n]).all():
            return
        delta = u * 3.35 * np.tanh((anchor + c.level[:n] - goal[:n]) / 3.35)
        delta = np.minimum(delta, 1.8 * ramp((goal[:n] + 30) / 10))
        g.boundary.goal = goal.copy()
        g.boundary.goal[:n] = np.clip(goal[:n] + delta, -48.0, 11.0)
        prev = getattr(g, "action_drive", None)
        drive = np.zeros(max(n, len(prev) if prev is not None else 0), np.float32)
        if prev is not None:
            drive[: len(prev)] = prev
        target = self.targets[row][:n] if self.spectral else np.tanh(c.level[:n] / 5.0)
        drive[:n] += u * (target - drive[:n])
        g.action_drive = drive
        g.effort_report = dict(
            row=row,
            entry=c.entry,
            end=c.end,
            prob=prob,
            am=c.am,
            tilt=c.tilt,
            locked=bool(locked),
            peak=float(np.max(abs(delta))),
        )
