"""Relative, multi-label gestures on the Capture clock, before the DDSP worker."""

from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter1d
from desktop.techniques import Wave, Slide, render_wave, render_slide
from desktop.support74 import estimate
from neural.perform import FPS


def oscillation(row, raw):
    """Search local pairs of cycles. Reject missing spans, pitch steps and drift."""
    x = np.asarray(raw, float)[: int(4 * FPS)]
    if x.ndim != 1 or len(x) < 0.36 * FPS:
        return
    ok = np.isfinite(x)
    if ok.sum() < 0.3 * FPS:
        return
    i = np.arange(len(x))
    z = np.interp(i, i[ok], x[ok])
    band = gaussian_filter1d(z, 0.010 * FPS) - gaussian_filter1d(z, 0.062 * FPS)
    best = None
    # Estimate period with oversampled DFT, then require two agreeing cycles
    # in the time domain. Audio is only observed at capture/load time.
    for a in range(round(0.046 * FPS), len(x) - round(0.298 * FPS), round(0.056 * FPS)):
        n = min(round(0.56 * FPS), len(x) - a - round(0.037 * FPS))
        s = band[a : a + n]
        if n < 0.265 * FPS or ok[a : a + n].mean() < 0.94:
            continue
        p = np.abs(np.fft.rfft(s * np.hanning(n), n=1024))
        j = 16 + np.argmax(p[16:36])
        k = round(1024 / j)
        if n < 2 * k or not 3.9 <= FPS / k <= 8.6:
            continue
        u, v = s[:k], s[k : 2 * k]
        if not np.all(ok[a : a + 2 * k]):
            continue
        u = u - u.mean()
        v = v - v.mean()
        corr = u @ v / max(1e-8, np.linalg.norm(u) * np.linalg.norm(v))
        depths = np.array([np.ptp(u), np.ptp(v)]) * 0.5
        if (
            corr < 0.72
            or depths.min() < 5.5
            or depths.max() > 125
            or depths.min() < 0.53 * depths.max()
        ):
            continue
        rawpart = z[a : a + 2 * k]
        if (
            np.max(abs(np.diff(rawpart))) > 24
            or abs(np.median(rawpart[:k]) - np.median(rawpart[k:])) > 18
        ):
            continue
        avg = (u + v) * 0.5
        h = np.fft.rfft(avg)
        if abs(h[1]) ** 2 < 0.78 * np.sum(abs(h) ** 2):
            continue
        # Center a recorded cycle at its rising zero crossing.
        crosses = np.flatnonzero((avg <= 0) & (np.roll(avg, -1) > 0))
        if not len(crosses):
            continue
        cycle = np.roll(avg, -int(crosses[0] + 1))
        # Taper higher harmonics and remove endpoint drift before wrapping.
        cycle -= np.linspace(0.0, cycle[-1] - cycle[0], len(cycle))
        cycle -= cycle.mean()
        cycle *= min(1.0, 35 / max(1.0, np.max(abs(cycle))))
        score = corr * min(22, depths.mean()) ** 0.5
        if best is None or score > best[0]:
            best = score, a, cycle, corr
    if best is None:
        return
    score, a, cycle, corr = best
    # Keep the onset of *supported* motion, not the strongest later window.
    k = len(cycle)
    while a >= k + round(0.045 * FPS) and ok[a - k : a].all():
        t = band[a - k : a]
        w = band[a : a + k]
        if np.ptp(t) < 10 or t @ w < 0.6 * np.linalg.norm(t) * np.linalg.norm(w):
            break
        a -= k
    return Wave(row, np.tile(cycle, 2), cycle, FPS / k), float(a / FPS), float(corr)


@dataclass(frozen=True)
class Join:
    row: int
    step: float
    elapsed: float
    depth: float
    rise: float
    glide: object = None


def glide(row, hz, hop):
    """Measure a connected 10–90% passage between two pitch plateaux."""
    q = 12 * np.log2(np.asarray(hz, float) / 440)
    if len(q) < 16 or not np.isfinite(q).all():
        return
    n = max(2, round(0.034 / hop))
    lo, hi = np.median(q[:n]), np.median(q[-n:])
    if not 1.35 <= abs(hi - lo) <= 9.5:
        return
    u = (q - lo) / (hi - lo)
    if max(np.ptp(u[:n]), np.ptp(u[-n:])) > 0.30 or np.max(abs(np.diff(u))) > 0.33:
        return
    f = gaussian_filter1d(u, 0.006 / hop)
    crosses = np.flatnonzero((f[:-1] < 0.50) & (f[1:] >= 0.50))
    if len(crosses) != 1:
        return
    mid = crosses[0]
    a = np.flatnonzero(f[: mid + 1] <= 0.10)
    b = np.flatnonzero(f[mid + 1 :] >= 0.90)
    if not len(a) or not len(b):
        return
    left, right = a[-1], mid + 1 + b[0]
    width = (right - left) * hop
    if not max(0.048, 8 * hop) <= width <= 0.195 or abs(mid - len(f) / 2) * hop > 0.085:
        return
    part = f[left : right + 1]
    if np.sum(abs(np.diff(part))) > 1.16:
        return
    # Reject an intervening ornamental note or a two-step change.
    dist = (
        np.diff(
            np.interp(
                np.arange(0.15, 0.91, 0.15),
                np.maximum.accumulate(part),
                np.arange(len(part)),
            )
        )
        * hop
    )
    if dist.max() > 0.046 or dist.max() > 0.50 * width:
        return
    duration = min(0.22, 1.26 * width)
    v = np.interp(
        np.arange(round(duration * FPS) + 1) / round(duration * FPS),
        np.linspace(0, 1, len(part)),
        np.maximum.accumulate(part),
    )
    span = 1 - (v - v[0]) / (v[-1] - v[0])
    return Slide(row, span, np.zeros_like(span), float(duration))


def connection(row, m, prev, ref, dip, rise):
    gap = m["t_on"] - prev["t_on"] - prev["dur"]
    step = m["midi"] - prev["midi"]
    if (
        gap > 0.026
        or gap < -0.08
        or not 0.65 <= abs(step) <= 12
        or dip > 8
        or min(prev["dur"], m["dur"]) < 0.14
    ):
        return
    h = ref.pitch_hop
    pos = round(m["t_on"] / h)
    radius = round(min(0.155, 0.73 * min(m["dur"], prev["dur"])) / h)
    if pos < radius:
        return
    hz = ref.hz[pos - radius : pos + radius + 1]
    if len(hz) != 2 * radius + 1 or not np.all(np.isfinite(hz) & (hz > 0)):
        return
    # A strong instantaneous energy valley may be a re-strike.
    t = m["t_on"] + np.arange(-0.085, 0.086, 0.005)
    z = np.interp(
        (t - ref.level_start) / ref.level_hop, np.arange(len(ref.levels)), ref.levels
    )
    if np.min(z[6:-6]) < min(np.median(z[:6]), np.median(z[-6:])) - 8:
        return
    return Join(
        row, step, m["t_on"] - prev["t_on"], float(dip), float(rise), glide(row, hz, h)
    )


def wide_wave(row, m, ref):
    """When wide vibrato leaves the fine tracker range, corroborate the
    original Capture hypothesis on the slower, wide-range pitch track."""
    h = m.get("vibrato")
    if not isinstance(h, dict) or not 35 <= h.get("depth_cents", 0) <= 155:
        return
    if not 4 <= h.get("rate_hz", 0) <= 8:
        return
    start = round((m["t_on"] + 0.04) / ref.pitch_hop)
    stop = round((m["t_on"] + min(m["dur"], 3) - 0.04) / ref.pitch_hop)
    hz = np.asarray(ref.hz[start:stop], float)
    if len(hz) < 16 or not np.all(np.isfinite(hz) & (hz > 0)):
        return
    x = 1200 * np.log2(hz / np.median(hz))
    t = np.arange(len(x)) * ref.pitch_hop
    if np.max(abs(np.diff(x))) > 80 or t[-1] * h["rate_hz"] < 2.25:
        return
    x = x - x.mean()
    x -= np.polyval(np.polyfit(t, x, 1), t)
    # Project both quadratures. Require dominant periodic energy and
    # recurrent phase support, then recover a measured mean cycle.
    best = None
    for n in range(round(FPS / 8), round(FPS / 4) + 1):
        rate = FPS / n
        if abs(rate - h["rate_hz"]) > 0.80:
            continue
        phase = 2 * np.pi * rate * t
        wave = np.column_stack([np.sin(phase), np.cos(phase)])
        c = np.linalg.lstsq(wave, x, rcond=None)[0]
        fit = wave @ c
        err = x - fit
        quality = 1 - (err @ err) / (x @ x + 1.0e-8)
        if quality < 0.58 or np.linalg.norm(c) < 28:
            continue
        if any(
            u @ v < 0.35 * (v @ v)
            for u, v in zip(np.array_split(x, 2), np.array_split(fit, 2))
        ):
            continue
        if best is None or quality > best[0]:
            best = quality, rate, n
    if not best:
        return
    quality, rate, n = best
    samples = np.interp(np.arange(int(t[-1] * rate) * n) / FPS, t, x).reshape(-1, n)
    cycle = np.mean(samples, 0)
    cycle = gaussian_filter1d(cycle, 2, mode="wrap")
    cycle -= cycle.mean()
    cycle *= min(1.0, 35 / max(1.0, np.max(abs(cycle))))
    cycle = np.roll(cycle, -int(np.argmax(np.diff(cycle, append=cycle[0]))))
    return Wave(row, np.tile(cycle, 2), cycle, rate), 0.04, float(quality)


class Inventory:
    def __init__(self, p):
        self.waves = {}
        self.joins = {}
        self.slides = {}
        self.held = 0
        self.n = 0
        self.context = {}
        self.summary = dict(periodic81=0, glides81=0, joins81=0)
        ref = p.bank.reference
        if ref is None or not getattr(ref, "pitch_hop", None):
            return
        spec = estimate(ref.levels, ref.level_hop)
        if not spec or spec["free"]:
            return
        order = p.phrase.order[:512]
        for j, i in enumerate(order):
            if i in p.phrase.quiet or i in p.phrase.lead_in:
                continue
            m = p.bank.meta[i]
            if m["dur"] >= 0.36:
                w = p.long_pitch.get(i, p.fine_pitch.get(i, ()))
                if np.isfinite(w).sum() < 0.3 * FPS and m["dur"] >= 0.4:
                    t = m["t_on"] + np.arange(round(min(4.0, m["dur"]) * FPS)) / FPS
                    hz = np.interp(
                        t / ref.pitch_hop,
                        np.arange(len(ref.hz)),
                        ref.hz,
                        left=np.nan,
                        right=np.nan,
                    )
                    w = 1200 * np.log2(hz / 440) - 100 * (m["midi"] - 69)
                if len(w):
                    self.held += 1
                    obs = oscillation(i, w) or wide_wave(i, m, ref)
                    if obs:
                        self.waves[i] = obs
                        b = p.bank.meta[order[j - 1]] if j else None
                        self.context[i] = (
                            (m["midi"] - b["midi"], max(0.06, m["t_on"] - b["t_on"]))
                            if b
                            else (0, 0.42)
                        )
            if not j or i not in p.phrase.edges:
                continue
            prev = p.bank.meta[order[j - 1]]
            self.n += 1
            join = connection(i, m, prev, ref, *p.phrase.edges[i][:2])
            if join:
                self.joins[i] = join
                if join.glide is not None:
                    self.slides[i] = join
        self.summary = dict(
            periodic81=len(self.waves),
            glides81=len(self.slides),
            joins81=len(self.joins),
        )

    def choose(self, q, joined):
        # Query contains only events observed by the time of this key press.
        step = q.step

        def distance(e):
            return abs(e.step - step) + 1.3 * abs(
                np.log(max(0.06, q.elapsed) / e.elapsed)
            )

        j = s = None
        if (
            joined
            and abs(step) > 0
            and self.joins
            and len(self.joins) >= min(3, 0.2 * self.n)
        ):
            j = min(self.joins.values(), key=distance)
            if distance(j) > 5:
                j = None
            if j and 1 <= abs(step) <= 7 and 0.19 <= q.elapsed <= 1.95:
                s = min(
                    (v for v in self.slides.values() if v.step * step > 0),
                    key=distance,
                    default=None,
                )
                if s and (
                    abs(s.step - step) > 1.18
                    or distance(s) > min(1.30, distance(j) + 0.38)
                ):
                    s = None
                if s:
                    j = s
        return j, s


def apply(p, g, ctl, key, q, gap, amount, mode, policy=None, profile=None, evidence=None, evidence_mode="on", sequence=None, sequence_mode="on"):
    bank = getattr(p, "art81", None)
    if (
        bank is None
        or q is None
        or gap is None
        or amount <= 0
        or getattr(g, "local_kind", None) != "sustain"
    ):
        return ctl
    joined = g.previous >= 0 and gap < 0.032
    planned = None
    if policy is not None and getattr(p, "decision82", None) is not None:
        last_on, previous = getattr(p, "history82", (-1e10, 0.))
        if gap >= 1.2 or abs(p.last_on - q.elapsed - last_on) > 0.003:
            previous = 0.
        p.history82 = p.last_on, q.step
        join, s, planned, g.decision82 = p.decision82.plan(bank, q, joined, previous, policy)
        if profile and getattr(p, "profile83", None) is not None:
            join, s, planned = p.profile83.plan(g, q, joined, previous, profile, join, s, planned)
            if evidence is not None and hasattr(g, "profile83"):
                join, s, planned = evidence.plan(g, join, s, planned, evidence_mode)
                if sequence is not None:
                    join, s, planned = sequence.plan(p, g, join, s, planned, sequence_mode)
    else:
        join, s = bank.choose(q, joined)
    g.tech81 = report = {}
    if mode in ("join", "on") and join:
        report["join"] = [join.row, join.depth, join.rise]
        g.join81 = (join.depth, join.rise, min(1.0, amount))
    # Do not stamp the same portamento on adjacent joins. The source
    # record is retained, without using the next note or expected duration.
    last = getattr(p, "previous_slide81", None)
    p.previous_slide81 = None
    if (s and last and (last[0] == s.row or evidence is not None)
            and not getattr(g, "sequence88", {}).get("consecutive")
            and abs(p.last_on - q.elapsed - last[1]) < 0.003):
        s = None
    if mode in ("slide", "on") and s and not hasattr(g, "tech_slide"):
        p.previous_slide81 = (s.row, p.last_on)
        # Express only the shape over the new key interval; no donor notes.
        h = render_slide(g, ctl, key, amount, s.glide)
        n = min(len(h[0]), len(s.glide.span) + round(0.044 * FPS))
        y = ctl[0].copy()
        wet = np.clip((n - 1 - np.arange(n)) / (0.044 * FPS), 0, 1) * min(1.0, amount)
        y[:n] += wet * (h[0][:n] - y[:n])
        ctl = (y, *ctl[1:])
        report["slide"] = list(g.tech_slide)
    if policy is not None:
        if planned and not hasattr(g, "tech_vibrato"):
            wave, delay, confidence = planned
            ctl = render_wave(g, ctl, key, wave, min(1.0, amount), delay=delay, preserve=True)
            report["wave"] = [*g.tech_vibrato, delay, confidence]
        return ctl
    if mode in ("wave", "on") and bank.waves and not hasattr(g, "tech_vibrato"):
        # Use observed prevalence among long notes. Enter after a measured
        # delay, leaving short keys untouched even without knowing key-up.
        if len(bank.waves) >= max(1, 0.20 * bank.held):

            def cost(i):
                step, dt = bank.context[i]
                return (
                    0.4 * abs(q.step - step)
                    + abs(np.log(max(0.06, q.elapsed) / dt))
                    + 1
                    - bank.waves[i][2]
                )

            idx = min(bank.waves, key=cost)
            if cost(idx) > 1.4 + 5 * len(bank.waves) / bank.held:
                return ctl
            wave, delay, confidence = bank.waves[idx]
            delay = max(0.21, delay)
            ctl = render_wave(
                g, ctl, key, wave, min(1.0, amount), delay=delay, preserve=True
            )
            report["wave"] = [*g.tech_vibrato, delay, confidence]
    return ctl


def connect(y, sr, settings):
    """Reduce unexpected notches in the incoming voice with bounded headroom."""
    depth, rise, amount = settings
    n = round(0.102 * sr)
    if len(y) < 0.155 * sr:
        return

    def power(a, b):
        w = y[round(a * sr) : round(b * sr)]
        return 10 * np.log10(1e-12 + float(w @ w) / len(w))

    target = power(0.108, 0.152)
    current = power(0.018, 0.051)
    if min(target, current) < -60:
        return
    delta = np.clip(target - current - depth, -3.0, 4.0) * amount
    t = np.arange(n) / sr
    shape = np.sin(np.pi / 2 * np.clip(t / 0.018, 0, 1)) * np.sin(
        np.pi / 2 * np.clip((0.102 - t) / (0.048 + rise * 0.26), 0, 1)
    )
    gain = min(delta, max(0.0, 20 * np.log10(0.90 / max(1e-7, np.max(abs(y[:n]))))))
    y[:n] *= 10 ** (0.05 * gain * shape**2)
