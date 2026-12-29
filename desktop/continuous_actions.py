"""0.48. Relative, continuous actions from the behaviour reference.

All source analysis happens on bank load. Neither new notes nor absolute
spectral information are added to the stored behaviour or to its lookup.
"""

from dataclasses import dataclass, replace
import numpy as np
from scipy.ndimage import gaussian_filter1d
from desktop.boundary import ramp
from neural.perform import FPS

MODE = "label_continuous"


def proposals(hz, hop):
    # Find returns to stable plateaus on either side of a possible join.
    # Short and long support windows, independent of source event metadata.
    if not 0.001 <= hop <= 0.012 or len(hz) * hop < 0.25:
        return []
    # Bound the working set of the sliding median on long captures.
    if len(hz) * hop > 32:
        chunk, pad = round(30 / hop), round(0.32 / hop)
        found = []
        for a in range(0, len(hz), chunk):
            start = max(0, a - pad)
            for t, k in proposals(hz[start : a + chunk + pad], hop):
                u = t + start * hop
                if a * hop <= u < (a + chunk) * hop and (
                    not found or u - found[-1][0] >= 0.083
                ):
                    found.append((u, k))
        return found
    p = 69 + 12 * np.log2(np.maximum(1, hz) / 440)
    p[(hz < 40) | (~np.isfinite(hz))] = -100
    options = []
    for sec in (0.055, 0.095):
        n = max(5, int(round(sec / hop)))
        gap = max(1, round(0.012 / hop))
        half = n + gap
        windows = np.lib.stride_tricks.sliding_window_view(p, 2 * half + 1)
        a = windows[:, :n]
        b = windows[:, -n:]
        left, right = np.median(a, 1), np.median(b, 1)
        dist = np.abs(left - right)
        # Reject trills with unsteady centres and gaps in the middle.
        mad = np.maximum(
            np.median(abs(a - left[:, None]), axis=1),
            np.median(abs(b - right[:, None]), axis=1),
        )
        step = abs(np.rint(left) - np.rint(right))
        enough = (
            (dist >= 0.76)
            & (dist < 9.5)
            & (step >= 1)
            & (mad <= 0.19)
            & (left > 20)
            & (right > 20)
        )
        for k in np.flatnonzero(enough):
            lo, hi = left[k], right[k]
            v = windows[k]
            progress = (v - lo) / (hi - lo)
            if (v < 0).any() or np.max(abs(progress - 0.5)) > 1.08:
                continue
            if (
                min(np.mean(abs(a[k] - lo) < 0.34), np.mean(abs(b[k] - hi) < 0.34))
                < 0.73
            ):
                continue
            # A precise crossing and stable centre carry more weight than
            # the pitch interval. A step is a candidate boundary, not a slide.
            near = np.flatnonzero((progress[:-1] < 0.5) & (progress[1:] >= 0.5))
            if len(near) != 1:
                continue
            j = near[0]
            offset = j + (0.5 - progress[j]) / (progress[j + 1] - progress[j])
            if abs(offset - half) * hop > 0.024:
                continue
            time = (k + offset) * hop
            confidence = (
                mad[k]
                + 0.07 * abs(offset - half) / n
                + 0.12 * abs(hi - round(hi))
                - 0.25 * sec
            )
            options.append((float(confidence), float(time), float(hi)))
    out = []
    for cost, t, k in sorted(options):
        if not any(abs(t - a) < 0.083 for a, _ in out):
            out.append((t, k))
    return sorted(out)


@dataclass(frozen=True)
class Accent:
    confidence: float
    change: float
    dip: float
    rise: float
    extra: bool


def support(ref, when, extra=False):
    """A voiced valley is necessary but not sufficient to infer a join."""
    if ref.level_hop <= 0 or len(ref.levels) < 3:
        return
    t = np.arange(-22, 23) * 0.005
    x = (when + t - ref.level_start) / ref.level_hop
    if x[0] < 0 or x[-1] >= len(ref.levels):
        return
    db = np.interp(x, np.arange(len(ref.levels)), ref.levels)
    if not np.isfinite(db).all():
        return
    before, after = np.median(db[:9]), np.median(db[-9:])
    delta = after - before
    j = 10 + np.argmin(db[10:35])
    dip = max(0.0, (before + after) / 2 - db[j])
    if dip >= 11 or abs(delta) >= 12 or min(before, after) < -65:
        return
    hit = np.flatnonzero(db[j:] >= after - 1.8)
    rise = np.clip(0.005 * hit[0] if len(hit) else 0.08, 0.026, 0.10)
    weight = (1 - (dip / 11) ** 2) * (1 - (delta / 12) ** 2)
    return Accent(float(weight), float(delta), float(dip), float(rise), extra)


def recurrent(ref, t):
    """Reject recurring pitch returns even when each half looks stable.

    This veto deliberately also abstains on rapid alternating trills with
    no independent note evidence. A single scoop cannot establish a cycle.
    """
    hop = ref.pitch_hop
    i, n = round(t / hop), round(0.285 / hop)
    hz = ref.hz[max(0, i - n) : i + n + 1]
    if len(hz) * hop < 0.29 or np.any(hz < 40):
        return False
    p = 12 * np.log2(hz.astype(float) / 440)
    centre = np.median(p)
    if np.ptp(p) > 3.2:
        return False
    p -= centre
    # Successive returns must alternate and recur at comparable periods.
    up = np.flatnonzero((p[:-1] < 0) & (p[1:] >= 0))
    down = np.flatnonzero((p[:-1] > 0) & (p[1:] <= 0))
    for hits in (up, down):
        for left, right in zip(hits, hits[1:]):
            if not 0.107 <= (right - left) * hop <= 0.31:
                continue
            lag = right - left
            a, b = p[:-lag], p[lag:]
            if len(a) * hop < 0.085:
                continue
            if a @ b > 0.74 * max(0.01, np.linalg.norm(a) * np.linalg.norm(b)):
                return True
    return False


def inside_turn(t, intervals):
    """A short recurring swing is insufficient to overturn a labelled turn.

    Use corroborated high-resolution rows only. Leave both margins open for
    real entries and exits, and leave pre-existing verified slides intact.
    """
    return any(a + 0.080 < t < b - 0.080 for a, b in intervals)


def supplemental(ref, nav, edges, intervals=(), candidates=None):
    """Only rescue voiced note changes missing from both indexes.

    Never turn a newly detected pitch step into a portamento. Never split
    the interior of an existing motion, even if its centre is off the grid.
    """
    from desktop.motion import Event

    hop = ref.pitch_hop
    if not len(nav.time) or len(ref.hz) < 3 or not len(nav.rows):
        return []
    notes = np.asarray(nav.time)
    out = []
    for t, target in (proposals(ref.hz, hop) if candidates is None else candidates):
        if np.min(abs(notes - t)) < 0.080 or any(
            abs(t - e.time) < max(0.115, e.width * 0.5 + 0.060) for e in edges
        ):
            continue
        lo, hi = [round((t + shift) / hop) for shift in (-0.064, 0.064)]
        if lo < 0 or hi >= len(ref.hz):
            continue
        hz = ref.hz[lo : hi + 1]
        if not np.all(np.isfinite(hz) & (hz > 40)):
            continue
        p = 69 + 12 * np.log2(hz / 440)
        n = max(3, round(0.038 / hop))
        a, b = np.median(p[:n]), np.median(p[-n:])
        if not 0.76 <= abs(b - a) <= 6.45 or abs(target - b) > 0.32:
            continue
        if max(np.ptp(p[:n]), np.ptp(p[-n:])) > 0.58:
            continue
        # Reject oscillation, interrupted pitch and slow intermediate plateaus.
        z = (p - a) / (b - a)
        if np.sum((z > 0.15) & (z < 0.85)) * hop > 0.045:
            continue
        if np.sum((z[1:] > 0.5) != (z[:-1] > 0.5)) != 1:
            continue
        if inside_turn(t, intervals) or recurrent(ref, t):
            continue
        effort = support(ref, t, True)
        if not effort or effort.confidence < 0.42:
            continue
        i = np.searchsorted(notes, t) - 1
        if i < 0:
            continue
        prev = max(
            notes[i],
            out[-1].time if out else 0.0,
            max((e.time for e in edges if e.time < t), default=0.0),
        )
        if not 0.090 <= t - prev <= 2.8:
            continue
        row = nav.rows[np.argmin(abs(notes - t) + 0.04 * abs(nav.pitch - b))]
        out.append(
            Event(
                int(row),
                float(b - a),
                float(t - prev),
                effort.dip,
                effort.rise,
                None,
                t,
                float(a),
                float(b),
                effort.confidence,
                0.06,
            )
        )
    return out


def aligned(e, ref):
    """Fit measured glissando with robust local anchors and isotonic pooling.

    Keep both shoulders, not just a threshold crossing. Require supporting
    in-between values, stable endpoints and a smaller source-time residual.
    """
    if e.span is None:
        return
    from scipy.optimize import isotonic_regression

    hop = ref.pitch_hop
    i, half = round(e.time / hop), round(0.118 / hop)
    if i < half or i + half >= len(ref.hz):
        return
    y = ref.hz[i - half : i + half + 1]
    if not np.all(np.isfinite(y) & (y > 40)):
        return
    p = 69 + 12 * np.log2(y / 440)
    n = max(3, round(0.027 / hop))
    a, b = np.median(p[:n]), np.median(p[-n:])
    if (b - a) * e.step <= 0 or abs(b - a) < 0.60 or abs(b - a - e.step) > 0.36:
        return
    if max(np.ptp(p[:n]), np.ptp(p[-n:])) > 0.36:
        return
    u = (p - a) / (b - a)
    if np.max(abs(u - 0.5)) > 0.80:
        return
    t = (np.arange(len(u)) + i - half) * hop - e.time
    z = gaussian_filter1d(isotonic_regression(u).x.clip(0, 1), max(0.45, 0.003 / hop))
    if not (z[0] < 0.08 and z[-1] > 0.92):
        return
    left, right = np.interp([0.025, 0.975], z, t)
    left, right = max(t[0], left - 0.007), min(t[-1], right + 0.007)
    width = right - left
    if not 0.044 <= width <= 0.219 or abs(width - len(e.span) / FPS) > 0.082:
        return
    fit = np.interp(np.linspace(left, right, round(width * FPS) + 1), t, z)
    fit = (fit - fit[0]) / (fit[-1] - fit[0])

    def loss(v):
        clock = np.arange(len(v)) / FPS
        centre = np.interp(0.5, v, clock)
        estimate = np.interp(t + centre, clock, v)
        return np.mean(abs(estimate - u))

    if loss(fit) + 0.002 < loss(1 - e.span):
        return 1 - fit


def compile_bank(router, ref):
    protected = []
    for row, turn in router.turns.items():
        if turn.depth >= 32.0 and turn.quality >= 0.85:
            note = router.router.meta[row]
            protected.append((note["t_on"], note["t_on"] + note["dur"]))
    candidates = proposals(ref.hz, ref.pitch_hop) if len(ref.hz) else []
    router.extra = supplemental(ref, router.router.nav, router.edges, protected, candidates)
    router.accents = {}
    router.paths = {}
    for e in router.edges + router.extra:
        v = support(ref, e.time, e.span is None and e in router.extra)
        if v:
            router.accents[e.time] = v
        if e.span is not None:
            path = aligned(replace(e, span=router.shoulders.get(e.time, e.span)), ref)
            if path is not None:
                router.paths[e.time] = path


    from desktop.action_contours import compile_profiles
    compile_profiles(router, ref, protected, candidates)


def fallback(router, step, elapsed, row):
    """No competition with existing supported transitions or their credit."""
    cost, best = 1.20, None
    for e in (router.additional if getattr(router, "articulated", False) else router.extra):
        if e.step * step <= 0 or abs(step - e.step) > 0.92:
            continue
        d = abs(step - e.step) + 0.85 * abs(np.log2(elapsed / e.elapsed))
        d += 0.30 * (1 - e.confidence)
        if router.previous_event is not None:
            d -= 0.26 * np.exp(-abs(e.time - router.previous_event - elapsed) / 0.14)
        d -= 0.16 * np.exp(-abs(e.time - router.router.meta[row]["t_on"]) / 0.14)
        if d < cost:
            best, cost = e, d
    return best


def phrasing(router, g, strength):
    """Carry measured energy direction through a played connection.

    The preceding note is measured only over its elapsed part. There is
    no absolute microphone level and no iterative integration of deltas.
    """
    e = router.selected
    v = router.accents.get(e.time) if e is not None else None
    if v is None or g.previous < 0 or not hasattr(g, "prior_db"):
        return
    entry = g.linked
    if entry["voiced_join"] is None and entry["voiced_slide"] is None:
        return
    goal = g.boundary.goal
    if len(goal) < 0.28 * FPS:
        return
    # Weak evidence and elapsed note context reduce the effect. A fallback
    # row is just a source pointer, not a new synthesis training example.
    target = np.clip(v.change, -5.0, 5.0)
    level = np.median(goal[round(0.15 * FPS) : round(0.26 * FPS)])
    error = target - (level - g.prior_db)
    guide = v.confidence * min(1.0, strength)
    shift = np.clip(0.48 * error, -1.65, 1.65) * guide
    t = np.arange(len(goal)) / FPS
    weight = ramp((t - 0.054) / 0.078) * (1 - ramp((t - 0.25) / 0.37))
    goal[:] = np.clip(goal + weight * shift, -48.0, 9.0)
    entry.update(
        continuous_at=e.time,
        extra_join=v.extra,
        confidence=round(v.confidence, 4),
        source_change=round(v.change, 4),
        phrase_shift=round(float(shift), 4),
    )
    g.action_accent = v


def response(g, slopes):
    """Drive the receiving T's existing age and effort slopes at re-excitation.

    The position of the valley controls how much of a new attack is heard.
    Relative recovery is anchored at 180 ms. Never copy a B spectral band.
    """
    if (
        slopes is None
        or not hasattr(g, "action_accent")
        or not hasattr(g, "phase_response")
    ):
        return
    from desktop.acoustics import FPS as rate
    import torch

    v = g.action_accent
    delta = g.phase_response
    n = min(len(delta), int(.18 * rate) + 1) if getattr(g, "articulated", False) else len(delta)
    t = np.arange(n) / rate
    # Vary the 0.47 connected onset coefficient (0.42) by measured depth.
    attack = 0.16 + 0.58 * min(1.0, v.dip / 7) - 0.42
    dx = attack * (np.exp(-t / 0.072) - np.exp(-0.18 / 0.072))
    recovery = np.exp(-np.maximum(t - 0.023, 0) / v.rise)
    change = -np.tanh(v.dip / 8.0) * recovery * ramp(t / 0.014)
    force = dx[:, None] * slopes[0] + change[:, None] * slopes[2]
    weight = v.confidence * (1 - ramp((t - 0.09) / 0.09))
    change_db = weight[:, None] * 1.05 * np.tanh(force / 1.05)
    update = torch.as_tensor(change_db, dtype=delta.dtype)
    if getattr(g, "articulated", False):
        delta[:n] = (delta[:n] + update).clamp(-3., 3.)
    else:
        g.phase_response = (delta + update).clamp(-3., 3.)
    g.linked["action_response"] = True


def evolving(raw, turn):
    """Keep a contiguous run of matching periods. Reject unreliable margins."""
    raw = np.asarray(raw, dtype=float)
    p = turn.period
    low = gaussian_filter1d(raw, 0.006 * FPS)
    wave = low - gaussian_filter1d(low, 0.070 * FPS)
    # Use a run around the corroborated pair, not a fixed oscillator.
    i, j = turn.start, turn.start + 2 * p
    if j >= len(wave) or turn.quality < 0.84:
        return

    def okay(k):
        a, b = wave[k : k + p], wave[k + p : k + 2 * p]
        if len(b) != p or max(np.ptp(a), np.ptp(b)) > 208:
            return False
        if np.max(abs(np.diff(raw[k : k + 2 * p]))) > max(12, turn.depth * 0.48):
            return False
        return a @ b > 0.70 * max(1.0, np.linalg.norm(a) * np.linalg.norm(b))

    if not okay(i):
        return
    while i >= p + 0.04 * FPS and okay(i - p):
        i -= p
    while j + p < len(wave) - 0.035 * FPS and okay(j - p):
        j += p
    # Very short pairs have no evidence of subsequent development.
    # Do not reinterpret their lead-in as a second independent cycle.
    if j - i < 3 * p:
        return
    run = wave[i:j]
    amplitude = np.percentile(abs(run), 95)
    if not 0.62 * turn.depth <= amplitude <= 1.48 * turn.depth:
        return
    # End at the measured template phase with a differentiable taper.
    blend = ramp((np.arange(len(run)) - len(run) + p) / p)
    template = turn.motion[-p:]
    cycle = template[np.arange(len(run)) % p]
    run = run + blend * (cycle - run)
    # Use zero-crossing intervals of the complete run to attenuate phase
    # drift when the chosen two-cycle period is not representative.
    crossings = np.flatnonzero((run[:-1] < 0) & (run[1:] >= 0))
    if len(crossings) < 3:
        return
    times = crossings - run[crossings] / (run[crossings + 1] - run[crossings])
    if np.max(abs(np.diff(times) / p - 1)) > 0.23:
        return
    return i, run, template


def modulate(g, ctl, player, key, strength):
    if not getattr(g, "linked", None) or not g.linked.get("measured_turn"):
        return ctl
    row = g.linked["turn_row"]
    bank = player.motion_index
    item = bank.runs.get(row)
    if item is None:
        return ctl
    turn = bank.turns[row]
    i, run, template = item
    hz, fps = np.asarray(ctl[0]), ctl[2]
    nominal = 440 * 2 ** ((key - 69) / 12)
    x = 1200 * np.log2(hz / nominal)
    t = np.arange(len(x)) / fps
    onset = g.linked["turn_begin"]
    confidence = np.clip((turn.quality - 0.80) / 0.15, 0.0, 1.0)
    # Use the original phase at its own clock, without replaying initial
    # portamento. For wide sustained gestures do not double attenuate.
    delay = round(max(0.0, onset - turn.start / FPS) * FPS)
    pos = np.arange(len(x)) - i - delay
    continuation = template[pos % len(template)]
    v = np.where(
        (pos >= 0) & (pos < len(run)), run[pos.clip(0, len(run) - 1)], continuation
    )
    depth = g.tech_vibrato[2]
    wide = g.linked["recovered"]
    ceiling = 75.0 if wide else 35.0
    scale = min(1.1, depth / max(1.0, turn.depth))
    if wide:
        scale = min(1.0, strength, 78.0 / turn.depth)
    trend = gaussian_filter1d(x, 0.087 * fps, mode="nearest").clip(-8, 8)
    target = (trend + scale * v).clip(-ceiling, ceiling)
    # Initially retain the indexed rate. Gradually expose the movement
    # of the original longer recording without resetting its phase.
    exposure = (0.45 if wide else 0.30) + (0.55 if wide else 0.70) * ramp(
        (t - 0.48) / 0.38
    )
    amount = min(1.0, strength) * confidence * ramp((t - onset) / 0.066) * exposure
    y = x + amount * (target - x)
    if wide:
        # Limit any boost to cases with independent, repeated wide cycles.
        env = np.sqrt(2 * gaussian_filter1d((y - trend) ** 2, 0.062 * fps))
        gain = np.clip((depth - env) / max(1.0, depth), 0.0, 0.16)
        y += (
            confidence
            * ramp((t - onset) / 0.060)
            * ((y + (y - trend) * gain).clip(-75, 75) - y)
        )
    g.linked.update(
        run_cycles=len(run) // len(template), turn_support=round(float(confidence), 4)
    )
    return (nominal * np.exp2(y / 1200), *ctl[1:])
