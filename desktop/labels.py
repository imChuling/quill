"""Source-specific technique controls for the Native DDSP Solo keyboard.

The label specifies the requested action, never the shape. Work on recorded
relative trajectories only. No look-ahead, audio samples or receiver IDs.
"""

from dataclasses import replace

import numpy as np
from scipy.ndimage import gaussian_filter1d

from desktop.boundary import ramp
from desktop.technique_policy import Decision, cue
from desktop.techniques import active
from neural.perform import FPS


def coupling(pitch, energy, rate):
    """Learn the part of the measured level ripple phase-locked to pitch.

    Two predictors (offset and its quadrature) allow lag, including inverse
    phase. Reject weak fits and disagreement between halves of the note.
    """
    n = min(len(pitch), len(energy))
    edge = round(0.065 * FPS)
    if n - 2 * edge < 1.9 * FPS / rate:
        return None
    a = np.array([pitch[:n], energy[:n]], dtype=float)
    if not np.isfinite(a).all():
        return None
    band = gaussian_filter1d(a, 0.012 * FPS, axis=1) - gaussian_filter1d(
        a, 0.066 * FPS, axis=1
    )
    x, y = band[:, edge:-edge]
    if np.std(x) < 3 or np.std(y) < 0.1:
        return None
    design = np.column_stack((x, np.gradient(x) * (FPS / (2 * np.pi * rate))))
    # Ridge regularization for short or asymmetric turns.
    beta = np.linalg.solve(design.T @ design + np.eye(2) * 6 * len(x), design.T @ y)
    fit = design @ beta
    if any(
        np.dot(u, v) <= 0.28 * np.linalg.norm(u) * np.linalg.norm(v)
        for u, v in zip(np.array_split(fit, 2), np.array_split(y, 2))
    ):
        return None
    return beta * min(1.0, 0.10 / max(1e-9, np.linalg.norm(beta)))


class Vocabulary:
    """Prepared on the asset loader. Search includes phrase-initial gestures."""

    def __init__(self, p):
        t = p.techniques
        self.waves = t.waves
        self.joins = t.joins
        self.slides = getattr(getattr(p, "inflections", None), "slides", {})
        self.rows = {}
        self.ripple = {}
        self.survival = 0.0
        self.held = np.empty((0, 4))
        order = [
            i
            for i in p.phrase.order
            if i not in p.phrase.quiet and i not in p.phrase.lead_in
        ]
        meta = p.bank.meta
        if not order:
            return
        # Estimate P(vibrato | still held) on the take's own time scale.
        # Shrink toward the overall rate with two pseudo-observations.
        cutoff = np.clip(np.median([meta[i]["dur"] for i in order]), 0.48, 0.8)
        held = [i for i in order if meta[i]["dur"] >= cutoff]
        self.survival = (
            sum(i in t.waves for i in held) + 2 * len(t.waves) / len(order)
        ) / (len(held) + 2)
        center = np.median([meta[i]["level_db"] for i in order])
        prev = None
        for i in order:
            m = meta[i]
            step = 0 if prev is None else m["midi"] - prev["midi"]
            gap = 0.42 if prev is None else max(0.06, m["t_on"] - prev["t_on"])
            self.rows[i] = (
                float(step),
                float(np.log2(gap / 0.42)),
                float(m["level_db"] - center),
            )
            prev = m
            if i in t.waves:
                cents = p.fine_pitch.get(i, p.motion[i][0] * 1200.0)
                db = np.asarray(p.motion[i][1]).reshape(-1) * (20 / np.log(10))
                beta = coupling(cents, db, t.waves[i].rate)
                if beta is not None:
                    self.ripple[i] = beta

        self.held = np.array(
            [[*self.rows[i], float(i in t.waves)] for i in held]
        ).reshape(-1, 4)

    def probability(self, step, elapsed, velocity):
        """Condition on already observed tempo, signed leap and touch.

        Unfamiliar contexts shrink smoothly to this take's sustained rate.
        """
        point = (step, np.log2(max(0.06, elapsed) / 0.42), (velocity - 80.0) / 10.0)
        dist = (self.held[:, :3] - point) / [2.5, 0.80, 4.0]
        weights = np.exp(-0.5 * np.sum(dist * dist, axis=1))
        return float(
            (weights @ self.held[:, 3] + 2 * self.survival) / (2 + weights.sum())
        )

    def choose(self, pool, step, elapsed, velocity):
        if not pool:
            return None
        pace = np.log2(max(0.06, elapsed) / 0.42)
        level = (velocity - 80.0) / 10.0

        def distance(i):
            delta, timing, accent = self.rows[i]
            return (
                min(3.0, abs(delta - step) / 2.5)
                + 0.68 * min(3.0, abs(timing - pace))
                + 0.24 * min(3.0, abs(accent - level) / 3.0)
            )

        return int(min(pool, key=distance))

    def pressure(self, gesture, ctl, d, key):
        """Couple the actual rendered modulation, including the variable tail."""
        beta = self.ripple.get(d.wave)
        if beta is None:
            return
        nominal = 440.0 * 2 ** ((key - 69) / 12)
        goal = gesture.boundary.goal
        n = min(len(goal), len(ctl[0]))
        start = max(d.delay, d.travel + 0.045) if d.slide is not None else d.delay
        offset = round(start * FPS)
        if offset + 3 >= n:
            return
        x = 1200 * np.log2(ctl[0][offset:n] / nominal)
        phase = np.gradient(x) * (FPS / (2 * np.pi * self.waves[d.wave].rate))
        ripple = np.clip(beta[0] * x + beta[1] * phase, -1.6, 1.6)
        weight = ramp((np.arange(len(x)) / FPS - 0.055) / 0.09)
        goal[offset:n] = np.clip(goal[offset:n] + weight * ripple, -48.0, 11.0)


def choose_label(bridge, key, velocity, prev, art, now, request=None):
    """Resolve the excitation before retrieval, using only prior key events."""
    from desktop.local_drive import MODES

    p = bridge._live_player
    local = getattr(p, "local_drive", None)
    mode = bridge._technique_mode
    if mode not in MODES or local is None:
        if mode in MODES and request is None:
            request = "auto"
        return _choose_label(bridge, key, velocity, prev, art, now, request)
    raw_now = now
    interval = None if p.last_on is None else now - p.last_on
    gap = None if p.last_off is None else max(0., now - p.last_off)
    from desktop.linked import MODES as linked_modes
    # Score annotations and explicit modulation-wheel requests have priority.
    wheel = getattr(bridge, "_live_vib", None)
    unified = (mode in ("label_factor61", "label_intent60", "label_grace60", "label_shape59", "label_course", "label_residual", "label_residual_context", "label_stable", "label_contour56", "label_evolution", "label_context", "label_chain", "label_sequence", "label_gesture", "label_unified") and request is None
               and (getattr(p, "excitation_bank", None) is not None or
                    (mode in ("label_factor61", "label_intent60", "label_grace60", "label_shape59", "label_course", "label_residual", "label_residual_context", "label_stable", "label_contour56", "label_evolution", "label_context","label_chain") and getattr(p,"action_chain",None) is not None) or
                    (mode=="label_sequence" and getattr(p,"sequence_clock",None) is not None) or
                    (mode=="label_gesture" and getattr(p,"gesture_clock",None) is not None))
               and (wheel is None or 0.15 < wheel < 0.5))
    if mode in ("label_factor61", "label_intent60", "label_grace60", "label_shape59", "label_course", "label_residual", "label_residual_context", "label_stable", "label_contour56") and unified:
        from desktop.settling import evidence_time
        now = evidence_time(p, now)
        interval = None if p.last_on is None else now - p.last_on
    # Reuse the existing pitch, connection and phrase decisions.
    if mode in ("label_factor61", "label_intent60", "label_grace60", "label_shape59", "label_course", "label_residual", "label_residual_context", "label_stable", "label_contour56", "label_evolution", "label_context", "label_chain", "label_sequence", "label_gesture", "label_unified"):
        mode = "label_articulation"
    linked = (request is None and mode in linked_modes and getattr(p, "linked", None) is not None
              and (wheel is None or 0.15 < wheel < 0.5))
    if not linked and mode == "label_arc" and getattr(p, "transfer", None):
        # Never infer an automatic pressure history through a manual gesture.
        p.transfer.reset()
    if not linked and mode == "label_evidence" and getattr(p, "evidence", None):
        p.evidence.reset()
    if not linked and mode in ("label_articulation", "label_continuous", "label_fidelity", "label_response", "label_identity", "label_motion") and getattr(p, "motion_index", None):
        p.motion_index.reset()
    kind = local.select(mode.removeprefix("label_"), velocity, prev >= 0, interval, gap)
    if linked and p.linked.recovery is not None:
        kind = "sustain"
    # Preserve written requests. Do not attach an unrelated automatic
    # long vibrato or a slide to a separate strike.
    automatic_strike = (kind == "impact" and request is None and (wheel is None or .15 < wheel < .5))
    if request is None:
        request = "auto" if kind == "sustain" else "plain"
    plan = _choose_label(bridge, key, velocity, prev, art, now, request)
    if plan is None:
        return None
    d, x, source = plan
    if bridge._technique_mode in ("label_course", "label_shape59", "label_factor61", "label_intent60", "label_grace60"):
        p.factor_weights = None
        factor = getattr(p, "factor", None) if bridge._technique_mode == "label_factor61" else None
        policy = factor.policy if factor is not None else getattr(p, "intent", None)
        p.intent_trace = None
        p.pending_shape = None
        p.course_prediction = None
        model = getattr(p, "course", None)
        if unified and kind == "sustain" and not d.manual and model is not None:
            history = getattr(p, "course_state", None)
            prior = history[1][0] if history and history[0] == p.last_on else 0.
            d = model.plan(p, d, source, key, raw_now)
            if bridge._technique_mode in ("label_shape59", "label_factor61", "label_intent60", "label_grace60") and getattr(p, "gates", None) is not None:
                d = p.gates.choose(p,d,source,key,raw_now)
                if bridge._technique_mode != "label_shape59" and getattr(p, "intent", None) is not None:
                    d = policy.choose(p,d,source,key,raw_now,prior,bridge._technique_mode == "label_grace60")
                stamp, h = p.course_state
                p.course_state = stamp, (*h[:2],float(d.slide is not None),float(d.join is not None))
        else:
            p.course_state = None
    if linked:
        # -1 defers the matched-envelope control to the existing 0.38 lookup.
        from desktop.transfer import MODES as transfer_modes
        if mode in ("label_articulation", "label_continuous", "label_fidelity", "label_response", "label_identity", "label_motion"):
            router = p.motion_index
        elif mode == "label_evidence":
            router = p.evidence
        elif mode in transfer_modes:
            router = getattr(p, "transfer", None) or p.continuity
        else:
            router = p.continuity if mode == "label_contour" else p.linked
        row = -1 if mode == "label_link" else router.choose(p, mode, key, velocity, now)
        if unified and bridge._technique_mode in ("label_factor61", "label_intent60", "label_grace60") and kind == "sustain":
            from desktop.intent import check_linked
            check_linked(p, router, d, bridge._technique_mode == "label_grace60", policy)
        if (mode == "label_articulation" and kind == "sustain" and prev >= 0
                and source >= 0 and d.join is not None and not d.manual
                and d.slide is None and d.scoop is None and request == "auto"):
            e = router.selected
            if e is not None and e.confidence >= .60 and any(
                    e.time == step.time for step in router.steps_only):
                # Reserve this connected attack for the matched B boundary.
                # Evidence.apply plans it once, after the body is selected.
                d = replace(d, join=None)
        d = replace(d, linked_row=row)
    return replace(d, excitation=kind, automatic_strike=automatic_strike, unified=unified and (not d.manual or request == 'plain') and kind != 'impact'), x, source


def _choose_label(bridge, key, velocity, prev, art, now, request):
    """Build a plan for one attack. The target release time is unknown."""
    from desktop.technique_policy import interpret

    p = bridge._live_player
    if (
        art == "strum"
        or not active(bridge, bridge._trained, p)
        or getattr(p, "vocabulary", None) is None
    ):
        return None
    vocab = p.vocabulary
    if request is None:
        mode = bridge._technique_mode
        request = (
            getattr(bridge, "_key_label", "auto")
            if mode == "label_keys"
            else mode.removeprefix("label_")
        )
    energy = getattr(p, "energy", None)
    if request in ("drive", "shape"):
        drive = getattr(p, "drive_profile", None)
        request = "plain" if drive is not None and drive.energy.fall else "auto"
    if request == "energy":
        request = "auto"
    if request == "envelope":
        # Strip ornaments for a same-key comparison, keeping the handoff.
        request = "legato" if prev >= 0 else "plain"
    if request == "auto" and energy is not None and energy.fall and bridge._technique_mode == "label_energy":
        request = "plain"
    fresh = p.last_on is None or (p.last_off is not None and now - p.last_off >= 1.2)
    dt = 0.42 if fresh else max(0.01, now - p.last_on)
    step = 0 if fresh else key - p.last_pitch
    x = cue(step, dt, None if fresh else p.policy_cue)

    def pick(pool):
        return vocab.choose(pool, step, dt, velocity)

    if request == "auto" and p.policy is not None:
        d, x, source = interpret(bridge, key, prev, art, now)
        # A short key never spends a long-note opportunity. At the next
        # attack, only use an already observed release or elapsed interval.
        pending = getattr(p, "held_opportunity", None)
        if fresh:
            p.held_credit = 0.0
        elif pending is not None:
            age = dt if p.last_off is None else p.last_off - p.last_on
            threshold, residual = pending
            if age >= threshold:
                p.held_credit = float(
                    np.clip(0.86 * p.held_credit + residual, -0.48, 0.48)
                )
        p.held_opportunity = None
        if not d.manual and len(vocab.waves) >= 2:
            chance = vocab.probability(step, dt, velocity)
            start = float(np.clip(0.69 - 0.46 * chance, 0.36, 0.61))
            # The onset policy and the conditional sustain policy share the
            # same waveform. At most one can trigger per key.
            later = chance >= 0.16 and chance + getattr(p, "held_credit", 0.0) >= 0.5
            if d.wave is not None or later:
                row = d.wave if d.wave is not None else pick(vocab.waves)
                if d.wave is not None:
                    start = float(np.clip(d.delay - 0.10, 0.085, 0.20))
                d = replace(
                    d,
                    wave=row,
                    delay=start,
                    depth=float(np.ptp(vocab.waves[row].cycle) / 2),
                )
            p.held_opportunity = max(0.56, start + 0.16), chance - float(
                d.wave is not None
            )
        return d, x, source

    p.held_opportunity = None
    if request == "auto":
        wheel = getattr(bridge, "_live_vib", None)
        request = "both" if wheel is not None and wheel >= 0.5 else "legato"
    connected = prev >= 0 and key != prev and request in ("slide", "legato", "both")
    slide = pick(vocab.slides) if connected and request == "slide" else None
    join = pick(vocab.joins) if connected else None
    wave = pick(vocab.waves) if request in ("vibrato", "both") else None
    d = Decision(
        (0.0, 0.0, 0.0),
        wave,
        slide,
        join,
        float(np.ptp(vocab.waves[wave].cycle) / 2) if wave is not None else 0.0,
        vocab.slides[slide].duration if slide is not None else 0.0,
        vocab.joins[join][0] if join is not None else 0.0,
        0.0,
        True,
    )
    return d, x, prev if connected else -1


def shape_edge(p, g, d, ctl, strength, detached):
    """Select the level contour of the requested gesture, not an unrelated accent.

    Keep the onset of a detached reattack separate even when MIDI keys overlap.
    On connections align the measured minimum to the handoff, then follow
    its recovery in source seconds. Leave the preceding voice untouched.
    """
    goal = g.boundary.goal
    t = np.arange(len(goal)) / ctl[2]
    body = goal[(t >= 0.09) & (t < 0.15)]
    if not len(body):
        return
    ref = float(np.median(body))
    amount = min(strength, 1.0)
    if detached:
        g.join = 0.009
        # Suppress only the first few ms of a rearticulated, overlapping key.
        weight = 1 - ramp((t - 0.018) / 0.035)
        goal[:] -= amount * weight * np.clip(goal - ref + 15.0, 0.0, 16.0)
        return
    row = d.slide if d.slide is not None else d.join
    if row is None or row not in p.phrase.recoveries:
        return
    bottom, times, obs = p.phrase.recoveries[row]
    if not np.isfinite(obs).all() or len(times) < 3:
        return
    depth, rise, _ = p.phrase.edges[row]
    if d.slide is not None:
        # A recorded glide can start in a quiet pickup. Avoid applying the
        # unrelated accent's full silence to the pitched part of the glide.
        from desktop.techniques import Connected

        depth = min(depth, 11.0)
        g.separation = Connected(depth, rise, amount)
        g.join = float(0.024 - 0.009 * ramp(depth / 11.0))
    u = np.maximum(t - g.join, 0.0)
    curve = np.interp(bottom + u, times, obs)
    bottom_db = curve[0]
    relative = np.clip(curve - bottom_db - depth, -depth, 2.0)
    weight = 1.0 - ramp((t - 0.055) / 0.067)
    goal[:] += amount * weight * np.clip(ref + relative - goal, -10.0, 24.0)
