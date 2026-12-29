"""Causal performance adaptation for captured Native voices.

Fit a small multi-output regression per take. Its conditional distribution
uses whole residual gestures: averaging pitch waves destroys vibrato. The
model is immutable during playback. Cursor state belongs to the MIDI player.
"""

from dataclasses import dataclass

import numpy as np

# Natural units for regularization and matching, independent of instrument.
# accent dB, incoming dip dB, half-rise ms, pitch motion cents, body slope dB,
# relative brightness (octaves), log duration
SCALE = np.array([4.0, 9.0, 24.0, 12.0, 4.0, 0.22, 0.75])


def context(interval, elapsed, gap):
    """Observable at note-on, in relative pitch and physical time."""
    return np.array(
        [
            np.tanh(interval / 5.0),
            min(1.0, abs(interval) / 7.0),
            float(abs(interval) < 0.6),
            np.clip(np.log2(max(elapsed, 0.07) / 0.42), -2.0, 2.0),
            min(1.0, max(gap, 0.0) / 0.12),
        ]
    )


@dataclass(frozen=True)
class Action:
    row: int
    values: np.ndarray
    step: int
    previous: tuple
    memory: object = None
    cue: object = None
    personal: bool = False


def observe(player):
    """Measure only contiguous gestures. No guessed connections over dropped rows."""
    phrase, bank = player.phrase, player.bank
    valid = [i for i in phrase.order if i not in phrase.quiet | phrase.lead_in]
    rows, cues, pairs = [], [], []
    for left, i in zip(valid, valid[1:]):
        a, b = bank.meta[left], bank.meta[i]
        dt = float(b["t_on"] - a["t_on"])
        gap = dt - a["dur"]
        if (
            i not in phrase.edges
            or not 0.05 <= dt <= 2.5
            or gap >= 0.35
            or b["note_idx"] != a["note_idx"] + 1
            or b["dur"] < 0.14
        ):
            continue
        _, rise, _ = phrase.edges[i]
        _, times, levels = phrase.recoveries[i]
        dip = 0.5 * (a["level_db"] - b["level_db"]) - levels[abs(times) <= 0.06].min()
        cents, env, bright, _ = bank.trajectories[i]
        motion = np.percentile(cents[8:38], [10, 90])
        slope = 8.686 * (np.median(env[27:36]) - np.median(env[10:19]))
        shape = [
            np.clip(b["level_db"] - phrase.centre_db, -12.0, 6.0),
            np.clip(dip, 0.0, 34.0),
            1000.0 * rise,
            np.clip((motion[1] - motion[0]) / 2, 0.0, 35.0),
            np.clip(slope, -9.0, 9.0),
            np.clip(np.median(bright[2:9]) - np.median(bright[15:35]), -0.5, 0.5),
            np.log2(max(0.14, min(b["dur"], 2.0))),
        ]
        cue = context(b["midi"] - a["midi"], dt, gap)
        if np.isfinite(shape).all() and np.isfinite(cue).all():
            rows.append(shape)
            cues.append(cue)
            pairs.append((left, i))
    return np.asarray(rows), np.asarray(cues), pairs


class BehaviorModel:
    @classmethod
    def learn(cls, player):
        if player.phrase is None or not all("midi" in r for r in player.bank.meta):
            return None
        y, x, pairs = observe(player)
        if len(y) < 5 or not np.isfinite(y).all():
            return None
        return cls(y, x, pairs)

    def __init__(self, y, x, pairs):
        self.rows = np.array([i for _, i in pairs])
        self.indices = np.argsort(self.rows)
        self.sorted_rows = self.rows[self.indices]
        self.targets = y
        self.cues = x
        lookup = {i: k for k, i in enumerate(self.rows)}
        self.before = np.array([lookup.get(i, -1) for i, _ in pairs])
        self.mean = y.mean(0)
        self.spread = np.maximum(y.std(0), SCALE * 0.65)
        self.z = (y - self.mean) / self.spread
        self.start = x.mean(0)
        prev = self.z[self.before].copy()
        prev[self.before < 0] = 0.0
        self.features = np.column_stack((x - self.start, prev))
        # Shrink toward the recording's average, especially on short takes.
        d = self.features
        # Small takes do not support a dense VAR: previous brightness
        # should not be enough to predict the next pitch excursion. Keep
        # a lag for dynamics only. For the other outputs let the MIDI
        # context predict the mean and retain history in residual matching.
        self.weights = np.zeros((d.shape[1], len(SCALE)))
        for k in range(len(SCALE)):
            cols = [0, 1, 2, 3, 4] + ([5 + k] if k in (0, 4) else [])
            regressors = d[:, cols]
            prior = np.diag([10.0, 10.0, 8.0, 6.0, 2.0, 12.0][: len(cols)])
            self.weights[cols, k] = np.linalg.solve(
                regressors.T @ regressors + prior, regressors.T @ self.z[:, k]
            )
        self.residual = self.z - d @ self.weights
        # Expected distance to other gestures under the take distribution.
        # Summing per-feature distances keeps the important bimodal dips.
        from scipy.spatial.distance import cdist

        self.cloud = self.z.clip(-2.5, 2.5) * [1.0, 1.6, 0.55, 1.0, 0.55, 0.45, 0.4]
        distances = cdist(self.cloud, self.cloud, metric="cityblock")
        self.expected = distances.mean(1)
        # Reuse the existing city-block distances for bounded banks only.
        # At most 1.125 MiB per model. Preserve walk order and repetitions.
        self._distances = distances if len(distances) <= 384 else None

    def predict(self, cue, last):
        prior = np.zeros(len(SCALE)) if last is None else (last - self.mean) / self.spread
        f = np.concatenate((cue - self.start, prior))
        return f, np.clip(f @ self.weights, -1.8, 1.8)

    def next(self, player, pitch, velocity, now, joined, phrase=None, response=None):
        if phrase is None:
            response = None
        last = player.action
        if last is None or player.last_on is None:
            # Seed from an observed gesture without inventing a previous pitch.
            state = None
            if phrase is not None:
                _, state = phrase.response(self, self.cues[0], None, None)
            return Action(int(self.rows[0]), self.targets[0], 0, (), state, None, response is not None)
        elapsed = now - player.last_on
        gap = 0.0 if joined or player.last_off is None else now - player.last_off
        cue = context(pitch - player.last_pitch, elapsed, gap)
        f, mean = self.predict(cue, last.values)
        # Greedy energy-distance sampling from the observed distribution
        # with a conditional cost. Suppress collapse onto a few central
        # gestures, including on long keyboard runs. Bounded private history.
        walk = (last.row,) + last.previous[:15]
        used = np.searchsorted(self.sorted_rows, walk)
        distances = getattr(self, "_distances", None)
        if distances is None:
            observed = self.cloud[self.indices[used]]
            spread = abs(self.cloud[:, None] - observed).sum(-1).sum(1)
        else:
            spread = distances.take(self.indices[used], axis=1).sum(1)
        balance = (len(walk) + 1) * self.expected - spread
        dist = self.features - f
        cost = 0.42 * (dist[:, :5] ** 2).sum(1) + 0.075 * (dist[:, 5:] ** 2).sum(1)
        cost += 0.06 * ((self.z - mean) ** 2).sum(1)
        for i, row in enumerate(walk[:3]):
            cost += (self.rows == row) * 2.0 / (1 + i)
        cost -= 0.55 * np.clip((velocity - 94.0) / 42.0, -1.0, 1.0) * self.z[:, 0]
        state = None
        residual = self.residual
        if phrase is not None:
            mean, state = phrase.choose(self, cue, last, self.indices[used], cost)
            residual = phrase.innovation
            if response is not None:
                mean, residual = response.adjust(self, cue, last, cost, mean, residual)
        j = int(np.argmin(balance + cost))
        predicted = self.mean + (mean + residual[j]) * self.spread
        # Preserve local evidence when extrapolating from a short recording.
        delta = np.clip(predicted - self.targets[j], -0.8 * SCALE, 0.8 * SCALE)
        y = self.targets[j] + 0.65 * delta
        return Action(int(self.rows[j]), y, last.step + 1, walk, state, cue, response is not None)


def apply_action(player, gesture, ctl, pitch, label):
    """Adapt the trajectory before decoding. Never move a MIDI boundary."""
    from scipy.ndimage import gaussian_filter1d

    from desktop.boundary import ramp

    a = player.action
    m = player.model
    boundary = gesture.boundary
    strength = min(1.5, boundary.strength)
    origin = m.targets[np.flatnonzero(m.rows == a.row)[0]]
    accent, dip, rise, motion, slope, colour, _ = a.values
    fps = ctl[2]
    t = np.arange(len(gesture.db)) / fps
    # Carry the shape of a short detached gesture into a held key without
    # turning it into a note-off. Never borrow the source's release.
    scale = min(0.68, max(0.19, 2.0 ** a.values[6]))
    level = (accent - origin[0]) + (slope - origin[4]) * (ramp(t / scale) - 0.5)
    change = np.clip(level, -3.0, 3.0) * strength
    if gesture.previous >= 0 and a.step:
        # The original boundary may have had a different predecessor.
        # Recompute depth from the generated accent pair on the new melody.
        prev = player.previous_accent
        low = (accent + prev) * 0.5 - np.clip(dip, 0.0, 34.0)
        width = np.clip(2.0 * rise / 1000, 0.028, 0.12)
        blend = (1 - ramp((t - gesture.join - 0.012) / width)) * 0.78
        # Keep the actual shape of the entry. Only correct its valley,
        # instead of flattening the whole recovery into a silent plateau.
        band = (t >= gesture.join) & (t <= gesture.join + 0.04)
        if band.any():
            correction = low * strength - np.min((boundary.goal + change)[band])
            change += blend * np.clip(correction, -6.0, 6.0)
    if a.memory is not None and a.step and boundary.joined:
        # Keep the measured recovery after a deep trough. A delayed
        # crossfade can otherwise make a quick reattack sound detached.
        times, levels = player.phrase.attacks[a.row]
        reference = levels[(times >= .020) & (times <= .060)]
        band = (t >= .020) & (t <= .060)
        if len(reference) and band.any():
            wanted = (accent + np.median(reference)) * strength
            actual = np.median((boundary.goal + change)[band])
            window = ramp((t - .024) / .017) * (1 - ramp((t - .057) / .030))
            change += window * np.clip((wanted - actual) * .7, -2., 3.)
            if a.personal:
                # Recover body after a quick reattack without filling the
                # preceding trough. Correct only positive remaining deficit.
                deficit = wanted - np.median((boundary.goal + change)[band])
                recover = ramp((t - gesture.join - .013) / .014)
                change += recover * (1-ramp((t-.055)/.032)) * np.clip(deficit, 0., 2.5)
    boundary.goal = np.clip(boundary.goal + change, -48.0, 9.0)
    gesture.db = np.clip(gesture.db + np.clip(change, -4.0, 3.0), -24.0, 9.0)
    gesture.has_memory = a.memory is not None
    gesture.personal = a.personal
    gesture.learned_colour = float(np.clip((colour - origin[5]) * strength, -0.14, 0.14))
    if label == 2:
        return ctl
    # Preserve the captured vibrato phase and the player's centre pitch.
    base = 440.0 * 2 ** ((pitch - 69) / 12)
    cents = 1200 * np.log2(ctl[0] / base)
    factor = np.clip((motion - origin[3]) / max(8.0, origin[3]), -0.28, 0.28)
    u = np.arange(len(cents)) / fps
    cents += (
        factor
        * ramp((u - 0.06) / 0.07)
        * (1 - ramp((u - u[-1] + 0.06) / 0.06))
        * (cents - gaussian_filter1d(cents, 0.05 * fps))
    )
    return (base * np.exp2(np.clip(cents, -35, 35) / 1200), *ctl[1:])


def colour_plan(plan, gesture):
    """Retain harmonic detail and attenuate diffuse sustain in the receiver."""
    import torch

    from neural.ddsp import HOP, SR

    t = torch.arange(plan.shape[1], dtype=plan.dtype) * (HOP / SR)
    out = plan.clone()
    out[0] = (out[0] + gesture.learned_colour * torch.exp(-t / 0.07)).clamp(-0.45, 0.45)
    # Diffuse attacks can be meaningful, while sustained diffuse peaks
    # often coincide with weak partials. Don't brighten that region.
    diffuse = (out[1] / 0.35).clamp(0.0, 1.0) * (1.0 - torch.exp(-t / 0.095))
    out[0] -= 0.55 * diffuse * out[0].clamp_min(0.0)
    out[1] = torch.minimum(out[1], -0.025 * diffuse)
    if getattr(gesture, "has_memory", False):
        # Reduce short, isolated upward tilt spikes on diffuse sustains.
        # Preserve the receiver's attack, harmonic RMS and noise ceiling.
        import torch.nn.functional as F

        padded = F.pad(out[0].view(1, 1, -1), (2, 2), mode="replicate")
        local = F.avg_pool1d(padded, 5, stride=1).flatten()
        out[0] -= (out[0] - local).clamp(0, .08) * (.55 * diffuse)
    if getattr(gesture, "personal", False):
        # Weak, diffuse regions give unreliable colour observations. Preserve
        # the receiver's natural harmonic tilt there, including its register
        # and velocity response. Do not change the initial excitation.
        body = ((t-.060)/.085).clamp(0., 1.)
        uncertainty = torch.maximum(diffuse, 1.-out[2].clamp(0., 1.))
        out[0] *= 1. - .40*body*uncertainty
        out[1] = torch.minimum(out[1], -.065*body*diffuse)
    return out
