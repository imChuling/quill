"""Opt-in piano-roll performance planning. Output uses the existing 250 Hz controls."""

from dataclasses import dataclass

import numpy as np
import torch

from neural.perform import FPS


def motion_features(loud, bright, noise):
    """Relative brightness, noise and positive loudness change over 20 ms."""
    past = torch.nn.functional.pad(loud.transpose(1, 2), (5, 0), mode="replicate").transpose(1, 2)
    attack = (loud - past[:, :-5]).clamp(0, 2)
    return torch.cat([bright.clamp(-1, 1), noise.clamp(-1, 1), attack], dim=-1)


@dataclass
class Reference:
    notes: list
    trajectories: np.ndarray
    hz: np.ndarray
    pitch_hop: float
    levels: np.ndarray
    level_start: float
    level_hop: float

    @classmethod
    def load(cls, bank, meta):
        if "reference_hz" not in bank or not meta:
            return None
        return cls(
            meta,
            bank["trajectories"],
            bank["reference_hz"],
            float(bank["reference_hop"]),
            bank["reference_db"],
            float(bank["reference_level_start"]),
            float(bank["reference_level_hop"]),
        )

    def score(self):
        return [
            dict(
                start=row["t_on"],
                len=row["dur"],
                midi=round(row["midi"]),
                vel=100,
                art=("pluck", "vibrato", "slide")[row["art"]],
            )
            for row in self.notes
        ]


def get_reference(model):
    ref = getattr(model, "reference", None)
    if ref is None:
        raise ValueError("Reference needs a new + Style recording. Reimport the source WAV.")
    return ref


def _candidates(bank, note, first, last, previous):
    # Use existing label eligibility, including auto-vibrato and explicit straight notes.
    query = [note["midi"], note["length"], 0, 0, float(first), float(last), note["art"]]
    pool, _ = bank._pool_and_dist(query, plain_only=note["straight"])
    if not len(pool):
        raise ValueError("The behavior library contains no usable notes.")
    f = bank.features[pool]
    cost = np.abs(f[:, 0] - note["midi"]) / 7
    cost += np.abs(np.log2(np.maximum(f[:, 1], 0.01) / note["length"]))
    cost += 0.4 * (np.abs(f[:, 4] - first) + np.abs(f[:, 5] - last))
    # A successor can be outside the nearest neighbours. Keep the beam bounded.
    indices = np.argpartition(cost, min(11, len(pool) - 1))[:12]
    if previous is not None and bank.meta:
        successors = []
        for row in previous:
            key = bank._contig_key(row)
            if key:
                match = bank._contig_index.get((key[0], key[1] + 1))
                if match is not None:
                    successors.append(match)
        matches = np.flatnonzero(np.isin(pool, successors))
        indices = np.union1d(indices, matches[np.argsort(cost[matches])[:12]])
    return pool[indices], cost[indices]


def select_rows(bank, phrase):
    """Viterbi search over candidate notes. Contiguous runs preserve recorded gestures."""
    if not hasattr(bank, "_pool_and_dist"):
        raise ValueError("Phrase needs a recorded behavior library. Choose a + Style recording.")
    if not phrase:
        return []
    choices, parents, best = [], [], None
    for i, note in enumerate(phrase):
        previous = choices[-1] if i else None
        rows, local = _candidates(bank, note, i == 0, i == len(phrase) - 1, previous)
        if i:
            interval = note["midi"] - phrase[i - 1]["midi"]
            delta = bank.features[rows, 0][None, :] - bank.features[previous, 0][:, None]
            transition = np.minimum(np.abs(delta - interval) / 8, 1.5)
            # Match the join only where the score calls for a connected transition.
            if note["legato"] or note["art"] == 2:
                left = bank.trajectories[previous, 1, -4:].mean(1)
                right = bank.trajectories[rows, 1, :4].mean(1)
                transition += 0.4 * np.abs(left[:, None] - right[None, :])
            for j, row in enumerate(previous):
                key = bank._contig_key(row)
                if key and bank.features[row, 3] < 0.5:
                    successor = bank._contig_index.get((key[0], key[1] + 1))
                    if successor is not None:
                        transition[j, rows == successor] -= 1.25
            costs = best[:, None] + transition
            parents.append(costs.argmin(axis=0))
            local = local + costs.min(axis=0)
        choices.append(rows)
        best = local
    idx = int(best.argmin())
    path = [choices[-1][idx]]
    for i in reversed(range(len(parents))):
        idx = parents[i][idx]
        path.append(choices[i][idx])
    return path[::-1]


class SelectedRows:
    """Render-local cursor for control_from_behavior. The shared bank stays immutable."""

    use_art = True

    def __init__(self, bank, rows):
        self.bank = bank
        self.rows = iter(rows)
        self.auto_vibrato = bank.auto_vibrato
        self.vibrato_rare = bank.vibrato_rare

    def predict_with_duration(self, feat, plain_only=False):
        self.row = next(self.rows)
        return self.bank.trajectories[self.row], float(self.bank.features[self.row, 1])

    def predict(self, feat, plain_only=False):
        return self.predict_with_duration(feat)[0]

    def picked_vibrato(self):
        return self.auto_vibrato and self.row in self.bank._auto_vib


def reference_controls(ref, phrase, strength):
    """Warp one continuous recording by ordered MIDI onsets, preserving within-note motion."""
    start = phrase[0]["t0"]
    duration = phrase[-1]["t0"] - start + phrase[-1]["dur"]
    clock = np.arange(round(duration * FPS)) / FPS
    starts = np.array([p["t0"] - start for p in phrase])
    ids = [p["index"] for p in phrase]
    rows = [ref.notes[i] for i in ids]
    src = [r["t_on"] for r in rows]
    src_end = src[-1] + rows[-1]["dur"]
    mapped = np.interp(clock, np.r_[starts, duration], np.r_[src, src_end])
    good = np.isfinite(ref.hz) & (ref.hz > 0)
    if not good.any():
        raise ValueError("No voiced reference frames")
    pitch = np.interp(
        mapped, np.flatnonzero(good) * ref.pitch_hop, 69 + 12 * np.log2(ref.hz[good] / 440)
    )
    level = np.interp(
        mapped, ref.level_start + np.arange(len(ref.levels)) * ref.level_hop, ref.levels
    )
    # Center on the whole recording, including accents between separate phrases.
    center = np.median([r["level_db"] for r in ref.notes])
    loud = np.clip((level - center) / 8, -4, 1.8)
    bright, noise = np.zeros_like(clock), np.zeros_like(clock)
    frames = np.searchsorted(clock, np.r_[starts, duration])
    for i, (note, row) in enumerate(zip(phrase, rows)):
        region = slice(frames[i], frames[i + 1])
        # At unity, the detected score should retain the player's tuning.
        offset = pitch[region] - round(row["midi"])
        # Keep real step transitions on replay. When changing a melody, limit
        # bleed from adjacent pitches. Ignore octave-tracking errors.
        limit = 4.0 if row["art"] == 2 else 1.0
        if note["midi"] == round(row["midi"]):
            limit = 8.0
        offset = np.where(abs(offset) > 9, 0.0, offset)
        pitch[region] = note["midi"] + strength * np.clip(offset, -limit, limit)
        u = (mapped[region] - row["t_on"]) / row["dur"]
        for dim, arr in ((2, bright), (3, noise)):
            arr[region] = strength * np.interp(
                u, np.linspace(0, 1, 48), ref.trajectories[ids[i], dim]
            )
    f0 = 440 * 2 ** ((pitch - 69) / 12)
    return (
        torch.Tensor(f0)[None, :, None],
        torch.Tensor(loud)[None, :, None],
        bright,
        noise,
        level - center,
    )


def shape_controls(ctl, phrase, bank, rows, dynamics, reference):
    """Keep note accents separate from the local envelope and protect explicit rests."""
    from scipy.ndimage import gaussian_filter1d

    f0, loud, bright, noise = ctl[:4]
    clock = np.arange(loud.shape[1]) / FPS
    starts = np.array([p["t0"] - phrase[0]["t0"] for p in phrase])
    note_ids = np.searchsorted(starts, clock, side="right") - 1
    midi_db = np.array([np.clip(20 * np.log10(max(1, p["vel"]) / 100), -18, 3) for p in phrase])
    source_db = np.zeros(len(phrase))
    if reference:
        meta = get_reference(bank).notes
        center = np.median([r["level_db"] for r in meta])
        source_db = np.array([meta[p["index"]]["level_db"] - center for p in phrase])
    elif bank.meta and "level_db" in bank.meta[0]:
        center = np.median([r["level_db"] for r in bank.meta])
        source_db = np.array([bank.meta[i]["level_db"] - center for i in rows])
    has_levels = reference or (bank.meta and "level_db" in bank.meta[0])
    weight = {"midi": 0.0, "blend": 0.5, "source": 1.0}[dynamics] if has_levels else 0.0
    offsets = (1 - weight) * midi_db + weight * np.clip(source_db, -12, 8)
    if reference:
        # The continuous envelope already contains the source accent.
        offsets -= np.clip(source_db, -12, 8)
    offsets = gaussian_filter1d(offsets[note_ids], sigma=0.012 * FPS)
    control = loud[0, :, 0].numpy().copy() + offsets / 12
    gain_db = offsets * 0.5
    recording = getattr(bank, "reference", None)
    if recording and not reference:
        level_grid = np.arange(len(recording.levels))
    if reference:
        # Below the decoder's range, preserve measured silences with a smooth gain.
        gain_db += gaussian_filter1d(np.clip(ctl[4] + 19, -60, 0), sigma=1.5)
    for i in range(1, len(phrase)):
        left, right = phrase[i - 1], phrase[i]
        connected = right["legato"] or right["art"] == 2
        gap = max(0.0, left["dur"] - left["length"])
        consecutive = False
        if recording and not reference and not connected:
            a, b = rows[i - 1], rows[i]
            prior, following = bank.meta[a], bank.meta[b]
            consecutive = (
                following["note_idx"] == prior["note_idx"] + 1 and bank.features[a, 3] < 0.5
            )
        if consecutive:
            # Keep the real re-attack across adjacent retrieved notes. Taper into
            # their mid-note levels instead of applying a second generic notch.
            end = starts[i]
            width = min(0.095, 0.45 * left["dur"], 0.45 * right["dur"])
            region = slice(*np.searchsorted(clock, [end - width, end + width]))
            delta = clock[region] - end
            source = following["t_on"] + delta * min(
                1, 0.45 * min(prior["dur"], following["dur"]) / width
            )
            db = np.interp(
                (source - recording.level_start) / recording.level_hop, level_grid, recording.levels
            )
            anchor = np.interp(delta, [-width, width], [prior["level_db"], following["level_db"]])
            fade = 0.5 + 0.5 * np.cos(np.pi * delta / width)
            target = (db - anchor) / 8 + offsets[region] / 12
            control[region] += fade * (target - control[region])
            gain_db[region] += fade * np.clip(db - anchor + 19, -60, 0)
            gap = max(0.0, gap - bank.features[a, 3])
            depth = 0.0
        elif reference:
            prior = meta[left["index"]]
            source_gap = meta[right["index"]]["t_on"] - prior["t_on"] - prior["dur"]
            gap = max(0.0, gap - max(0.0, source_gap))
            depth = 0.0
        elif connected:
            depth = 0.45
        else:
            # Estimate detachment from recorded note edges and articulation ratio.
            a, b = rows[i - 1], rows[i]
            edges = bank.trajectories[a, 1, -4:].mean() + bank.trajectories[b, 1, :4].mean()
            depth = np.clip(0.55 - 0.35 * edges + 2.0 * (1 - bank.timing[a, 0]), 0.25, 2.3)
        if gap > 0.001 and not connected:
            depth = max(depth, min(3.0, gap / 0.032))
        release = min(left["length"] * 0.4, 0.045)
        attack = min(right["dur"] * 0.35, 0.025)
        end = starts[i]
        off = end - (0 if connected else gap)
        region = slice(*np.searchsorted(clock, [off - release, end + attack]))
        t = clock[region]
        phase = np.maximum((off - t) / release, (t - end) / attack)
        notch = 0.5 + 0.5 * np.cos(np.pi * np.clip(phase, 0, 1))
        control[region] -= depth * notch
        # Decoders have a non-zero floor. Enforce meaningful rests after synthesis too.
        if gap > 0.001 and not connected:
            gain_db[region] -= min(14, gap * 120) * notch
    loud = torch.Tensor(np.clip(control, -4.5, 2.0))[None, :, None]
    return (f0, loud, bright, noise), gain_db
