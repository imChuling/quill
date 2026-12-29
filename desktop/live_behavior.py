"""Causal selection and controls for the keyboard. All analysis runs outside the audio callback."""

from pathlib import Path

import numpy as np

from desktop.phrase import RecordedPhrase
from neural.expression import SelectedRows, reference_controls
from neural.neural_take import CKPT_DIR, UI_BEHAVIOR_ATTACK_S
from neural.perform import FPS, control_from_behavior
from neural.vibrato_retime import prepare_live_loop

# Side files are optional, and the NN may already have filtered out outlier slides.
_CONNECTIONS = {"violin": "urmp_vn_connections.npz", "trumpet": "urmp_tpt_connections.npz"}
_VIBRATO_HOLD = 0.8
_RELEASE_MARGIN = 0.12


def _vibrato_seconds(duration):
    return max(_VIBRATO_HOLD, min(duration, 1.4))


def connection_depths(bank, name, directory=CKPT_DIR):
    """dB at the incoming and outgoing boundary. Join by recording and note, never by row."""
    energy = bank.trajectories[:, 1]
    mid = np.median(energy[:, 16:32], axis=1)
    # Legacy trajectory banks only have relative log RMS and the gap in seconds.
    edges = np.column_stack((energy[:, :4].mean(1), energy[:, -4:].mean(1)))
    result = (mid[:, None] - edges) * (20 / np.log(10)) + 12 * np.clip(
        bank.features[:, 2:4] / 0.08, 0, 1
    )
    path = Path(directory) / _CONNECTIONS.get(name, "")
    if bank.meta and path.is_file():
        with np.load(path, allow_pickle=False) as data:
            for tr, idx, before, after in zip(
                data["track"], data["note_idx"], data["dip_in"], data["dip_out"]
            ):
                row = bank._contig_index.get((str(tr), int(idx)))
                if row is not None:
                    if np.isfinite(before):
                        result[row, 0] = before
                    if np.isfinite(after):
                        result[row, 1] = after
    ref = getattr(bank, "reference", None)
    if ref and bank.meta:
        # Imported + Style recordings retain the complete level track. Match
        # the same 60 ms boundary window used in analysis.connection.
        for j, entry in enumerate(ref.notes[1:], 1):
            prev = ref.notes[j - 1]
            if entry["t_on"] - prev["t_on"] - prev["dur"] > 0.5:
                continue
            center = (entry["t_on"] - ref.level_start) / ref.level_hop
            radius = 0.06 / ref.level_hop
            region = ref.levels[max(0, int(np.ceil(center - radius))) : int(center + radius) + 1]
            if len(region):
                dip = 0.5 * (prev["level_db"] + entry["level_db"]) - region.min()
                for item, side in ((entry, 0), (prev, 1)):
                    key = (item["src"], item["note_idx"])
                    row = bank._contig_index.get(key)
                    if row is not None:
                        result[row, side] = dip
    return np.clip(np.nan_to_num(result), 0, 40)


class LiveBehavior:
    """One keyboard's history. Only note-on, elapsed time and observed key-ups are available."""

    def __init__(self, bank, envelope, name):
        self.bank, self.envelope, self.name = bank, envelope, name
        from desktop.support74 import Actions
        self.actions74 = Actions(bank)
        from desktop.motion89 import Dynamics
        from desktop.detail90 import Touch
        self.touch90 = Touch(bank, getattr(self.actions74, "free", False))
        self.dynamics89 = Dynamics(bank, getattr(self.actions74, "free", False))
        from desktop.flow75 import Motion
        self.flow75 = Motion(bank, self.actions74)
        from desktop.movement76 import Continuations
        self.context76 = Continuations(bank, self.flow75)
        from desktop.breath77 import Breath
        self.breath77 = Breath(bank, self.context76)
        from desktop.position79 import learn as learn_entry
        self.position79 = learn_entry(bank)
        f = bank.features
        self.captured = bool(bank.meta and bank.meta[0].get("capture_version") == 1)
        self.phrase = RecordedPhrase.from_capture(bank) if self.captured else None
        self.motion = {}
        self.fine_pitch = {}
        self.long_pitch = {}
        colour68 = self.energy_motion = None
        self.sequence70 = self.choice69 = self.motion_paths = None
        if self.phrase is not None:
            from neural.neural_take import USER_STYLES_DIR
            path = USER_STYLES_DIR / (name + ".npz")
            if path.parent == USER_STYLES_DIR and path.is_file():
                with np.load(path, allow_pickle=False) as src:
                    if "crossings87" in src and src["crossings87"].shape == (len(bank.meta),101):
                        self.crossings87 = src["crossings87"]
                    if "balance68" in src:
                        track = src["balance68"]
                        if track.ndim == 1 and track.dtype.kind == "f":
                            colour68 = track
                    if "motion67" in src and "motion67_offsets" in src:
                        from desktop.motion_paths import unpack
                        self.long_pitch = unpack(src["motion67"], src["motion67_offsets"], len(bank.meta))
                    if "hybrid_cents" in src:
                        values = src["hybrid_cents"]
                        for i, m in enumerate(bank.meta):
                            idx = m["note_idx"]
                            if 0 <= idx < len(values):
                                v = values[idx]
                                if np.isfinite(v).any():
                                    self.fine_pitch[i] = v[np.isfinite(v)]
        ref = getattr(bank, "reference", None)
        if self.captured and ref is not None:
            # The reference retains the original clock beyond the 48-point
            # representation. Compute once off the MIDI and audio threads.
            for row, meta in enumerate(bank.meta):
                if meta["art"] != 1 or meta["dur"] < 0.5:
                    continue
                note = dict(index=meta["note_idx"], t0=0, dur=meta["dur"], midi=round(meta["midi"]))
                hz, _, bright, noise, db = reference_controls(ref, [note], 1.0)
                hz = hz.numpy().ravel().astype(float)
                offset = np.log2(hz / np.median(hz))
                self.motion[row] = (offset, db * (np.log(10) / 20), bright, noise)
        self.duration = float(np.clip(np.median(f[:, 1]), 0.20, 0.75))
        self.log_length = np.log2(np.maximum(f[:, 1], 0.02))
        self.depth = connection_depths(bank, name)
        self.pools = {}
        for label in range(3):
            query = [60, 0.4, 0, 0, 0, 0, label]
            self.pools[label] = bank._pool_and_dist(query, plain_only=label == 0)[0]
        if self.captured:
            # A single detected ornament should not colour every key in an
            # otherwise straight phrase. Consider all non-slide notes together.
            ordinary = np.flatnonzero(f[:, 6] != 2)
            if len(ordinary):
                self.pools[1] = ordinary
        self.sustained_vibrato = self._vibrato_pool()
        from desktop.behavior_model import BehaviorModel

        from desktop.phrase_memory import PhraseMemory

        self.model = BehaviorModel.learn(self)
        from desktop.articulation import Interpretation
        self.interpretation = Interpretation.fit(self.model)
        from desktop.portable import Transfer
        self.portable = Transfer.load(self.model) if self.captured else None
        from desktop.player_response import PlayerResponse

        self.memory = PhraseMemory.load(self.model)
        self.response = PlayerResponse.load(self.model) if self.memory is not None else None
        from desktop.habits import Habits
        self.habits = Habits.load(self.model, self.response)
        self.context_model = None
        self.evolution = None
        self.factor = self.intent = self.intent_profile = None
        self.gates = self.level_profile = None
        self.course = None
        self.signature = None
        self.settling = None
        self.action_chain = self.sequence_clock = self.gesture_clock = None
        self.resonant_actions = self.held_actions = self.phrasing = None
        self.excitation_bank = None
        self.motion_index = self.evidence = self.techniques = self.policy = None
        if self.phrase is not None and "midi" in bank.meta[0]:
            from desktop.techniques import Techniques
            self.techniques = Techniques(self)
            from desktop.technique81 import Inventory
            self.art81 = Inventory(self) if self.captured else None
            if self.art81 is not None:
                from desktop.decision82 import Model as Decision82
                self.decision82 = Decision82.fit(self, self.art81)
                from desktop.profile83 import Profile
                self.profile83 = Profile(self)
                from desktop.touch84 import Touch
                self.touch84 = Touch.fit(self)
                from desktop.phrase85 import Phrase
                self.phrase85 = Phrase.fit(self)
                from desktop.trajectory86 import Trajectory
                self.trajectory86 = Trajectory(self)
                from desktop.evidence87 import Evidence
                self.evidence87 = Evidence(self)
                from desktop.sequence88 import Sequence
                self.sequence88 = Sequence(self.evidence87)
                self.techniques.summary.update(intervals88=len(self.sequence88.buckets))
                self.techniques.summary.update(chains87=len(self.evidence87.chains),
                    slides87=len(self.evidence87.slides), joins87=len(self.evidence87.profile.joins),
                    checked87=hasattr(self, "crossings87"))
                self.techniques.summary.update(chains86=len(self.trajectory86.chains),
                                               slides86=len(self.trajectory86.slides))
                self.techniques.summary.update(notes85=self.phrase85.count, holds85=self.phrase85.holds)
                self.techniques.summary.update(edges84=len(self.touch84.rows),
                                               weight84=self.touch84.weight)
                self.techniques.summary.update(self.art81.summary)
                self.techniques.summary.update(periodic83=len(self.profile83.waves),
                                               joins83=len(self.profile83.joins),
                                               slides83=len(self.profile83.slides),
                                               breaks83=len(self.profile83.breaks))
            if self.portable is not None:
                self.techniques.summary.update(boundary64_count=self.portable.samples,
                                               portable_prior=self.portable.pooled)
            from desktop.technique_policy import Policy
            self.policy = Policy.fit(self)
            if self.policy is not None:
                from desktop.slide_context import SlideMap
                from desktop.sustain_motion import Sustain
                self.slide_map = SlideMap.fit(self)
                self.sustain_motion = Sustain(self)
                from desktop.inflection import Inflections
                self.inflections = Inflections(self)
                self.held_motion = Sustain(self, coupled=True)
                self.techniques.summary.update(scoops=len(self.inflections.scoops))
                self.techniques.summary.update(transfers=len(self.slide_map.sites),
                                               pooled=self.slide_map.weights is not None)
            from desktop.energy import Energy
            from desktop.drive import Drive
            self.energy = Energy.fit(bank)
            self.drive_profile = Drive.fit(bank, self.energy)
            from desktop.local_drive import LocalDrive
            self.local_drive = LocalDrive.fit(bank, self.drive_profile)
            from desktop.structure80 import learn as learn_structure
            self.structure80 = learn_structure(bank) if self.captured and self.local_drive else {}
            from desktop.flow import Flow
            self.flow = Flow.fit(bank, self.local_drive)
            from desktop.unified_drive import ExcitationBank
            self.excitation_bank = ExcitationBank.fit(bank, self.local_drive)
            from desktop.capture_response import Phrasing
            self.phrasing = Phrasing(bank)
            from desktop.gesture_clock import GestureClock
            clocks = GestureClock.fit(bank, self.local_drive, include_sequence=True, include_chain=True)
            self.gesture_clock, self.sequence_clock, self.action_chain = clocks or (None, None, None)
            from desktop.context_action import observations, Context
            self.context_model = Context.learn(observations(bank))
            from desktop.evolution import Evolution, observe
            from desktop.motion_signature import Signature
            motions = observe(bank)
            self.evolution = Evolution.learn(motions)
            self.signature = Signature.fit(motions)
            if self.signature is not None:
                self.techniques.summary.update(signature_notes=self.signature.rate.count,
                                               signature_depth=self.signature.depth.offset,
                                               signature_rate=self.signature.rate.offset)
            if self.evolution is not None:
                self.techniques.summary.update(evolution_notes=self.evolution.count,
                                               evolution_active=self.evolution.active,
                                               evolution_weight=self.evolution.confidence)
            from desktop.settling import Settling, observe as entries
            self.settling = Settling.learn(entries(bank))
            if self.settling is not None:
                self.techniques.summary.update(entry_notes=self.settling.count,
                                               entry_support=list(self.settling.support),
                                               entry_mix=list(self.settling.mix))
            if self.context_model is not None:
                self.techniques.summary.update(context_examples=self.context_model.count,
                                               context_support=self.context_model.support.tolist())
            if self.action_chain is not None:
                self.techniques.summary.update(chain_moves=len(self.action_chain.moves),
                                               chain_added=len(self.action_chain.added),
                                               chain_links=len(self.action_chain.follow),
                                               accents=len(self.action_chain.evidence))
            if self.sequence_clock is not None:
                self.techniques.summary.update(sequence_moves=len(self.sequence_clock.moves),
                                               sequences=len(self.sequence_clock.follow),
                                               sustain_pool=self.sequence_clock.support is not None)
            if self.gesture_clock is not None:
                self.techniques.summary.update(fast_moves=len(self.gesture_clock.moves),
                                               slow_bodies=len(self.gesture_clock.bodies))
            self.techniques.summary["excitation_shapes"] = (
                len(self.excitation_bank.events) if self.excitation_bank else 0
            )
            from desktop.linked import Linked
            self.linked = Linked.fit(self)
            if self.linked is not None:
                from desktop.continuity import Continuity
                self.continuity = Continuity(self, self.linked)
                from desktop.transfer import Transfer
                self.transfer = Transfer.fit(self.continuity)
                from desktop.evidence import Evidence
                self.evidence = index = Evidence(self)
                from desktop.motion import Motion
                self.motion_index = motion = Motion(self)
                self.techniques.summary.update(motion_edges=len(motion.edges),
                                               continuous_joins=len(motion.extra),
                                               articulation_steps=len(motion.steps_only),
                                               motion_slides=len(motion.slides),
                                               motion_peaks=len(motion.restored))
                self.techniques.summary.update(wide_count=len(index.wide),
                                               evidence_rows=len(index.model.rows) if index.model else 0,
                                               voiced_joins=len(index.edges), voiced_slides=len(index.slides))
                self.techniques.summary.update(transfer_rows=len(self.transfer.rows) if self.transfer else 0)
                self.techniques.summary.update(linked_count=len(self.linked.contours),
                                               restarts=len(self.continuity.parents),
                                               continuations=len(self.continuity.extended))
            if self.flow is not None:
                self.techniques.summary.update(flow_count=len(self.flow.paths))
            if self.local_drive is not None:
                self.techniques.summary.update(local=self.local_drive.summary())
            if self.drive_profile is not None:
                d = self.drive_profile
                self.techniques.summary.update(drive=d.kind, drive_count=d.count, drive_total=d.total,
                                               drive_rate=round(d.energy.fall, 1))
            if self.energy is not None:
                self.techniques.summary.update(decay=round(self.energy.fall, 1),
                                               impacts=self.energy.examples,
                                               candidates=self.energy.count)
            if self.policy is None and (self.energy is not None or self.drive_profile is not None):
                from desktop.sustain_motion import Sustain
                self.held_motion = Sustain(self, coupled=True)
            from desktop.labels import Vocabulary
            self.vocabulary = Vocabulary(self)
            from desktop.action_course import Course, examples
            self.course = Course.fit(examples(self, motions))
            from desktop.gesture_shape import prepare as prepare_shape
            prepare_shape(self, bank)
            from desktop.intent import prepare as prepare_intent
            prepare_intent(self)
            from desktop.factor import Factor
            self.factor = Factor.fit(self)
            if self.factor is not None:
                self.techniques.summary.update(
                    pressure_edges=int(self.factor.mask.sum()),
                    portable_edges=sum(r == "portable" for r in self.factor.policy.roles.values()))
            if self.course is not None:
                self.techniques.summary.update(course_edges=int(self.course.counts[1]),
                                               course_context=int((self.course.gain>0).sum()))
            self.techniques.summary.update(coupled_waves=len(self.vocabulary.ripple))
            from desktop.held_actions import HeldActions
            self.held_actions = HeldActions.fit(self)
            if self.held_actions is not None:
                from desktop.resonant_actions import extended
                self.resonant_actions = extended(self)
                from desktop.motion_paths import Paths
                self.motion_paths = Paths(self)
                from desktop.effort68 import Effort
                self.energy_motion = Effort(self, colour68)
                dynamics = self.energy_motion
                from desktop.choice69 import build
                self.choice69 = build(dynamics, bank)
                from desktop.sequence70 import Sequence
                self.sequence70 = Sequence(dynamics, self.choice69, bank.meta, colour68)
                from desktop.response71 import Contours
                self.response71 = Contours(self.sequence70, bank.meta, colour68)
                self.techniques.summary.update(support71=self.response71.support)
                self.techniques.summary.update(links70=self.sequence70.links,
                                               body70=len(self.sequence70.prior))
                self.techniques.summary.update(
                    choices69=len(self.choice69.active),
                    excluded69=len(dynamics.rows)-len(self.choice69.rows),
                    learned69=self.choice69.beta is not None)
                self.techniques.summary.update(
                    efforts68=len(dynamics.events),
                    pulses68=sum(dynamics.items[i].am for i in dynamics.rows),
                    tilts68=sum(dynamics.items[i].tilt for i in dynamics.rows),
                    prior68=dynamics.timing.shared is not None)
                self.techniques.summary.update(paths67=sum(map(len, self.motion_paths.runs.values())),
                                               edges67=len(self.motion_paths.edges))
                self.techniques.summary.update(corroborated66=len(self.resonant_actions.supported),
                                               recovered66=len(self.resonant_actions.added_rows),
                                               envelopes66=len(self.resonant_actions.paths))
                self.techniques.summary.update(held65_waves=len(self.held_actions.waves),
                                               held65_glides=len(self.held_actions.edges),
                                               held65_curves=len(self.held_actions.curves))
        self.reset()

    def _vibrato_pool(self):
        """Check the default hold once on the library loader, never in the MIDI callback."""
        if self.captured:
            # A capture may contain only one held note, or only vibrato.
            # The engine's automatic pool requires both plain and marked rows.
            f = self.bank.features
            held = [i for i in self.pools[1] if f[i, 1] >= 0.5]
            candidates = [
                i for i in held
                if i in self.motion or (f[i, 6] == 1 and self.bank._clear_vibrato(i))
            ]
            if len(candidates) * 2 <= len(held):
                return None
        else:
            clear = getattr(self.bank, "_auto_vib", None)
            if not clear or self.bank.vibrato_rare:
                return None
            candidates = [int(i) for i in self.pools[1] if i in clear]
        if not candidates:
            return None
        # Retiming can leave a clean onset but no usable final cycle. Ask the
        # same renderer as a key press, at a common pitch and neutral gain.
        # The actual key still checks its own length, pitch and intensity.
        loopable = []
        for i in candidates:
            n = self._frames(i, 1, _VIBRATO_HOLD)
            if self._pitch(i, 69, -1, 1, 1.0, n)[1] is not None:
                loopable.append(i)
        return np.asarray(loopable or candidates, dtype=np.intp)

    def _frames(self, row, label, seconds):
        if label == 1 and row in self.motion:
            return len(self.motion[row][0]) - round(_RELEASE_MARGIN * FPS)
        if self.captured and label != 2:
            # Let the attack, pitch and energy follow the same source clock.
            # Keep the release outside the held interval.
            seconds = np.clip(self.bank.features[row, 1] - _RELEASE_MARGIN, 0.4, 1.4)
        return round(seconds * FPS)

    def fork(self):
        """Make a new phrase cursor. Preserve aliases inside its fitted state graph.

        The bank's clone owns the retrieval index but shares the recording data.
        The audio device, voice and decoder are outside this graph. In production
        we fork a never-played template so even a clock's carry slot is empty.
        """
        import copy

        memo = {id(self.bank): self.bank.clone()} if hasattr(self.bank, "clone") else {}
        player = copy.deepcopy(self, memo)
        player.reset()
        return player

    def reset(self):
        if getattr(self, "choice69", None) is not None:
            self.choice69.reset()
        if getattr(self,"sequence70",None) is not None:
            self.sequence70.reset()
        self.action_credit = None
        if getattr(self, "sequence_clock", None) is not None:
            self.sequence_clock.reset()
        if getattr(self, "action_chain", None) is not None:
            self.action_chain.reset()
        self.factor_weights = None
        self.intent_trace = None
        self.pending_shape = None
        self.course_state = self.course_prediction = None
        self.history85 = None
        self.last86 = None
        self.context_history = None
        self.evolution_state = None
        self.entry_history = None
        self.key_history = None
        self.policy_cue = None
        self.portable_cue = None
        self.tech_balance = np.zeros(3)
        self.tech_deferred = 0.
        self.held_credit = 0.
        self.held_opportunity = None
        self.scoop_credit = 0.
        self.last_on = self.last_off = self.last_pitch = None
        self.previous_slide81 = None
        self.recent = []
        self.length = self.duration
        self.row = None
        self.position = 0
        self.action = None
        self.previous_accent = 0.

    def release(self, pitch, now):
        if pitch == self.last_pitch and self.last_off is None:
            self.last_off = now
            held = np.clip(now - self.last_on, 0.055, 2.0)
            self.length = 0.32 * self.length + 0.68 * held

    def select(self, pitch, label, joined, now, sequential=True):
        interval = now - self.last_on if self.last_on is not None else np.inf
        fresh = (
            not sequential
            or interval > 1.5
            or (self.last_off is not None and now - self.last_off > 0.48)
        )
        if fresh:
            self.reset()
        gap = None if self.last_off is None else max(0, now - self.last_off)
        # A long hold should not be guessed from a preceding fast run. This
        # estimate sets the retrieval context, not an automatic note-off.
        duration = self.length
        if not fresh and 0.045 < interval < 1.2:
            duration = 0.6 * duration + 0.4 * min(interval, duration * 1.6)
        if joined:
            target = 2.0
        elif gap is not None:
            target = min(26, 6 + gap * 215)
        else:
            target = 12.0
        pool = self.pools[label]
        lookup = duration
        if label == 1 and self.sustained_vibrato is not None:
            pool = self.sustained_vibrato
            # Match the control window before selection. The player's observed
            # duration still drives attack timing and the next note's history.
            lookup = _vibrato_seconds(duration) + _RELEASE_MARGIN
        cost = np.abs(self.bank.features[pool, 0] - pitch) / 9
        cost += np.abs(self.log_length[pool] - np.log2(lookup))
        cost += np.minimum(abs(self.depth[pool, 0] - target) / 8, 2.0) * (0.25 if fresh else 1)
        if not fresh:
            for i, row in enumerate(self.recent):
                cost[pool == row] += 1.35 / (i + 1)
            key = self.bank._contig_key(self.row)
            if key and self.bank.features[self.row, 3] < 0.5:
                nxt = self.bank._contig_index.get((key[0], key[1] + 1))
                if nxt is not None:
                    cost[pool == nxt] -= 0.55
        row = int(pool[cost.argmin()])
        if sequential:
            self.recent = [row] + self.recent[:2]
            self.last_on, self.last_off, self.last_pitch, self.row = now, None, pitch, row
        return row, float(duration)

    def _pitch(self, row, pitch, prev, label, strength, n):
        nominal = 440 * 2 ** ((pitch - 69) / 12)
        if label == 1 and row in self.motion:
            # Transfer only relative variation. Keep the MIDI centre and
            # bound adjacent-note bleed to the Reference transfer limit.
            offset = np.clip(self.motion[row][0][:n] * strength, -1 / 12, 1 / 12)
            fade = round(0.03 * FPS)
            offset[:fade] *= np.linspace(0, 1, fade)
            f0 = nominal * np.exp2(offset)
        else:
            f0 = self._trajectory_pitch(row, pitch, prev, label, strength, n)
        loop = None
        if label == 1:
            f0, loop = prepare_live_loop(f0, nominal, FPS)
        if loop is None:
            tail = min(n // 4, 25)
            f0[-tail:] = np.exp(np.linspace(1, 0, tail) * np.log(f0[-tail:] / nominal)) * nominal
        return f0, loop

    def _trajectory_pitch(self, row, pitch, prev, label, strength, n):
        # Reuse Quill's pitch anchoring, slide, label filtering and vibrato
        # retiming. Do not bake a phrase-end release into a held MIDI key.
        score = [dict(midi=pitch, dur=(n + round(_RELEASE_MARGIN * FPS)) / FPS, art=label, straight=not label)]
        if label == 2 and prev >= 0:
            score.insert(0, dict(midi=prev, dur=0.16, art=0, straight=True))
        curves = control_from_behavior(
            score,
            SelectedRows(self.bank, [row] * len(score)),
            pitch_glide=False,
            grid_lock=True,
            inner_rule=False,
            preserve_vibrato_rate=True,
            sustain_anchor=True,
            traj_gain=strength,
        )
        start = round(0.16 * FPS) if len(score) == 2 else 0
        return curves[0][0, start : start + n, 0].numpy().astype(np.float64)

    def _advance(self, pitch, now):
        # A held key is not a rest. Advance only when a new key is pressed.
        if self.last_off is not None and now - self.last_off >= 1.2:
            self.reset()
        self.row = self.phrase.order[self.position]
        self.position = (self.position + 1) % len(self.phrase.order)
        self.last_on, self.last_off, self.last_pitch = now, None, pitch
        return self.row, self.length

    def controls(self, pitch, velocity, art, prev, label, strength, now, sequential=True, follow_take=False):
        joined = prev >= 0 and art in ("slide", "legato")
        follow = follow_take and sequential and self.phrase is not None
        if follow:
            row, duration = self._advance(pitch, now)
        else:
            row, duration = self.select(pitch, label, joined, now, sequential)
        if self.captured and label == 1 and self.bank.features[row, 6] != 1:
            label = 0
        seconds = float(np.clip(duration, 0.16, 1.4))
        if self.envelope == "sustain":
            # Keep a usable hold region even when the player changes from a
            # fast run to a long key press. The attack has a separate clock.
            seconds = max(0.4, seconds)
        if label == 1:
            seconds = _vibrato_seconds(duration)
        n = self._frames(row, label, seconds)
        f0, loop = self._pitch(row, pitch, prev if joined else -1, label, strength, n)
        if follow and label == 0:
            # A clipped pickup or a slide borrowed for a straight key can
            # drift after the release is trimmed. Centre the audible body
            # while keeping the original start and the anchored hold intact.
            nominal = 440 * 2 ** ((pitch - 69) / 12)
            cents = 1200 * np.log2(f0 / nominal)
            weight = np.interp(np.arange(n), [0, .12*n, .75*n, n-1], [0, 1, 1, 0])
            bias = np.median(cents[n//6:3*n//4])
            f0 = nominal * np.exp2(np.clip(cents - weight * bias, -50, 50) / 1200)
        if self.captured and loop is None and label != 2:
            # Zero cents at the anchored tail keeps a straight hold steady.
            # None would start the engine's unrelated fallback oscillator.
            loop = np.zeros(1)

        # The borrowed note's last frames belong to its original release.
        # Stop in its sustained region. Keep contrast within a bounded range
        # so a noisy onset or a large Intensity setting cannot create a burst.
        t = np.arange(n) / FPS
        recorded = float(self.bank.features[row, 1])
        attack_end = np.clip(0.23 * min(recorded, duration), 0.022, 0.095)
        pos = np.interp(t, [0, attack_end, seconds], [0, 11, 36])
        if self.captured and label != 2:
            pos = 47 * t / (n / FPS + _RELEASE_MARGIN)
        if label == 1 and row in self.motion:
            energy, bright, noise = [x[:n].copy() for x in self.motion[row][1:]]
        else:
            trajectory = self.bank.trajectories[row]
            energy, bright, noise = [np.interp(pos, np.arange(48), x) for x in trajectory[1:4]]
        energy -= np.median(energy[n // 3 :])
        if follow:
            amp = self.phrase.shape(row, t, energy, strength, joined)
        else:
            amp = np.exp(np.clip(energy * strength * 0.85, -2.7, 0.35))
        if self.envelope == "pluck":
            amp *= np.exp(-t / max(0.16, seconds * 0.7))
        if not joined:
            attack = min(UI_BEHAVIOR_ATTACK_S.get(self.name, 0.024), duration * 0.55)
            u = np.minimum(t / attack, 1.0)
            amp *= 0.12 + 0.88 * u * u * (3 - 2 * u)
        amp /= max(1.0, amp.max())
        # Use the same attack clock for level and spectral motion. The source
        # stores relative centroid (octaves) and log10 spectral flatness.
        tilt = np.clip(bright * strength * 6.0, -4, 3)
        breath = np.power(10.0, np.clip(noise * strength, -0.5, 0.4))
        # The engine already applies the player's velocity at key-down.
        # Reused legato voices also need the new velocity and a fresh release.
        release = float(np.clip(1.0 - self.depth[row, 1] / 45, 0.38, 1.0))
        reflect = n // 2 if self.envelope == "sustain" else 0
        return f0, amp, float(FPS), tilt, breath, loop, (velocity, release, reflect)
