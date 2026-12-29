"""Neural render take: piano-roll notes (absolute time) -> behavior retrieval + DDSP -> full audio.

Adapter layer between the app and the neural pipeline:
  - piano-roll notes [{midi,start,len,vel,art}] -> split into phrases at gaps
  - each phrase becomes a sequential score [{midi,dur,art}] for control_from_behavior
  - render phrase by phrase, then place back on the timeline at the absolute start

Instrument registry INSTRUMENTS: each instrument = trajectory library + DDSP checkpoint + envelope strategy.
  violin   URMP violin, 7-dim features (with articulation labels, conditioned retrieval), sustain envelope
  trumpet  URMP trumpet, sustain envelope
  guitar   GuitarSet, 6-dim features (no articulation labels, plain nearest neighbor), pluck envelope
  glass    rubbed glass: DDSP trained on an 82 s recording, 24-note style library
The desktop app and the web render service (ui/render_service.py) share this table, so both offer the same timbres.

Articulation mapping (callers set the art string):
  "vibrato" -> 1   "slide" -> 2   everything else ("pluck"/"legato"/missing) -> 0 plain
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

QUILL_DIR = Path(__file__).resolve().parent.parent
CKPT_DIR = QUILL_DIR / "checkpoints"
USER_STYLES_DIR = QUILL_DIR / "assets" / "user_styles"

ART_MAP = {"vibrato": 1, "slide": 2}
PHRASE_GAP = 0.08  # a gap above 80 ms starts a new phrase (shorter gaps count as legato)
EDGE_FADE_S = 0.005  # fade in/out at phrase edges to prevent splice clicks
SLIDE_RANGE_CAP = 400.0  # slide trajectories with a pitch range above this many cents are outliers (octave jumps)

INSTRUMENTS = {
    "violin": {
        "traj": CKPT_DIR / "urmp_vn_trajectories.npz",
        "ckpt": CKPT_DIR / "ddsp_urmp_vn_12k.pt",
        "envelope": "sustain",
    },
    "trumpet": {
        "traj": CKPT_DIR / "urmp_tpt_trajectories.npz",
        "ckpt": CKPT_DIR / "ddsp_urmp_tpt_12k.pt",
        "envelope": "sustain",
    },
    "guitar": {
        "traj": CKPT_DIR / "guitarset_trajectories.npz",
        "ckpt": CKPT_DIR / "ddsp_guitarset.pt",
        "envelope": "pluck",
    },
    "glass": {
        "traj": CKPT_DIR / "glass_style.npz",
        "ckpt": CKPT_DIR / "ddsp_glass.pt",
        "envelope": "sustain",
    },
}

# Timbre checkpoints for the desktop app only. When the file exists, the app renders that built-in timbre with it; the
# behavior library stays the one in INSTRUMENTS. Eval scripts and the web demo leave ui_timbres off, so the paper's
# numbers still trace to INSTRUMENTS. Both are distilled from MIDI-DDSP (see checkpoints/MODEL_CARDS.md). Deleting a
# file puts the app back on the paper checkpoint.
UI_TIMBRE_CKPT = {
    "violin": CKPT_DIR / "ddsp_mididdsp_vn.pt",
    "trumpet": CKPT_DIR / "ddsp_mididdsp_tpt.pt",
}


# Behavior sources whose instrument cannot move its pitch. In glass_style.npz the notes labeled "vibrato" are not vibrato:
# a rubbed glass has vibration modes a few Hz apart (2 to 7 Hz in the source recording) and their beating reads as
# irregular pitch movement of 20 to 60 cents; none of those notes has a 4.5 to 7.5 Hz oscillation. The desktop app
# therefore renders a vibrato label as plain with these sources: retrieval uses the plain notes and the plain-note
# processing keeps only drift below 3 Hz. Evaluation scripts and the web service keep the labels (paper behavior).
UI_FIXED_PITCH_BEHAVIORS = frozenset({"glass"})


# Desktop app only: phrase-start attack time (control_from_behavior attack_s) for behavior sources that speak more
# slowly than the 30 ms bowed-string rule. Glass: in the source recording the seven notes that start from silence rise
# from 10% to 90% of their level in 45 to 200 ms, median 104 ms. 0.18 s of smoothstep in the control gives a 10-to-90%
# rise of about 110 ms on the keys and 65 to 80 ms in the piano roll (the loudness mapping steepens the curve). With
# the 30 ms rule a glass key reached full level in 16 ms and the first 60 ms carried 18 dB more energy off the note.
UI_BEHAVIOR_ATTACK_S = {"glass": 0.18}

# Desktop app only: the lowest pitch (Hz) each built-in timbre model was trained on. A DDSP harmonic number k was
# trained only if k times some training pitch was below Nyquist (8 kHz); the outputs for higher k are untrained. In
# the trained range they are above Nyquist and silent. Below it they are heard: the glass model, trained on 394 Hz
# and up, puts as much energy at 6 to 7 kHz (harmonics 47 to 60) as in the fundamental for any note under C4, and the
# violin and trumpet models do the same under about E3. The app sounds harmonics 1..floor(8000 / pitch floor) only.
# Glass: 1st percentile of pYIN f0 over its 13 training files. Violin and trumpet: lowest note of the URMP parts and
# of the MIDI-DDSP teacher phrases (MIDI 55 and 54).
UI_TIMBRE_F0_FLOOR = {"glass": 394.0, "violin": 196.0, "trumpet": 185.0}


def ui_harm_max(instrument, sr=16000):
    """Highest trained harmonic number of a built-in timbre (see UI_TIMBRE_F0_FLOOR), or None when unknown."""
    floor = UI_TIMBRE_F0_FLOOR.get(str(instrument))
    return int((sr / 2.0) // floor) if floor else None


def timbre_ckpt(name, ui=False):
    """Checkpoint a built-in timbre renders with: the app's own one if ui is set and the file exists, else the paper's."""
    p = UI_TIMBRE_CKPT.get(name) if ui else None
    return p if p is not None and p.exists() else INSTRUMENTS[name]["ckpt"]


# behavior-only sources (trajectory library, no DDSP timbre): usable as behavior, not as instrument.
BEHAVIOR_ONLY: dict = {}

# The vibrato model's instrument one-hot follows the training order in tools/train_vibrato.py
# (violin=0, cello=1, guitar=2), not the order of INSTRUMENTS. Other timbres use the violin slot
# (also a sustained instrument).
VIBRATO_INST_IDX = {"violin": 0, "guitar": 2}


# Default performance parameters for the UI (desktop piano roll and web). They are not render() defaults so that eval
# scripts keep the λ=0 / timing=0 baseline. The same holds for grid_lock and preserve_vibrato_rate: off in eval
# (paper behavior), on in the UI. target_lufs levels every UI render to one loudness; eval keeps peak normalization.
# legato_dip makes the piano roll's Legato label audible (see render); eval leaves every note change on the rule.
UI_RENDER_DEFAULTS = {
    "target_lufs": -18.0,
    "legato_dip": 0.5,
    "timing": 0.5,
    "continuity": 1.0,
    "contiguity": 1.0,
    "motion": 1.0,
    "grid_lock": 1.0,
    "preserve_vibrato_rate": 1.0,
}


# Phrase-end release for the desktop app's DDSP timbres. Without it the control stream stops 60 ms into the bow-release
# ramp and the audio is cut at about -16 dB. The web service keeps 0 so its clip length still matches the note table.
UI_RELEASE_S = 0.15

# Desktop app only: drop the DDSP noise branch below the played pitch (DDSP.forward noise_lowcut). All four trained
# noise branches put most of their energy into the lowest band, 0 to about 120 Hz, at 25 to 38 dB under the harmonics:
# a low rumble that is no part of the instrument and is audible under a pure tone such as the glass. Evaluation scripts
# and the web service keep the branch as trained.
UI_NOISE_LOWCUT = 1.0


def available_instruments():
    """Timbre names whose checkpoint and trajectory library are both present (used by the UI list and the server's /status)."""
    return [k for k, s in INSTRUMENTS.items() if s["ckpt"].exists() and s["traj"].exists()]


# user DDSP timbres baked on the desktop (neural/bake_ddsp.py): <name>.pt + <name>.json
USER_DDSP_DIR = QUILL_DIR / "assets" / "user_ddsp"


def user_ddsp_instruments():
    """List of "ddsp:<name>" (with a .pt and a readable .json)."""
    import json

    out = []
    if USER_DDSP_DIR.is_dir():
        for p in sorted(USER_DDSP_DIR.glob("*.pt")):
            if p.name.endswith(".partial.pt") or not p.with_suffix(".json").exists():
                continue
            try:
                json.loads(p.with_suffix(".json").read_text())
                out.append(f"ddsp:{p.stem}")
            except Exception:
                continue
    return out


def _user_ddsp_spec(name):
    """_Voice spec for a baked timbre: its own .pt, plus the user_styles library of the same name if present, else the base's library."""
    import json

    meta = json.loads((USER_DDSP_DIR / f"{name}.json").read_text())
    base = INSTRUMENTS.get(meta.get("base", "violin"), INSTRUMENTS["violin"])
    own = USER_STYLES_DIR / f"{name}.npz"  # saved timbres and bakes share one naming rule (bridge._safe_name)
    return {
        "ckpt": USER_DDSP_DIR / f"{name}.pt",
        "traj": own if own.exists() else base["traj"],
        "envelope": meta.get("envelope", base["envelope"]),
    }

# Learned behavior sources provide behavior only; the timbre still comes from the instrument's DDSP decoder.
# tools/train_distilled_behavior.py writes these files; missing ones are left out of the UI list.
DISTILLED_BEHAVIORS = {
    "mididdsp_distilled": CKPT_DIR / "behavior_distilled.pt",
}


class ConditionedNN:
    """Articulation-conditioned nearest neighbor.

    With 7-dim features (last dim = art) retrieval is conditioned. With 6-dim features (a library without articulation
    labels) it falls back to a plain nearest neighbor (use_art=False). The timing table (N,2) holds [articulation ratio,
    agogic ratio] per entry, derived from the features' dur/next_gap and the optional meta track grouping, so the
    library does not need re-extracting. predict_timing() uses the same pools as trajectory retrieval.
    """

    def __init__(self, features, trajectories, slide_cap=SLIDE_RANGE_CAP, meta=None):
        self.features = np.asarray(features, dtype=np.float32)
        self.trajectories = np.asarray(trajectories, dtype=np.float32)
        self.use_art = self.features.shape[1] >= 7
        if self.use_art:
            art = self.features[:, 6].astype(np.int64)
            # drop slide-pool trajectories with too large a pitch range (some exceed 700 c: octave jumps)
            rng = self.trajectories[:, 0].max(axis=1) - self.trajectories[:, 0].min(axis=1)
            keep = (art != 2) | (rng <= slide_cap)
            self.features, self.trajectories, art = (
                self.features[keep],
                self.trajectories[keep],
                art[keep],
            )
            if meta is not None and len(meta) == len(keep):
                meta = [meta[i] for i in np.where(keep)[0]]
            self.art = art
            self._pools = {a: np.where(art == a)[0] for a in np.unique(art)}
        self.base = self.features[:, :6]
        self._std = self.base.std(axis=0) + 1e-8
        self._norm = self.base / self._std
        self.timing = self._compute_timing(self.features, meta)
        # contiguous retrieval index: (track, note_idx) -> library index, so predict(contiguity>0) can find the note after the previous pick
        self.meta = meta if (meta is not None and len(meta) == len(self.features)) else None
        self.last_idx = None
        self._contig_index = {}
        if self.meta:
            for i in range(len(self.meta)):
                k = self._contig_key(i)
                if k is not None:
                    self._contig_index[k] = i

    supports_concat = True  # predict() accepts prev_traj/concat_lambda/contiguity (the distilled model does not)

    auto_vibrato = False  # enable_auto_vibrato turns it on (desktop app); control_from_behavior reads it
    vibrato_rare = False  # set with it: under a quarter of the long vibrato-labeled entries carry clear vibrato

    def _clear_vibrato(self, i, min_pp=15.0, min_share=0.5):
        """True if entry i's pitch trajectory carries vibrato: after removing a quadratic trend it moves at least
        min_pp cents peak to peak and has at least min_share of its 1 to 12 Hz modulation energy at 4.5 to 7.5 Hz."""
        dur = float(self.features[i, 1])
        c = self.trajectories[i, 0].astype(np.float64)
        n = len(c)
        x = np.linspace(-1.0, 1.0, n)
        r = (c - np.polyval(np.polyfit(x, c, 2), x))[int(0.1 * n) : int(0.9 * n)]
        fps = n / max(dur, 1e-3)
        spec = np.abs(np.fft.rfft(r * np.hanning(len(r)), 1024)) ** 2
        fr = np.fft.rfftfreq(1024, 1.0 / fps)
        band = (fr >= 1.0) & (fr <= min(12.0, fps / 2.0))
        vib = (fr >= 4.5) & (fr <= 7.5)
        share = spec[vib].sum() / (spec[band].sum() + 1e-12) if vib.any() else 0.0
        return bool((r.max() - r.min() >= min_pp) and (share >= min_share))

    def enable_auto_vibrato(self, min_dur=0.5):
        """Let the library decide how a plain (unmarked) note is played. Returns the number of vibrato entries opened to
        plain queries.

        A plain query then searches the plain entries plus the vibrato-labeled entries of at least min_dur seconds that
        carry clear vibrato (_clear_vibrato). When one of those is the nearest, the note is processed as a vibrato note.
        A violin library, where most long notes vibrate, gives long plain notes vibrato; a trumpet library, with a
        handful of such entries, almost never does. Slide queries and timing retrieval are unchanged.
        Vibrato queries are unchanged too, unless real vibrato is rare in the library: when under a quarter of its
        long vibrato-labeled entries are clear (URMP trumpet: 4%), vibrato_rare is set and a vibrato query is answered
        like a plain one, so the label does not pull in notes that only wobble. A library with labeled notes but no
        clear vibrato at all (a rubbed glass, whose labeled notes are mode beating) plays every plain or vibrato
        query from its plain entries.
        Nothing is enabled for a library without labels or without vibrato-labeled entries."""
        if not self.use_art or 0 not in self._pools or 1 not in self._pools:
            return 0
        long_vib = [int(i) for i in self._pools[1] if float(self.features[i, 1]) >= min_dur]
        clear = [i for i in long_vib if self._clear_vibrato(i)]
        self.vibrato_rare = len(clear) < 0.25 * max(len(long_vib), 1)  # also when nothing labeled vibrates
        self._auto_vib = frozenset(clear)
        self._auto_pool = np.sort(np.concatenate([self._pools[0], np.asarray(clear, dtype=self._pools[0].dtype)]))
        self.auto_vibrato = True
        return len(clear)

    def picked_vibrato(self):
        """True if the last retrieved entry is one of the clear-vibrato entries opened by enable_auto_vibrato."""
        return self.auto_vibrato and self.last_idx is not None and int(self.last_idx) in self._auto_vib

    def drop_weak_vibrato(self, min_pp=15.0, min_share=0.5, min_dur=0.5, min_keep=200):
        """Take vibrato-labeled entries that carry no vibrato out of the vibrato pool. Returns how many were dropped.

        The label comes from an extraction rule and some labeled notes barely oscillate (13% of the URMP violin notes of
        0.5 s or longer). An entry stays if its pitch trajectory, after removing a quadratic trend, moves at least min_pp
        cents peak to peak and has at least min_share of its 1 to 12 Hz modulation energy between 4.5 and 7.5 Hz.
        Entries shorter than min_dur hold too few cycles to judge and stay. Nothing changes when fewer than min_keep
        entries would remain (a library with little real vibrato, such as the URMP trumpet) or when the library has no
        labels. Only the pool index changes: plain and slide retrieval are untouched."""
        if not self.use_art or 1 not in self._pools:
            return 0
        pool = self._pools[1]
        keep = np.ones(len(pool), bool)
        for j, i in enumerate(pool):
            if float(self.features[i, 1]) < min_dur:
                continue
            keep[j] = self._clear_vibrato(int(i), min_pp, min_share)
        if int(keep.sum()) < min_keep or keep.all():
            return 0
        self._pools = dict(self._pools)  # clones made before this call keep their own view
        self._pools[1] = pool[keep]
        return int((~keep).sum())

    def clone(self):
        """Shallow copy sharing all arrays, with only its own last_idx.

        Live playing (MIDI thread) and offline rendering (UI thread) each get one, so their contiguous-retrieval state stays separate.
        """
        import copy

        c = copy.copy(self)
        c.last_idx = None
        return c

    @staticmethod
    def _compute_timing(features, meta):
        """[articulation ratio, agogic] per entry.

        articulation ratio = sounding duration / IOI (IOI = dur + next_gap): legato ≈ 1, staccato < 1.
        Guitar notes ring over the next onset (dur > IOI) and are clamped to 1; next_gap > 0.5 marks a phrase end and is not shortened.
        agogic = this note's IOI / median IOI of its neighbors in the same piece (needs the meta track grouping):
        local rubato, clamped to 0.7 to 1.4. Without meta it is always 1 (articulation only).
        """
        dur = features[:, 1].astype(np.float64)
        nxt = features[:, 3].astype(np.float64)
        ioi = dur + np.clip(nxt, 0.0, None)
        art_ratio = np.clip(dur / np.maximum(ioi, 1e-6), 0.25, 1.0)
        art_ratio[nxt > 0.5] = 1.0
        agogic = np.ones(len(dur), np.float64)
        if meta:
            track_of = [
                str(m.get("track") or m.get("track_id") or m.get("src") or "") for m in meta
            ]
            by_track = {}
            for i, t in enumerate(track_of):
                by_track.setdefault(t, []).append(i)
            W = 4  # neighborhood radius (±4 notes, a 9-note window)
            for idxs in by_track.values():
                seq_ioi = ioi[idxs]
                for j, i in enumerate(idxs):
                    if nxt[i] > 0.5:
                        continue  # IOI at a phrase end is meaningless; keep 1
                    lo, hi = max(0, j - W), min(len(idxs), j + W + 1)
                    local = float(np.median(seq_ioi[lo:hi]))
                    if local > 1e-6:
                        agogic[i] = np.clip(ioi[i] / local, 0.7, 1.4)
        return np.stack([art_ratio, agogic], axis=1).astype(np.float32)

    _CONCAT_EDGE = 4  # number of edge frames averaged for the concatenation cost

    def _pool_and_dist(self, feat, plain_only=False):
        """Given a feature vector, return (pool indices, context distances). plain_only keeps a plain query on the
        plain entries even in auto-vibrato mode (a note the user marked "straight")."""
        feat = np.asarray(feat, dtype=np.float32)
        if self.use_art:
            a = int(round(float(feat[6]))) if len(feat) >= 7 else 0
            auto = self.auto_vibrato and not plain_only and (a == 0 or (a == 1 and self.vibrato_rare))
            pool = self._auto_pool if auto else self._pools.get(a)
            if pool is None or len(pool) == 0:
                pool = np.arange(len(self.base))
        else:
            pool = np.arange(len(self.base))
        q = feat[:6] / self._std
        dist = np.linalg.norm(self._norm[pool] - q, axis=1)
        return pool, dist

    def _nearest(self, feat, plain_only=False):
        pool, dist = self._pool_and_dist(feat, plain_only)
        return int(pool[int(np.argmin(dist))])

    def _contig_key(self, idx):
        """(track, note_idx) for deciding "the next note in the same source phrase"; None without meta."""
        m = self.meta[idx] if self.meta and idx < len(self.meta) else None
        if not m:
            return None
        tr = m.get("track") or m.get("track_id") or m.get("src")
        ni = m.get("note_idx")
        return (str(tr), int(ni)) if tr is not None and ni is not None else None

    def predict(self, feat, prev_traj=None, concat_lambda=0.0, contiguity=0.0, plain_only=False):
        """Retrieve one (4,48) trajectory.

        concat_lambda > 0: rerank the top 8 by concatenation cost against the previous note's endpoint. contiguity > 0: a candidate
        that directly follows the previous pick in its source (same track, note_idx+1) has its cost reduced by contiguity, so a
        phrase tends to come from one recorded phrase. The chosen library index is stored in self.last_idx.
        """
        return self.predict_with_duration(feat, prev_traj, concat_lambda, contiguity, plain_only)[0]

    def predict_with_duration(self, feat, prev_traj=None, concat_lambda=0.0, contiguity=0.0, plain_only=False):
        """Return the selected trajectory and its recorded duration from the same library row."""
        idx = self._select(feat, prev_traj, concat_lambda, contiguity, plain_only)
        self.last_idx = idx
        return self.trajectories[idx], float(self.features[idx, 1])

    def _select(self, feat, prev_traj, concat_lambda, contiguity, plain_only=False):
        last = getattr(self, "last_idx", None)
        if prev_traj is None or (concat_lambda <= 0 and contiguity <= 0):
            return self._nearest(feat, plain_only)
        pool, dist = self._pool_and_dist(feat, plain_only)
        k = min(8, len(pool))
        top_k = np.argpartition(dist, k)[:k] if k < len(pool) else np.arange(len(pool))
        e = self._CONCAT_EDGE
        prev_p = float(np.mean(prev_traj[0, -e:]))
        prev_e = float(np.mean(prev_traj[1, -e:]))
        want = None
        if contiguity > 0 and last is not None:
            pk = self._contig_key(last)
            if pk is not None:
                want = (pk[0], pk[1] + 1)
                # the next source note may be outside the top 8; add it if it is in the same-label pool
                nxt = self._contig_index.get(want) if hasattr(self, "_contig_index") else None
                if nxt is not None and nxt in set(pool.tolist()) and nxt not in pool[top_k]:
                    j_extra = int(np.where(pool == nxt)[0][0])
                    top_k = np.append(top_k, j_extra)
        best_j, best_cost = top_k[0], float("inf")
        for j in top_k:
            idx = int(pool[j])
            cand = self.trajectories[idx]
            cc = abs(prev_p - float(np.mean(cand[0, :e]))) + abs(
                prev_e - float(np.mean(cand[1, :e]))
            )
            total = float(dist[j]) + concat_lambda * cc
            if want is not None and self._contig_key(idx) == want:
                total -= contiguity
            if total < best_cost:
                best_cost = total
                best_j = j
        return int(pool[best_j])

    # Distance mask for timing retrieval: drop the prev_gap/next_gap dims. Gaps are what timing retrieval produces, so they
    # cannot be a query condition: a legato query (gap=0) would only return legato notes and timing would never transfer.
    _TIMING_MASK = np.array([1.0, 1.0, 0.0, 0.0, 1.0, 1.0], np.float32)

    def predict_timing(self, feat):
        """Retrieve the (articulation ratio, agogic ratio) of the nearest entry.

        Same pool as trajectory retrieval; the distance uses only midi, dur and the phrase-start/phrase-end flags.
        """
        feat = np.asarray(feat, dtype=np.float32)
        if self.use_art:
            a = int(round(float(feat[6]))) if len(feat) >= 7 else 0
            pool = self._pools.get(a)
            if pool is None or len(pool) == 0:
                pool = np.arange(len(self.base))
        else:
            pool = np.arange(len(self.base))
        q = feat[:6] / self._std
        dist = np.linalg.norm((self._norm[pool] - q) * self._TIMING_MASK, axis=1)
        r, g = self.timing[pool[int(np.argmin(dist))]]
        return float(r), float(g)


TIMING_MAX_SHIFT = 0.08  # cap on the agogic onset shift (seconds): micro rubato that leaves the rhythm intact


def apply_timing(notes, behavior_model, strength=1.0):
    """Piano-roll note table -> new table with retrieved timing behavior (the input is not modified).

    Each note finds its nearest library note using the trajectory-retrieval features and takes two values from it.
    The articulation ratio shortens the sounding duration; the resulting gap inside the IOI becomes a staccato attack
    under the 80 ms rule in _phrases. The agogic ratio shifts the onset slightly (clamped to ±80 ms).
    strength=0 returns the input unchanged; 1 applies the library's timing in full.
    Also returns the input unchanged when behavior_model has no predict_timing (e.g. the distilled model).
    """
    if not notes or strength <= 0 or not hasattr(behavior_model, "predict_timing"):
        return notes
    seq = sorted(notes, key=lambda x: float(x["start"]))
    n = len(seq)
    out = []
    for i, nt in enumerate(seq):
        t0, ln = float(nt["start"]), float(nt["len"])
        ioi = (float(seq[i + 1]["start"]) - t0) if i < n - 1 else ln
        ioi = max(ioi, 0.05)
        prev_gap = (t0 - (float(seq[i - 1]["start"]) + float(seq[i - 1]["len"]))) if i > 0 else 1.0
        next_gap = (float(seq[i + 1]["start"]) - (t0 + ln)) if i < n - 1 else 1.0
        a = nt.get("art", 0)
        art_i = int(a) if isinstance(a, (int, float)) else ART_MAP.get(str(a), 0)
        feat = np.array(
            [
                float(nt["midi"]),
                ln,
                max(prev_gap, 0.0),
                max(next_gap, 0.0),
                1.0 if (i == 0 or prev_gap > 0.5) else 0.0,
                1.0 if (i == n - 1 or next_gap > 0.5) else 0.0,
                float(art_i),
            ],
            np.float32,
        )
        r, g = behavior_model.predict_timing(feat)
        shift = float(np.clip((g - 1.0) * ioi, -TIMING_MAX_SHIFT, TIMING_MAX_SHIFT)) * strength
        cur_ratio = min(ln / ioi, 1.0)
        mix = cur_ratio + (r - cur_ratio) * strength
        new_len = float(np.clip(ioi * mix, 0.06, ioi))
        nt2 = dict(nt)
        nt2["start"] = max(0.0, t0 + shift)
        nt2["len"] = new_len
        connected = nt.get("legato") is True or a == "legato"
        if i and connected and prev_gap <= 0.000100001 and t0 > float(seq[i - 1]["start"]):
            # Timing retrieval may shorten the source note. Keep an explicitly
            # connected boundary intact on the adjusted timeline.
            source = out[-1]
            spacing = t0 - float(seq[i - 1]["start"])
            nt2["start"] = max(nt2["start"], source["start"] + min(0.05, spacing))
            source["len"] = nt2["start"] - source["start"]
        out.append(nt2)
    return out


def _load_meta(d):
    """meta in the npz (json string) -> list; None if absent."""
    if "meta" not in getattr(d, "files", []):
        return None
    try:
        import json

        return json.loads(str(d["meta"]))
    except Exception:
        return None


def _fade_release(y, n_frames, hop):
    """Shape the last n_frames of y (the held release) in place: fade by 60 dB, never louder than the phrase end.

    The held control frame sits far below the loudness range the decoders were trained on, and some of them (glass)
    answer it with a level a few dB above the bow-release ramp. Each release frame is first capped at the RMS of the
    three frames before the release, then the 60 dB fade is applied.
    """
    n = n_frames * hop
    if n <= 0 or len(y) < n + 3 * hop:
        return
    tail = y[-n:]
    ref = np.sqrt(np.mean(y[-n - 3 * hop : -n] ** 2)) + 1e-12
    rms = np.sqrt(np.mean(tail.reshape(n_frames, hop) ** 2, axis=1)) + 1e-12
    cap = np.minimum(1.0, ref / rms)
    centres = (np.arange(n_frames) + 0.5) * hop
    tail *= np.interp(np.arange(n), centres, cap) * 10.0 ** (-3.0 * np.linspace(0.0, 1.0, n))


class _Voice:
    """A single instrument: trajectory library NN + DDSP model + envelope strategy."""

    def __init__(self, spec, device):
        import torch

        from neural.ddsp import DDSP

        d = np.load(str(spec["traj"]))
        self.nn = ConditionedNN(d["features"], d["trajectories"], meta=_load_meta(d))
        self.envelope = spec["envelope"]
        self.model = DDSP(dropout=0.0).to(device)
        self.model.load_state_dict(
            torch.load(str(spec["ckpt"]), map_location=device, weights_only=True)
        )
        self.model.eval()


class NeuralTake:
    """Loads instruments on demand (about 1 s each the first time); render() reuses them. CPU is enough (about 80x real time)."""

    def __init__(self, device=None, ui_timbres=False):
        import threading

        import torch

        from neural.ddsp import SR

        self.sr = SR
        self.ui_timbres = bool(ui_timbres)  # the desktop app turns this on (see UI_TIMBRE_CKPT, UI_FIXED_PITCH_BEHAVIORS)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._voices = {}
        self._custom_nns = {}
        self._style_lock = threading.Lock()

    def voice(self, instrument="violin"):
        if str(instrument).startswith("ddsp:"):
            key = str(instrument)
            spec = _user_ddsp_spec(key[5:])
            mt = spec["ckpt"].stat().st_mtime  # reload the weights when a timbre of the same name is rebaked
            if key not in self._voices or self._voices[key]._mtime != mt:
                v = _Voice(spec, self.device)
                v._mtime = mt
                self._voices[key] = v
            return self._voices[key]
        if instrument not in INSTRUMENTS:
            instrument = "violin"
        ckpt = timbre_ckpt(instrument, self.ui_timbres)
        v = self._voices.get(instrument)
        if v is None or getattr(v, "_ckpt", ckpt) != ckpt:
            v = _Voice(dict(INSTRUMENTS[instrument], ckpt=ckpt), self.device)
            v._ckpt = ckpt
            self._voices[instrument] = v
        if self.ui_timbres and not getattr(v, "_vib_pool_done", False):
            # desktop app: a vibrato label retrieves only notes that do vibrate (evaluation keeps the full pool)
            v._vib_pool_done = True
            if hasattr(v.nn, "drop_weak_vibrato"):
                v.nn.drop_weak_vibrato()
            # ... and an unmarked note is played the way the library's player would play it. A fixed-pitch source
            # (glass) stays plain: its labeled notes are not vibrato.
            if hasattr(v.nn, "enable_auto_vibrato") and instrument not in UI_FIXED_PITCH_BEHAVIORS:
                v.nn.enable_auto_vibrato()
        return v

    def _custom_nn(self, name):
        """Load a behavior-only source (BEHAVIOR_ONLY) or a user library (user_styles) -> ConditionedNN."""
        with self._style_lock:
            return self._custom_nn_unlocked(name)

    def _custom_nn_unlocked(self, name):
        if name not in self._custom_nns:
            if name in DISTILLED_BEHAVIORS:
                p = DISTILLED_BEHAVIORS[name]
                if not p.exists():
                    return None
                from neural.behavior_distill import DistilledBehavior

                self._custom_nns[name] = DistilledBehavior(p, device="cpu", residual_strength=1.5)
                return self._custom_nns[name]
            elif name in BEHAVIOR_ONLY:
                p = BEHAVIOR_ONLY[name]["traj"]
            else:
                p = USER_STYLES_DIR / f"{name}.npz"
            if not p.exists():
                return None
            from neural.expression import Reference

            with np.load(str(p)) as d:
                meta = _load_meta(d)
                model = ConditionedNN(d["features"], d["trajectories"], meta=meta)
                model.reference = Reference.load(d, meta)
            self._custom_nns[name] = model
            if self.ui_timbres:  # desktop app: a user library decides for unmarked notes like the built-in ones
                self._custom_nns[name].enable_auto_vibrato()
        return self._custom_nns[name]

    def resolve_behavior(self, behavior, timbre_voice=None, instrument_name=None):
        """Behavior source -> (behavior model, envelope strategy). Shared by render and the desktop live behavior mode.

        behavior: an object with .predict is used directly. None, "" or the timbre's own name gives the timbre's trajectory
        library (ValueError when there is no timbre voice, e.g. a captured spectral timbre). A built-in instrument name gives
        its library. Anything else is looked up in user_styles and the distilled models, then falls back to the timbre's
        own library; ValueError when nothing matches.
        """
        if hasattr(behavior, "predict"):
            return behavior, "sustain"
        if behavior in (None, "") or behavior == instrument_name:
            if timbre_voice is None:
                raise ValueError("a captured spectral timbre needs an explicit behavior library")
            return timbre_voice.nn, timbre_voice.envelope
        if behavior in INSTRUMENTS:
            v = self.voice(behavior)
            return v.nn, v.envelope
        custom = self._custom_nn(behavior)
        if custom is not None:
            return custom, "sustain"
        if timbre_voice is None:
            raise ValueError(f"unknown behavior library {behavior!r}")
        return timbre_voice.nn, timbre_voice.envelope

    def list_behavior_sources(self):
        """List the available behavior sources: built-in instruments, behavior-only sources, distilled models and user libraries."""
        sources = []
        for k in INSTRUMENTS:
            sources.append(
                {
                    "name": k,
                    "builtin": True,
                    "notes": int(np.load(str(INSTRUMENTS[k]["traj"]))["features"].shape[0])
                    if INSTRUMENTS[k]["traj"].exists()
                    else 0,
                }
            )
        for k, spec in BEHAVIOR_ONLY.items():
            if spec["traj"].exists():
                sources.append(
                    {
                        "name": k,
                        "builtin": True,
                        "notes": int(np.load(str(spec["traj"]))["features"].shape[0]),
                    }
                )
        for k, path in DISTILLED_BEHAVIORS.items():
            if path.exists():
                import torch

                ck = torch.load(str(path), map_location="cpu", weights_only=True)
                n = int(ck["prototype_features"].shape[0])
                sources.append({"name": k, "builtin": True, "model": True, "notes": n})
        USER_STYLES_DIR.mkdir(parents=True, exist_ok=True)
        for f in sorted(USER_STYLES_DIR.glob("*.npz")):
            try:
                d = np.load(str(f))
                n = int(d["features"].shape[0])
            except Exception:
                n = 0
            sources.append({"name": f.stem, "builtin": False, "notes": n})
        return sources

    def import_style(self, npz_path, *, unique=False):
        """Copy a style.npz (from tools/extract_style.py) into user_styles and return its name."""
        p = Path(npz_path)
        if not p.exists():
            raise FileNotFoundError(npz_path)
        USER_STYLES_DIR.mkdir(parents=True, exist_ok=True)
        dst = USER_STYLES_DIR / p.name
        with self._style_lock:
            import shutil

            if unique:
                reserved = set(INSTRUMENTS) | set(BEHAVIOR_ONLY) | set(DISTILLED_BEHAVIORS)
                index = 1
                while dst.exists() or dst.stem in reserved:
                    index += 1
                    dst = USER_STYLES_DIR / f"{p.stem}-{index}.npz"
                with p.open("rb") as source, dst.open("xb") as out:
                    shutil.copyfileobj(source, out)
            elif dst != p:
                shutil.copy2(str(p), str(dst))
            name = dst.stem
            self._custom_nns.pop(name, None)
        return name

    def delete_style(self, name):
        """Delete a user behavior library. The name must resolve inside USER_STYLES_DIR (blocks ../ escapes)."""
        nm = str(name or "")
        if not nm or "/" in nm or "\\" in nm or nm in (".", ".."):
            return
        p = (USER_STYLES_DIR / f"{nm}.npz").resolve()
        if p.parent != USER_STYLES_DIR.resolve():
            return
        if p.exists():
            p.unlink()
        with self._style_lock:
            self._custom_nns.pop(name, None)

    # ---- piano-roll notes -> list of phrases ----
    @staticmethod
    def _phrases(notes, *, expressive=False, reference=None):
        seq = sorted(notes, key=lambda x: float(x["start"]))
        phrases, cur = [], []
        for index, nt in enumerate(seq):
            t0, ln = float(nt["start"]), float(nt["len"])
            if cur:
                prev_end = cur[-1]["t0"] + cur[-1]["dur"]
                gap = t0 - prev_end
                if reference is not None:
                    # A measured pause is part of the continuous performance. Only
                    # split when the score introduces a longer, independent rest.
                    prior = reference.notes[index - 1]
                    source_gap = reference.notes[index]["t_on"] - prior["t_on"] - prior["dur"]
                    gap = max(0.0, gap - max(source_gap, 0.0))
                if gap > PHRASE_GAP:
                    phrases.append(cur)
                    cur = []
                else:
                    cur[-1]["dur"] = max(0.05, t0 - cur[-1]["t0"])  # monophonic: truncate at the next note's start
                    if expressive:
                        cur[-1]["dur"] = t0 - cur[-1]["t0"]
            cur.append(
                {
                    "t0": t0,
                    "dur": max(0.05, ln),
                    "midi": int(nt["midi"]),
                    "vel": int(nt.get("vel", 100)),
                    "art": ART_MAP.get(str(nt.get("art", "")), 0),
                    "legato": nt.get("legato") is True or str(nt.get("art", "")) == "legato",
                    "straight": str(nt.get("art", "")) == "straight",  # plain, and not left to the library (desktop app)
                }
            )
            if expressive:
                cur[-1].update(index=index, length=ln, dur=ln)
        if cur:
            phrases.append(cur)
        return phrases

    @staticmethod
    def _monophonize(notes):
        """Keep only the highest note of chords at one onset (common in DAW regions and drawn piano rolls); the engine is monophonic."""
        from analysis.midi_dialect import ImportReport, _monophonize

        events = [
            (
                float(n["start"]),
                float(n["len"]),
                int(n["midi"]),
                n,
                None,
            )
            for n in notes
        ]
        mono = _monophonize(events, ImportReport())
        out = []
        for onset, dur, _midi, src, _x in mono:
            nt = dict(src)
            nt["start"], nt["len"] = onset, dur
            out.append(nt)
        return out

    def render(
        self,
        notes,
        instrument="violin",
        behavior=None,
        traj_gain=1.0,
        noise_gain=0.6,
        noise_gate_db=-1.0,
        vibrato_source="retrieval",
        randomness=0.3,
        timing=0.0,
        continuity=0.0,
        contiguity=0.0,
        motion=1.0,
        postfx=None,
        tail_s=0.5,
        grid_lock=False,
        preserve_vibrato_rate=False,
        target_lufs=None,
        legato_dip=None,
        release_s=0.0,
        noise_lowcut=0.0,
        hires=False,
        hires_extra_db=-6.0,
        hires_match=True,
        performance="classic",
        dynamics="blend",
        motion_weights=None,
    ):
        """[{midi,start,len,vel,art}] -> (float32 audio, sr). Empty input returns 0.1 s of silence.

        target_lufs: level the result to this integrated loudness with the peak capped at 0.9 (neural/loudness.py).
        None (default) normalizes the peak to 0.9.
        performance: classic keeps the original renderer. phrase uses a sequence search;
            reference aligns a newly captured continuous performance to equal-count notes.
        dynamics: midi, source or blend controls the origin of relative accents.
        legato_dip: loudness notch (z units) at a note change into a note marked legato (art "legato" or legato=True).
                    None (default) leaves every note change on the rule, which dips all of them alike (about 1.3 z).
                    0.5 gives a 3 to 4 dB dip on the built-in decoders, the 10th percentile of the dips measured in
                    the URMP violin library. Needs grid_lock; without it the value is ignored.
        hires: DDSP timbres only. False (default) is the paper behavior at 16 kHz. True resynthesizes each phrase at
                    48 kHz from the decoder's outputs and extends harmonics and noise above 8 kHz (neural/hires.py).
        hires_extra_db: roll-off in dB per octave added above 8 kHz to the fitted slope (0 = slope only).
        hires_match: with hires, apply the measured high-band EQ toward the instrument's real recordings when
                    neural/hires_eq.json has an entry for it (tools/measure_hf_envelope.py).
        noise_lowcut: DDSP timbres only. 0 (default) is the paper behavior. A ratio r > 0 removes the model's noise below
                    r times the played pitch (see UI_NOISE_LOWCUT).
        release_s: DDSP timbres only. Hold the last control frame for this long after each phrase and fade it out by
                    60 dB, so a phrase ends with a short release, not a cut. 0 (default) is the paper behavior.
                    Spectral timbres already release inside render_control.

        instrument: timbre (which DDSP model sounds).
        behavior:   which trajectory library supplies micro-dynamics and the envelope; defaults to instrument.
                    Cross-instrument transfer sets the two apart, e.g. behavior="guitar", instrument="violin"
                    plays the violin timbre with guitar behavior. Also accepts an object with .predict
                    (the server's captured library).
        traj_gain:  trajectory strength (1.0 = unchanged; larger values exaggerate micro-dynamics and intonation deviations).
        noise_gain / noise_gate_db: DDSP noise-branch level and loudness gate (suppresses the noise floor).
        vibrato_source: "retrieval" (default) / "model" (pitch vibrato from the learned vibrato model).
        preserve_vibrato_rate: retime complete retrieved vibrato cycles. False (default) keeps normalized-time
                    interpolation for eval scripts; the UI turns it on through UI_RENDER_DEFAULTS.
        randomness: vibrato randomness, 0 to 1 (only with vibrato_source="model").
        timing: 0 (default, off) or a strength up to 1: apply expressive timing retrieved from the behavior source
                to the note table before rendering (articulation shortening and agogic onset shifts).
        continuity: concat_lambda for concatenation-cost reranking (0 = off).
        contiguity: contiguous-retrieval bonus (0 = off): prefer the note that follows the previous pick in its source phrase.
        motion: how strongly spectral timbres follow the library's 3rd/4th dims (brightness and breath motion), 0 = off; ignored by DDSP.
        postfx: {"brightness": 0 to 1, "reverb": 0 to 1} post-processing (see neural/postfx.py).
        tail_s: tail kept after the last note. The web client passes 0.05 when writing back to the DAW so the clip length matches.
        grid_lock: if True, note changes inside a phrase fall on the score grid (see control_from_behavior). False is the
                   paper behavior, where each note starts 20 ms early and the offset accumulates.
        """
        import torch

        from neural.ddsp import HOP
        from neural.perform import control_from_behavior
        from neural.postfx import apply_reverb, apply_tilt

        if not notes:
            return np.zeros(int(0.1 * self.sr), np.float32), self.sr
        notes = self._monophonize(notes)
        beh_name = behavior if isinstance(behavior, str) and behavior else (instrument if isinstance(instrument, str) else None)
        if self.ui_timbres and beh_name in UI_FIXED_PITCH_BEHAVIORS:
            notes = [dict(n, art="plain") if str(n.get("art", "")) == "vibrato" else n for n in notes]
        # Timbre decoder: a built-in name uses DDSP. An object with render_control (runtime.engine.Engine, a captured
        # spectral timbre) uses additive synthesis through the same (f0, loudness) interface. Both share the behavior logic below.
        l0 = hasattr(instrument, "render_control")
        v_timbre = None if l0 else self.voice(instrument)
        sr = int(instrument.sr) if l0 else self.sr
        native = None if l0 else getattr(v_timbre.model, "harm", None)
        if native is not None and int(native.sr) != self.sr:
            # a model trained at its own rate (tools/train_ddsp_variant.py --sr): render at that rate, no extension
            sr, hires = int(native.sr), False
        hires = bool(hires) and not l0
        if hires:
            from neural.hires import SR_HI

            sr = SR_HI
        hop_out = HOP * sr // self.sr

        behav_nn, behav_envelope = self.resolve_behavior(
            behavior, timbre_voice=v_timbre, instrument_name=None if l0 else instrument
        )

        if performance not in ("classic", "phrase", "reference") or dynamics not in ("midi", "source", "blend"):
            raise ValueError("Unknown performance or dynamics mode")
        expressive = performance != "classic"
        reference = performance == "reference"
        if motion_weights is not None and (not expressive or l0 or hires):
            raise ValueError("Motion weights require Phrase or Reference with a native DDSP timbre.")
        if expressive:
            from neural.expression import SelectedRows, get_reference, reference_controls, select_rows, shape_controls

            grid_lock = True
            if reference:
                ref = get_reference(behav_nn)
                if len(notes) != len(ref.notes):
                    raise ValueError(f"Reference needs {len(ref.notes)} notes, got {len(notes)}. Use Load notes.")
        elif timing and timing > 0:
            notes = apply_timing(notes, behav_nn, strength=float(timing))

        vib_pred = None
        inst_idx = VIBRATO_INST_IDX.get(instrument, 0)
        if not reference and vibrato_source == "model":
            vib_pred = self._get_vibrato_predictor()

        rendered = []
        for ph in self._phrases(notes, expressive=expressive, reference=ref if reference else None):
            if expressive and any(p["dur"] < 0.016 for p in ph):
                raise ValueError("Phrase and Reference need notes at least 16 ms long.")
            rows = select_rows(behav_nn, ph) if performance == "phrase" else None
            score = [{"midi": p["midi"], "dur": p["dur"], "art": p["art"], "straight": p.get("straight", False)} for p in ph]
            conn = None
            if not expressive and legato_dip is not None and grid_lock and any(p.get("legato") for p in ph[1:]):
                conn = [float(legato_dip) if p.get("legato") else float("nan") for p in ph[1:]]
            if reference:
                ctl = reference_controls(ref, ph, traj_gain)
            else:
                ctl = control_from_behavior(
                    score,
                    SelectedRows(behav_nn, rows) if expressive else behav_nn,
                    pitch_glide=False,
                    envelope=behav_envelope,
                    traj_gain=traj_gain,
                    vibrato_source=vibrato_source,
                    vibrato_predictor=vib_pred,
                    instrument_idx=inst_idx,
                    randomness=randomness,
                    concat_lambda=float(continuity),
                    contiguity=float(contiguity),
                    extra_dims=l0 or expressive,
                    inner_rule=not expressive,
                    energy_gain=1.0 if expressive else 0.5,
                    grid_lock=bool(grid_lock),
                    preserve_vibrato_rate=bool(preserve_vibrato_rate),
                    connection=conn,
                    attack_s=UI_BEHAVIOR_ATTACK_S.get(beh_name) if self.ui_timbres else None,
                    sustain_anchor=self.ui_timbres,  # desktop app: the held part of every note is in tune
                )
            if expressive:
                ctl, gain_db = shape_controls(ctl, ph, behav_nn, rows, dynamics, reference)
            f0, loud = ctl[0], ctl[1]
            rel = 0 if l0 else int(round(float(release_s) * self.sr / HOP))
            if rel > 0:
                f0 = torch.cat([f0, f0[:, -1:].expand(-1, rel, -1)], dim=1)
                loud = torch.cat([loud, loud[:, -1:].expand(-1, rel, -1)], dim=1)
            if l0:
                # note starts within the phrase in control-stream time: cumulative durations, minus the crossfade
                # overlap unless grid_lock
                cf_s = 0.0 if grid_lock else 0.02
                ons, acc = [], 0.0
                for k, p in enumerate(ph):
                    ons.append(max(0.0, acc - k * cf_s))
                    acc += p["dur"]
                # 0.1 s tail (80 ms release) fits in a phrase gap of at least 80 ms
                y = instrument.render_control(
                    f0.numpy()[0, :, 0],
                    loud.numpy()[0, :, 0],
                    onsets_s=ons,
                    tail_s=0.1,
                    bright=ctl[2],
                    noise=ctl[3],
                    motion=float(motion),
                )
            else:
                kw = dict(
                    noise_gain=noise_gain,
                    noise_gate_db=noise_gate_db,
                    noise_lowcut=float(noise_lowcut) or None,
                    harm_max=ui_harm_max(instrument, self.sr) if self.ui_timbres else None,
                )
                if motion_weights is not None:
                    from neural.expression import motion_features

                    bright, noise = [torch.Tensor(np.pad(x, (0, rel)))[None, :, None] for x in ctl[2:]]
                    features = motion_features(loud, bright, noise)
                    kw["input_delta"] = (features @ motion_weights.T).to(self.device)
                with torch.no_grad():
                    if hires:
                        from neural.hires import synth_hires

                        yt = synth_hires(
                            v_timbre.model, f0.to(self.device), loud.to(self.device), extra_db=hires_extra_db, **kw
                        )
                    else:
                        yt = v_timbre.model(f0.to(self.device), loud.to(self.device), **kw)
                    y = yt.cpu().numpy()[0]
            if expressive:
                envelope = np.interp(np.arange(len(y)) / sr, np.arange(len(gain_db)) * HOP / self.sr, gain_db)
                y = y.astype(np.float64) * 10 ** (envelope / 20)
            else:
                y = y.astype(np.float64) * min(1.0, np.mean([p["vel"] for p in ph]) / 110.0)
            if rel > 0:
                _fade_release(y, rel, hop_out)
            fade = max(1, int(EDGE_FADE_S * sr))
            y[:fade] *= np.linspace(0, 1, fade)
            y[-fade:] *= np.linspace(1, 0, fade)
            rendered.append((ph[0]["t0"], y))

        end = max(t0 + len(y) / sr for t0, y in rendered) + float(tail_s)
        out = np.zeros(int(np.ceil(end * sr)), np.float64)
        for t0, y in rendered:
            i0 = int(round(t0 * sr))
            out[i0 : i0 + len(y)] += y

        if hires and hires_match and isinstance(instrument, str):
            from neural.hires import hf_match

            out = hf_match(out, sr, instrument)
        fx = postfx or {}
        out = apply_tilt(out, sr, fx.get("brightness", 0.5))
        out = apply_reverb(out, sr, fx.get("reverb", 0.0))
        if target_lufs is not None:
            from neural.loudness import level

            return level(out, sr, float(target_lufs)), sr
        peak = np.max(np.abs(out)) + 1e-9
        return (out / peak * 0.9).astype(np.float32), sr

    def _get_vibrato_predictor(self):
        if not hasattr(self, "_vib_pred"):
            from neural.vibrato_model import VibratoPredictor

            ckpt = CKPT_DIR / "vibrato_model.pt"
            self._vib_pred = VibratoPredictor(ckpt, device="cpu")
        return self._vib_pred


_instance = None


def get_neural_take():
    """Process-wide singleton (created lazily by the bridge)."""
    global _instance
    if _instance is None:
        _instance = NeuralTake()
    return _instance
