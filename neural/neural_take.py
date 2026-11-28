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

# behavior-only sources (trajectory library, no DDSP timbre): usable as behavior, not as instrument.
BEHAVIOR_ONLY: dict = {}

# The vibrato model's instrument one-hot follows the training order in tools/train_vibrato.py
# (violin=0, cello=1, guitar=2), not the order of INSTRUMENTS. Other timbres use the violin slot
# (also a sustained instrument).
VIBRATO_INST_IDX = {"violin": 0, "guitar": 2}


# Default performance parameters for the UI (desktop piano roll and web). They are not render() defaults so that eval
# scripts keep the λ=0 / timing=0 baseline. The same holds for grid_lock and preserve_vibrato_rate: off in eval
# (paper behavior), on in the UI.
UI_RENDER_DEFAULTS = {
    "timing": 0.5,
    "continuity": 1.0,
    "contiguity": 1.0,
    "motion": 1.0,
    "grid_lock": 1.0,
    "preserve_vibrato_rate": 1.0,
}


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

    def _pool_and_dist(self, feat):
        """Given a feature vector, return (pool indices, context distances)."""
        feat = np.asarray(feat, dtype=np.float32)
        if self.use_art:
            a = int(round(float(feat[6]))) if len(feat) >= 7 else 0
            pool = self._pools.get(a)
            if pool is None or len(pool) == 0:
                pool = np.arange(len(self.base))
        else:
            pool = np.arange(len(self.base))
        q = feat[:6] / self._std
        dist = np.linalg.norm(self._norm[pool] - q, axis=1)
        return pool, dist

    def _nearest(self, feat):
        pool, dist = self._pool_and_dist(feat)
        return int(pool[int(np.argmin(dist))])

    def _contig_key(self, idx):
        """(track, note_idx) for deciding "the next note in the same source phrase"; None without meta."""
        m = self.meta[idx] if self.meta and idx < len(self.meta) else None
        if not m:
            return None
        tr = m.get("track") or m.get("track_id") or m.get("src")
        ni = m.get("note_idx")
        return (str(tr), int(ni)) if tr is not None and ni is not None else None

    def predict(self, feat, prev_traj=None, concat_lambda=0.0, contiguity=0.0):
        """Retrieve one (4,48) trajectory.

        concat_lambda > 0: rerank the top 8 by concatenation cost against the previous note's endpoint. contiguity > 0: a candidate
        that directly follows the previous pick in its source (same track, note_idx+1) has its cost reduced by contiguity, so a
        phrase tends to come from one recorded phrase. The chosen library index is stored in self.last_idx.
        """
        return self.predict_with_duration(feat, prev_traj, concat_lambda, contiguity)[0]

    def predict_with_duration(self, feat, prev_traj=None, concat_lambda=0.0, contiguity=0.0):
        """Return the selected trajectory and its recorded duration from the same library row."""
        idx = self._select(feat, prev_traj, concat_lambda, contiguity)
        self.last_idx = idx
        return self.trajectories[idx], float(self.features[idx, 1])

    def _select(self, feat, prev_traj, concat_lambda, contiguity):
        last = getattr(self, "last_idx", None)
        if prev_traj is None or (concat_lambda <= 0 and contiguity <= 0):
            return self._nearest(feat)
        pool, dist = self._pool_and_dist(feat)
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

    def __init__(self, device=None):
        import threading

        import torch

        from neural.ddsp import SR

        self.sr = SR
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
        if instrument not in self._voices:
            self._voices[instrument] = _Voice(INSTRUMENTS[instrument], self.device)
        return self._voices[instrument]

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
            d = np.load(str(p))
            self._custom_nns[name] = ConditionedNN(
                d["features"], d["trajectories"], meta=_load_meta(d)
            )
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

    def import_style(self, npz_path):
        """Copy a style.npz (from tools/extract_style.py) into user_styles and return its name."""
        p = Path(npz_path)
        if not p.exists():
            raise FileNotFoundError(npz_path)
        USER_STYLES_DIR.mkdir(parents=True, exist_ok=True)
        dst = USER_STYLES_DIR / p.name
        if dst != p:
            import shutil

            shutil.copy2(str(p), str(dst))
        name = dst.stem
        with self._style_lock:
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
    def _phrases(notes):
        seq = sorted(notes, key=lambda x: float(x["start"]))
        phrases, cur = [], []
        for nt in seq:
            t0, ln = float(nt["start"]), float(nt["len"])
            if cur:
                prev_end = cur[-1]["t0"] + cur[-1]["dur"]
                if t0 - prev_end > PHRASE_GAP:
                    phrases.append(cur)
                    cur = []
                else:
                    cur[-1]["dur"] = max(0.05, t0 - cur[-1]["t0"])  # monophonic: truncate at the next note's start
            cur.append(
                {
                    "t0": t0,
                    "dur": max(0.05, ln),
                    "midi": int(nt["midi"]),
                    "vel": int(nt.get("vel", 100)),
                    "art": ART_MAP.get(str(nt.get("art", "")), 0),
                }
            )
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
    ):
        """[{midi,start,len,vel,art}] -> (float32 audio, sr). Empty input returns 0.1 s of silence.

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

        from neural.perform import control_from_behavior
        from neural.postfx import apply_reverb, apply_tilt

        if not notes:
            return np.zeros(int(0.1 * self.sr), np.float32), self.sr
        notes = self._monophonize(notes)
        # Timbre decoder: a built-in name uses DDSP. An object with render_control (runtime.engine.Engine, a captured
        # spectral timbre) uses additive synthesis through the same (f0, loudness) interface. Both share the behavior logic below.
        l0 = hasattr(instrument, "render_control")
        v_timbre = None if l0 else self.voice(instrument)
        sr = int(instrument.sr) if l0 else self.sr

        behav_nn, behav_envelope = self.resolve_behavior(
            behavior, timbre_voice=v_timbre, instrument_name=None if l0 else instrument
        )

        if timing and timing > 0:
            notes = apply_timing(notes, behav_nn, strength=float(timing))

        vib_pred = None
        inst_idx = VIBRATO_INST_IDX.get(instrument, 0)
        if vibrato_source == "model":
            vib_pred = self._get_vibrato_predictor()

        rendered = []
        for ph in self._phrases(notes):
            score = [{"midi": p["midi"], "dur": p["dur"], "art": p["art"]} for p in ph]
            ctl = control_from_behavior(
                score,
                behav_nn,
                pitch_glide=False,
                envelope=behav_envelope,
                traj_gain=traj_gain,
                vibrato_source=vibrato_source,
                vibrato_predictor=vib_pred,
                instrument_idx=inst_idx,
                randomness=randomness,
                concat_lambda=float(continuity),
                contiguity=float(contiguity),
                extra_dims=l0,
                grid_lock=bool(grid_lock),
                preserve_vibrato_rate=bool(preserve_vibrato_rate),
            )
            f0, loud = ctl[0], ctl[1]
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
                with torch.no_grad():
                    y = (
                        v_timbre.model(
                            f0.to(self.device),
                            loud.to(self.device),
                            noise_gain=noise_gain,
                            noise_gate_db=noise_gate_db,
                        )
                        .cpu()
                        .numpy()[0]
                    )
            y = y.astype(np.float64) * min(1.0, np.mean([p["vel"] for p in ph]) / 110.0)
            fade = max(1, int(EDGE_FADE_S * sr))
            y[:fade] *= np.linspace(0, 1, fade)
            y[-fade:] *= np.linspace(1, 0, fade)
            rendered.append((ph[0]["t0"], y))

        end = max(t0 + len(y) / sr for t0, y in rendered) + float(tail_s)
        out = np.zeros(int(np.ceil(end * sr)), np.float64)
        for t0, y in rendered:
            i0 = int(round(t0 * sr))
            out[i0 : i0 + len(y)] += y

        fx = postfx or {}
        out = apply_tilt(out, sr, fx.get("brightness", 0.5))
        out = apply_reverb(out, sr, fx.get("reverb", 0.0))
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
