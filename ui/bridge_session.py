"""Persist the editable roll and controls as one versioned session.

The page debounces edits and flushes on close. Only a missing file means first
launch. Preserve invalid JSON before allowing a fresh session. Block saves if
the file cannot be read, backed up or interpreted by this version.
"""

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

SESSION_VERSION = 1

# Only these controls belong in session["params"]. Their values use the
# normalized dial position, independent of the units displayed by Studio.
_KNOBS = ("brightness", "noise", "vibdepth", "vibrate", "master", "artint", "strum", "gsens", "pick")


_MODEL_CONTROLS = (
    "capturedResonance", "phraseDetail", "gestureColour", "registerShape",
    "dynamicTone", "acousticTone", "spanTone", "continuousTone", "contrastTone",
)


def _unit(v):
    try:
        f = float(v)
    except (TypeError, ValueError, OverflowError):
        return None
    return min(1.0, max(0.0, f)) if f == f else None


def _clean_params(d):
    if not isinstance(d, dict):
        return None
    out = {}
    for k in _KNOBS:
        if k in d:
            v = _unit(d[k])
            if v is not None:
                out[k] = v
    return out or None


def _clean_adsr(d):
    if not isinstance(d, dict):
        return None
    out = {}
    for k in ("a", "d", "s", "r"):
        v = _unit(d.get(k))
        if v is None:
            return None
        out[k] = v
    return out


def _clean_notes(lst):
    if not isinstance(lst, list):
        return None
    out = []
    # Keep all valid notes in edit order. Skip malformed entries without truncating the roll.
    for n in lst:
        if not isinstance(n, dict):
            continue
        try:
            midi = int(n["midi"])
            start = float(n["start"])
            ln = float(n["len"])
            vel = int(n.get("vel", 100))
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        if not (0 <= midi <= 127) or not math.isfinite(start + ln) or start < 0 or ln <= 0:
            continue
        art = str(n.get("art", "pluck"))[:16]
        out.append({"midi": midi, "start": round(start, 4), "len": round(ln, 4), "vel": min(127, max(1, vel)), "art": art})
        if n.get("legato") is True and art == "vibrato":
            out[-1]["legato"] = True
    return out


def _clean_piano(d):
    if not isinstance(d, dict):
        return None
    out = {}
    try:
        bpm = float(d.get("bpm", 120.0))
        out["bpm"] = min(240.0, max(40.0, bpm))
    except (TypeError, ValueError, OverflowError):
        out["bpm"] = 120.0
    out["notes"] = _clean_notes(d.get("notes")) or []
    out["neural"] = str(d.get("neural") or "")[:80]
    out["behavior"] = str(d.get("behavior") or "")[:80]
    if d.get("performance") in ("phrase", "reference"):
        out["performance"] = d["performance"]
    if d.get("dynamics") in ("midi", "source"):
        out["dynamics"] = d["dynamics"]
    tg = d.get("traj_gain", 1.0)
    try:
        out["traj_gain"] = min(2.0, max(0.3, float(tg)))
    except (TypeError, ValueError, OverflowError):
        out["traj_gain"] = 1.0
    out["vib_source"] = "model" if d.get("vib_source") == "model" else "retrieval"
    randomness = _unit(d.get("vib_random"))
    out["vib_random"] = 0.3 if randomness is None else randomness
    linked = d.get("original_id")
    if isinstance(linked, str) and len(linked) == 32 and all(c in "0123456789abcdef" for c in linked):
        out["original_id"] = linked
    token = d.get("recorded_id")
    if isinstance(token, str) and len(token) == 32 and all(c in "0123456789abcdef" for c in token):
        out["recorded_id"] = token
        out["use_original"] = d.get("use_original") is True
    for key in ("snap_recording", "live_timbre"):
        if isinstance(d.get(key), bool):
            out[key] = d[key]
    return out


def clean_session(raw):
    """Validate a session dict from disk or from the UI. Unknown keys are dropped."""
    if not isinstance(raw, dict):
        return {}
    out = {"version": SESSION_VERSION}
    from desktop.performance_options import performance_options

    out.update(performance_options(raw))
    controls = raw.get("model_options")
    if isinstance(controls, dict):
        valid = {key: controls[key] for key in _MODEL_CONTROLS if isinstance(controls.get(key), bool)}
        if controls.get("toneNoise") in ("balanced", "clean", "original"):
            valid["toneNoise"] = controls["toneNoise"]
        if valid:
            out["model_options"] = valid
    mix = raw.get("output")
    if isinstance(mix, dict):
        from ui.sound_controls import NEUTRAL
        safe = {k: _unit(mix.get(k)) for k in (*vars(NEUTRAL), "monitor")}
        out["output"] = {k: v for k, v in safe.items() if v is not None}
    p = _clean_params(raw.get("params"))
    if p:
        out["params"] = p
    a = _clean_adsr(raw.get("adsr"))
    if a:
        out["adsr"] = a
    if isinstance(raw.get("poly"), bool):
        out["poly"] = raw["poly"]
    lb = raw.get("live_behavior")
    if lb or lb == "":
        out["live_behavior"] = str(lb)[:80]
    tone = raw.get("tone")
    if tone:
        out["tone"] = str(tone)[:120]
    pair = raw.get("pair_timbre")
    if pair:
        out["pair_timbre"] = str(pair)[:120]
    try:
        tempo = float(raw.get("tempo", 120.0))
        out["tempo"] = min(240.0, max(40.0, tempo))
    except (TypeError, ValueError, OverflowError):
        pass
    pr = _clean_piano(raw.get("piano"))
    if pr:
        out["piano"] = pr
    return out


class BridgeSessionMixin:
    SESSION_PATH = None  # None: ROOT/assets/session.json; tests override

    def _session_path(self):
        if self.SESSION_PATH is not None:
            return Path(self.SESSION_PATH)
        from .bridge import ROOT

        return ROOT / "assets" / "session.json"

    # The bridge retains the dict-only load API for research callers. The
    # desktop adapter also reports why a session must stay read-only.
    session_error = ""

    @staticmethod
    def _stamp(path):
        try:
            st = path.stat()
        except FileNotFoundError:
            return None
        return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns

    def save_session(self, state):
        """Check for external edits before replacing the file. Concurrent processes can still race."""
        path = self._session_path()
        if not hasattr(self, "_session_stamp"):
            self.load_session()
        if self.session_error:
            return {"ok": False, "msg": self.session_error}

        tmp = None
        try:
            data = clean_session(state)
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(prefix=".session-", suffix=".json", dir=path.parent)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=1, allow_nan=False)
            # Check for external edits before replacing the file. Remember the
            # staged file's stamp so a later writer cannot be mistaken for us.
            stamp = self._stamp(Path(tmp))
            if self._stamp(path) != self._session_stamp:
                self.session_error = "Session changed on disk. Save your work separately and reopen Quill."
                return {"ok": False, "msg": self.session_error}
            os.replace(tmp, path)
            tmp = None
            self._session_stamp = stamp
        except (OSError, ValueError, TypeError) as exc:
            return {"ok": False, "msg": f"Cannot save session: {str(exc)[:60]}"}
        finally:
            if tmp is not None:
                Path(tmp).unlink(missing_ok=True)
        return {"ok": True, "path": str(path)}

    def load_session(self):
        """Read v1 and unversioned files. Never downgrade an unknown schema."""
        path = self._session_path()
        self.session_error = ""
        self._session_stamp = None
        try:
            self._session_stamp = self._stamp(path)
            if self._session_stamp is None:
                return {}
            content = path.read_bytes()
        except OSError:
            self.session_error = "Cannot read the session file. Check disk access before restarting."
            return {}
        try:
            raw = json.loads(content)
        except (ValueError, RecursionError):
            raw = None
        if not isinstance(raw, dict):
            # A partial backup from an earlier disk-full error is not a copy.
            name = path.name + ".bad-" + hashlib.sha256(content).hexdigest()[:12]
            backup = path.with_name(name)
            try:
                try:
                    with backup.open("xb") as stream:
                        stream.write(content)
                except FileExistsError:
                    if backup.read_bytes() != content:
                        self.session_error = "The existing recovery copy is incomplete."
            except OSError:
                self.session_error = "Cannot back up the damaged session."
            return {}

        version = raw.get("version", 0)
        if type(version) is str and version in ("0", str(SESSION_VERSION)):
            version = int(version)
        if type(version) is not int or version not in (0, SESSION_VERSION):
            self.session_error = "Unsupported session version. Reopen it with the version that saved it."
            return {}
        return clean_session(raw)
