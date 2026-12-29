"""Keep the two independent products of one capture associated across library edits."""

import hashlib
import os
import tempfile
import threading
import uuid
from pathlib import Path

from snapshot import save_snapshot

# Covers name allocation and the short publication step, never analysis or playback.
library_lock = threading.RLock()


def behavior_for(meta, stem):
    """Legacy captures used the tone filename. New links also verify file identity."""
    from neural.neural_take import USER_STYLES_DIR

    name = meta.get("captured_behavior", stem)
    if not name or Path(name).name != name:
        return ""
    style = USER_STYLES_DIR / f"{name}.npz"
    if not style.is_file():
        return ""
    expected = meta.get("behavior_sha256")
    if expected and hashlib.sha256(style.read_bytes()).hexdigest() != expected:
        return ""
    return name


def publish(path, snap, *, new):
    with tempfile.TemporaryDirectory(dir=path.parent) as stage:
        ready = save_snapshot(Path(stage) / "tone.npz", snap)
        if new:
            os.link(ready, path)
        else:
            ready.replace(path)


def save_capture(bridge, name, train=False, base=None, match=False):
    from neural.neural_take import (
        BEHAVIOR_ONLY,
        DISTILLED_BEHAVIORS,
        INSTRUMENTS,
        USER_STYLES_DIR,
        USER_DDSP_DIR,
    )
    from ui.bridge import USER_TONES

    source = getattr(bridge, "_capture_source", None)
    if source is None:
        return {"ok": False, "msg": "Capture a recording before saving."}
    if match:
        from neural.neural_take import available_instruments
        if match == "native" and len(source[2]) < 8*source[3]:
            return {"ok":False,"msg":"Native DDSP needs at least 8 seconds. Use Save Both for a short capture."}
        base = base or "violin"
        choices = available_instruments()
        auto = match == "native" and base == "auto"
        if train or not choices or (not auto and base not in choices):
            return {"ok": False, "msg": "Match needs the selected local research model and trajectories. Choose Save Both for an instant pair."}
    snap, centroid, audio, rate = source
    stem = bridge._safe_name(name).lstrip("_") or "Capture"
    with library_lock:
        USER_TONES.mkdir(parents=True, exist_ok=True)
        taken = set(INSTRUMENTS) | set(BEHAVIOR_ONLY) | set(DISTILLED_BEHAVIORS)
        taken.update(p.stem for d in (USER_TONES, USER_STYLES_DIR) for p in d.glob("*.npz"))
        taken.update(p.stem for ext in ("*.pt", "*.json", "*.npz") for p in USER_DDSP_DIR.glob(ext))
        jobs = vars(bridge).setdefault("_capture_jobs", {})
        taken.update(j["name"] for j in jobs.values() if j["state"] == "extracting")
        taken = {n.casefold() for n in taken}
        safe, i = stem, 1
        while safe.casefold() in taken:
            i += 1
            safe = f"{stem}-{i}"
        # Publish the playable snapshot first. An empty link prevents a legacy
        # filename match while the new behavior is still being extracted.
        token = uuid.uuid4().hex
        meta = dict(snap.get("meta") or {})
        meta.update(disp=safe, centroid=centroid, capture_id=token, captured_behavior="")
        saved = dict(snap, meta=meta)
        path = USER_TONES / f"{safe}.npz"
        publish(path, saved, new=True)
        job = {"id": token, "name": safe, "state": "extracting", "result": None}
        bridge._beh_job = jobs[token] = job

    def extract():
        import soundfile as sf

        try:
            with tempfile.TemporaryDirectory(prefix="quill_pair_") as stage:
                wav = Path(stage) / f"{safe}.wav"
                sf.write(wav, audio, rate)
                # The importer's exclusive-create mode also protects concurrent + Style imports.
                # Keep the optional relative pitch track for both types of expressive asset.
                options = {"hybrid": True} if match in ("hybrid", "native") else {}
                result = bridge.import_style_from_wav(wav, min_notes=1, **options)
            if result["ok"]:
                from snapshot import load_snapshot

                style = USER_STYLES_DIR / (result["name"] + ".npz")
                digest = hashlib.sha256(style.read_bytes()).hexdigest()
                with library_lock:
                    # The token identifies this take even if a filename gets reused.
                    # The digest identifies the exact library we are linking to it.
                    if load_snapshot(path)["meta"].get("capture_id") != token:
                        raise RuntimeError("Capture changed during extraction")
                    meta.update(captured_behavior=result["name"], behavior_sha256=digest)
                    publish(path, saved, new=False)
                if match:
                    try:
                        args = (base, safe, audio, rate, style, digest, path, token)
                        if match == "native":
                            from desktop.native_capture import save_native
                            job["phase"] = "training"
                            result["match"] = save_native(*args)
                        else:
                            from desktop.match import save_match
                            result["match"] = save_match(*args, hybrid=match == "hybrid")
                    except Exception as exc:
                        result["match"] = {"ok": False, "msg": str(exc)[:160]}
        except Exception as exc:
            result = {"ok": False, "msg": str(exc)[:150]}
        with library_lock:
            job.pop("phase", None)
            job.update(result=result, state="done")

    threading.Thread(target=extract, daemon=False, name="behavior-extract").start()
    result = {"ok": True, "name": safe, "disp": safe, "behavior": {"state": "extracting", "id": token}}
    if train:
        # Freeze the very same input as behavior extraction. The preview
        # and last-take files can already refer to a subsequent capture.
        try:
            result["training"] = bridge.bake_ddsp(safe, base, recording=(audio, rate, token))
        except Exception as exc:
            result["training"] = {"ok": False, "msg": str(exc)[:140]}
    return result


def editing_error(bridge, name):
    for job in getattr(bridge, "_capture_jobs", {}).values():
        if job["name"] == name and job["state"] == "extracting":
            return {"ok": False, "msg": "Wait for this recording to finish processing."}
    return None
