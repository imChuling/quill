"""File transport only. The research importer and the bridge perform all processing."""

import os
import shutil
import tempfile
from pathlib import Path


def read_midi(path):
    from analysis.midi_dialect import ART_NAMES, import_midi

    try:
        score, report = import_midi(path, include_velocity=True)
    except IndexError as exc:
        raise ValueError("No playable melody found. Choose a MIDI file with pitched notes.") from exc
    notes = []
    for event in score:
        articulation = ART_NAMES[event["art"]]
        notes.append(
            {
                "midi": event["midi"],
                "vel": event["vel"],
                "start": event["onset"],
                "len": event["dur"],
                "art": "pluck" if articulation == "plain" else articulation,
            }
        )
    return {
        "notes": notes,
        "input": report.n_notes_in,
        "trimmed": report.n_overlaps_trimmed,
        "warnings": report.warnings,
    }


def export_new(bridge, notes, bpm, fmt, path, options):
    """Stage the render, then link it to a new path. The exclusive copy fallback is visible during copying."""
    target = Path(path)
    ext = ".mid" if fmt == "midi" else ".wav"
    if target.suffix.lower() != ext:
        target = Path(str(target) + ext)
    try:
        # Never replace any existing file, including an open DAW sample or a symlink.
        if os.path.lexists(target):
            raise FileExistsError
        with tempfile.TemporaryDirectory(dir=target.parent, prefix=".quill-") as stage:
            rendered = Path(stage) / ("take" + ext)
            result = bridge.export_take(notes, bpm, fmt, str(rendered), options)
            if not result.get("ok"):
                return result
            try:
                os.link(rendered, target)
            except FileExistsError:
                raise
            except OSError:
                # Volumes such as exFAT may not support hard links.
                with target.open("xb") as dst:
                    try:
                        with rendered.open("rb") as src:
                            shutil.copyfileobj(src, dst)
                    except BaseException:
                        target.unlink(missing_ok=True)
                        raise
        return {"ok": True, "path": str(target)}
    except FileExistsError:
        return {"ok": False, "msg": "That file already exists. Choose a new take name."}
    except OSError as exc:
        return {"ok": False, "msg": str(exc)}
