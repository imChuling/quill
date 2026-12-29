"""Capture deterministic control and audio references from a chosen source tree.

Run in a separate process. No device, external MIDI port or user library is opened.
"""

import argparse
import hashlib
import json
import queue
import random
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import soundfile as sf


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(result):
    if not result["ok"]:
        raise RuntimeError(result)
    return result


def compare(reference, current):
    """Compare all decisions, trajectories and audio, including dtype and shape."""
    if (reference / "inputs.json").read_bytes() != (current / "inputs.json").read_bytes():
        raise ValueError("Different inputs or test protocol")
    files = sorted(p.name for p in reference.glob("*.npz"))
    if not files or files != sorted(p.name for p in current.glob("*.npz")):
        raise ValueError("Case list differs or is empty")
    count = 0
    for name in files:
        with (
            np.load(reference / name, allow_pickle=False) as a,
            np.load(current / name, allow_pickle=False) as b,
        ):
            if set(a.files) != set(b.files):
                raise ValueError(f"{name}: missing or unexpected channel")
            for k in a.files:
                x, y = a[k], b[k]
                if x.shape != y.shape or x.dtype != y.dtype or not np.array_equal(x, y):
                    raise ValueError(f"{name}: {k} changed ({x.shape} vs {y.shape})")
                count += 1
    print(f"Exact match: {len(files)} renders, {count} arrays")


def save(out, case, y, sr, data):
    if not len(y) or not np.isfinite(y).all() or np.std(y) < 1e-5:
        raise ValueError(f"{case}: silent or invalid audio")
    if not all(np.isfinite(x).all() for x in data.values()):
        raise ValueError(f"{case}: invalid control data")
    np.savez(out / f"{case}.npz", audio=y, sample_rate=sr, **data)
    sf.write(out / f"{case}.wav", y, sr, subtype="FLOAT")
    print(case, sr, len(y), len(data), flush=True)


def setup_trained(b, tone, behavior):
    session = b.load_session()
    for key in ("capture_response", "protect_timbre"):
        method = "timbre_protection" if key == "protect_timbre" else key
        check(getattr(b, "set_" + method)(session[key]))
    check(b.load_trained_timbre("ddsp:" + tone))
    check(b.set_expressive_keys(session["expressive_keys"]))
    check(b.set_follow_take(session["follow_take"]))
    check(b.set_live_behavior(behavior, wait=True))
    for key in [
        "learned_behavior",
        "phrase_memory",
        "player_response",
        "receiver_response",
        "articulation",
        "technique_mode",
        "portable_behavior",
        "held_actions",
        "resonant_actions",
        "motion_paths",
        "energy_motion",
        "action_choice",
        "sequence_motion",
        "response_control",
        "nonlinear_response",
        "modal_response",
        "support_response",
        "flow_response",
        "context_response",
        "breath_response",
        "target_response",
        "position_response",
        "structure_response",
        "technique81",
        "decision82",
        "profile83",
        "touch84",
        "phrase85",
        "trajectory86",
        "evidence87",
        "sequence88",
    ]:
        if key == "receiver_response":
            check(b.set_receiver_response(session[key], session["habits"]))
        else:
            check(getattr(b, "set_" + key)(session[key]))


def live(b, path, data):
    import mido

    from runtime.midi_in import MidiInput
    from ui import bridge

    midi = MidiInput()
    midi.queue = bridge._MidiRouter(b)
    events, rows, stamp, expected = [], [], 0.0, 0
    with patch.object(bridge, "time", SimpleNamespace(perf_counter=lambda: stamp)):
        for msg in mido.MidiFile(path):
            stamp += msg.time
            if msg.is_meta:
                continue
            if msg.type == "note_on" and msg.velocity:
                expected += 1
            midi._on_message(msg)
            midi.queue.flush()
            while True:
                try:
                    event = b._q.get_nowait()
                except queue.Empty:
                    break
                if event.kind in ("ctl", "ctl_legato"):
                    event.value.future.result(timeout=30)
                    if not event.value.complete:
                        raise RuntimeError("incomplete key")
                    rows.append(
                        (
                            stamp,
                            event.note,
                            int(b._live_player.row),
                            int(event.kind == "ctl_legato"),
                        )
                    )
                events.append((stamp, *event))
    if not expected or len(rows) != expected or midi.error_flag or midi.queue.error_flag or b._held:
        raise RuntimeError("MIDI routing failed")
    data["events"] = np.array(rows)
    audio = b.engine.render_offline(events, stamp + 1.25)
    if b.engine.error_flag or b.engine.trained or b._trained.error:
        raise RuntimeError("Incomplete live render")
    return audio, b.engine.sr


def record_controls(render, data, keys):
    def trace(pitch, velocity, ctl=None, gesture=None, **kwargs):
        if ctl is None:
            raise RuntimeError("Missing performance controls")
        prefix = str(len(keys))
        keys.append((pitch, velocity, ctl[2]))
        for i, channel in (
            (0, "hz"),
            (1, "level"),
            (3, "tilt"),
            (4, "noise"),
            (5, "loop"),
            (6, "release"),
        ):
            if i < len(ctl) and ctl[i] is not None:
                data[prefix + "_" + channel] = np.array(ctl[i], copy=True)
        return render(pitch, velocity, ctl, gesture, **kwargs)

    return trace


def trained(portfolio, out):
    from desktop.exchange import read_midi
    from ui.bridge import QuillBridge

    models = ("Bow92", "Wind92", "Glass92")
    for tone in models:
        for behavior in models:
            for mode in ("Haven", "Cove", "Technique"):
                case = f"{mode}-{tone}-{behavior}"
                path = portfolio / "Website/audio" / (mode + ".mid")
                seed()
                b = QuillBridge()
                setup_trained(b, tone, behavior)
                data = {}
                render = b._trained.render_key
                keys = []

                with patch.object(b._trained, "render_key", record_controls(render, data, keys)):
                    if mode == "Haven":
                        audio, sr = live(b, path, data)
                    else:
                        notes = probe() if mode == "Technique" else read_midi(path)["notes"]
                        audio, sr = b._render_neural(
                            notes, "ddsp:" + tone, {"behavior": behavior, "performance": "keys"}
                        )
                        if len(keys) != len(notes):
                            raise RuntimeError("Missing notes")
                data["keys"] = np.array(keys)
                save(out, case, audio, sr, data)


def probe():
    return [
        dict(midi=m, vel=v, start=t, len=d, art=a)
        for m, v, t, d, a in (
            (62, 58, 0.12, 0.34, "pluck"),
            (64, 96, 0.46, 0.4, "legato"),
            (69, 111, 0.86, 0.45, "slide"),
            (67, 80, 1.38, 3.1, "vibrato"),
            (65, 54, 4.62, 0.16, "pluck"),
            (64, 102, 4.81, 0.18, "pluck"),
        )
    ]


def seed():
    import torch

    random.seed(17)
    np.random.seed(17)
    torch.manual_seed(17)


def spectral(tmp, out):
    from tests.public_smoke import capture, play_pair
    from ui.bridge import QuillBridge

    seed()
    b = QuillBridge()
    pairs = [capture(b, tmp, name, v) for name, v in (("A", 0), ("B", 0.018))]
    for tone, _ in pairs:
        for _, behavior in pairs:
            seed()
            ctl = play_pair(b, tone, behavior)
            y, sr = b._render_neural(
                probe(), "tone:" + tone, {"behavior": behavior, "randomness": 0}
            )
            save(out, tone + "-" + behavior, y, sr, {"live": ctl})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--portfolio", type=Path)
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions required")
    sys.path.insert(0, str(args.source.resolve()))
    import torch

    from desktop.paths import configure

    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    inputs = {"protocol": 1, "seed": 17, "probe": probe()}
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        library = tmp / "library"
        if args.portfolio:
            port = args.portfolio
            shutil.copytree(port / "Studio/library", library)
            inputs["assets"] = {
                str(p.relative_to(library)): fingerprint(p)
                for p in library.rglob("*")
                if p.is_file()
            }
            inputs["midi"] = {
                p.name: fingerprint(p) for p in (port / "Website/audio").glob("*.mid")
            }
        configure(library)
        if args.portfolio:
            trained(port, args.output)
        else:
            spectral(tmp, args.output)
    (args.output / "inputs.json").write_text(json.dumps(inputs, sort_keys=True))
    if args.compare:
        compare(args.compare, args.output)


if __name__ == "__main__":
    main()
