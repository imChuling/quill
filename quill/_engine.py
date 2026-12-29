"""The only adapter between the research API and the desktop bridge."""

import hashlib
import time

from .assets import Behavior, Capture, Timbre


def initialize(root):
    import torch

    from desktop.paths import configure

    torch.set_num_threads(1)
    configure(root)


def _checked(result):
    if not result.get("ok"):
        raise RuntimeError(result.get("msg") or "Quill operation failed")
    return result


def _digest(root, folder, name):
    return hashlib.sha256((root / folder / (name + ".npz")).read_bytes()).hexdigest()


def pairs(root):
    from ui.bridge import QuillBridge

    result = {}
    for entry in QuillBridge().list_tones():
        if not entry.get("behavior"):
            continue
        name, style = entry["name"], entry["behavior"]
        result[name] = Capture(
            Timbre(root, name, _digest(root, "user_tones", name), entry.get("trained") or None),
            Behavior(root, style, _digest(root, "user_styles", style)),
        )
    return result


def capture(root, source, name):
    from ui.bridge import QuillBridge

    bridge = QuillBridge()
    _checked(bridge.capture_from_file(source))
    saved = _checked(bridge.save_timbre(name))
    # The desktop can play the timbre immediately. The API promises a pair,
    # so wait for this job's behavior and verify its link before returning.
    deadline = time.monotonic() + 240
    while True:
        job = bridge.behavior_status(saved["behavior"]["id"])
        if job["state"] == "done":
            _checked(job["result"])
            break
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Behavior extraction timed out for {saved['name']}")
        time.sleep(0.05)
    pair = pairs(root).get(saved["name"])
    if pair is None or pair.behavior.name != job["result"]["name"]:
        raise RuntimeError("Capture link could not be verified")
    return pair


def _keys(bridge, timbre, behavior):
    """Restore performance controls only. Preserve the model calibration order."""

    state = bridge.load_session()

    def apply(key):
        if key in state:
            setter = "timbre_protection" if key == "protect_timbre" else key
            _checked(getattr(bridge, "set_" + setter)(state[key]))

    apply("capture_response")
    apply("protect_timbre")
    _checked(bridge.load_trained_timbre(timbre.trained))
    apply("expressive_keys")
    apply("follow_take")
    _checked(bridge.set_live_behavior(behavior.name, wait=True))
    for key in ("learned_behavior", "phrase_memory", "player_response"):
        apply(key)
    if "receiver_response" in state or "habits" in state:
        _checked(
            bridge.set_receiver_response(
                state.get("receiver_response", False), state.get("habits", False)
            )
        )
    apply("articulation")
    apply("technique_mode")
    for key in (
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
    ):
        apply(key)


def render(root, midi, output, timbre, behavior, engine, seed):
    import random

    import numpy as np
    import torch

    from desktop.exchange import export_new, read_midi
    from ui.bridge import QuillBridge

    current = pairs(root)
    if timbre not in [p.timbre for p in current.values()] or behavior not in [
        p.behavior for p in current.values()
    ]:
        raise ValueError("An asset has changed or is missing. Reload the library.")
    score = read_midi(midi)
    if not score["notes"]:
        raise ValueError("No playable notes")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    bridge = QuillBridge()
    options = {"behavior": behavior.name, "randomness": 0}
    instrument = "tone:" + timbre.name
    if engine == "keys":
        _keys(bridge, timbre, behavior)
        instrument = timbre.trained
        options["performance"] = "keys"
    # The MIDI importer supplies times in seconds. BPM is used only for MIDI export.
    _checked(export_new(bridge, score["notes"], 120, "wav_neural:" + instrument, output, options))
    return output
