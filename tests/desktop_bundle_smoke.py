"""Invoke using Quill.app/Contents/Resources/python/bin/python3.10 -IB this_file.py."""

import os
import sys
import tempfile
from pathlib import Path


def smoke(directory):
    resources = Path(sys.executable).resolve().parents[2]
    code = resources / "quill"
    if not (resources / "source-sha256.json").is_file():
        raise RuntimeError("Run this check with the installed copy of Quill's embedded Python.")
    sys.path.insert(0, str(code))
    os.environ.update(
        HOME=str(directory),
        XDG_CACHE_HOME=str(directory / "cache"),
        NUMBA_CACHE_DIR=str(directory / "jit"),
        MPLCONFIGDIR=str(directory / "mpl"),
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONNOUSERSITE="1",
    )
    os.environ.pop("PYTHONPATH", None)
    import numpy as np
    import soundfile as sf

    from desktop.exchange import export_new, read_midi
    from desktop.paths import configure
    from ui.bridge import QuillBridge

    configure(directory / "user")
    bridge = QuillBridge()
    notes = [{"midi": 60, "start": 0.4, "len": 0.4, "art": "pluck"}]
    midi = directory / "melody.mid"
    assert export_new(bridge, notes, 120, "midi", midi, None)["ok"]
    score = read_midi(midi)
    assert abs(score["notes"][0]["start"] - 0.4) < 0.002
    wav = directory / "result.wav"
    assert export_new(bridge, score["notes"], 120, "wav", wav, None)["ok"]
    audio, sr = sf.read(wav)
    assert np.max(np.abs(audio[: int(0.35 * sr)])) < 0.0001
    assert np.isfinite(audio).all() and np.max(np.abs(audio)) > 0.01

    time = np.arange(sr // 2) / sr
    phrase = np.concatenate(
        [
            0.3 * np.sin(2 * np.pi * hz * time) * np.hanning(len(time))
            for hz in (220, 261.6, 329.6, 392, 329.6, 261.6)
        ]
    )
    source = directory / "solo phrase.wav"
    sf.write(source, phrase, sr)
    before = source.read_bytes()
    assert bridge.capture_from_file(source)["ok"]
    import time

    saved = bridge.save_timbre("solo phrase")
    assert saved["ok"], saved
    for _ in range(400):
        job = bridge.behavior_status(saved["behavior"]["id"])
        if job["state"] == "done":
            break
        time.sleep(0.5)
    library = job["result"]
    assert library and library["ok"], job
    assert bridge.list_tones()[-1]["behavior"] == library["name"]
    assert bridge.load_tone(saved["name"])["ok"]
    print("PASS: one capture saved both assets")
    library = bridge.import_style_from_wav(source)
    assert library["ok"], library
    out = directory / "captured.wav"
    result = export_new(
        bridge, notes, 120, "wav_neural:tone:_last_capture", out, {"behavior": library["name"]}
    )
    assert result["ok"], result
    audio, rate = sf.read(out)
    assert rate > 0 and np.isfinite(audio).all() and np.max(np.abs(audio)) > 0.01
    detected = bridge.reference_notes(library["name"])
    assert detected["ok"] and len(detected["notes"]) == library["n_notes"], detected
    bridge.set_expressive_keys(True)
    loaded = bridge.set_live_behavior(library["name"], wait=True)
    assert loaded["ok"] and bridge.live_behavior_status()["expressive"], loaded
    bridge.note_on(60, 80)
    bridge.note_on(62, 104)
    bridge.note_off(60)
    bridge.note_off(62)
    import queue

    played = []
    while True:
        try:
            played.append(bridge._q.get_nowait())
        except queue.Empty:
            break
    controls = [e for e in played if e.kind in ("ctl", "ctl_legato")]
    assert [e.kind for e in controls] == ["ctl", "ctl_legato"]
    assert all(len(e.value) == 7 for e in controls)
    live = bridge.engine.render_offline([(i * 0.15, *e) for i, e in enumerate(played)], 1.5)
    assert np.isfinite(live).all() and abs(live).max() > 0.001 and not bridge.engine.error_flag
    print("PASS: Expressive keys with a newly imported recording and captured timbre")
    for mode in ("phrase", "reference"):
        target = directory / f"{mode}.wav"
        result = export_new(
            bridge,
            detected["notes"],
            120,
            "wav_neural:tone:_last_capture",
            target,
            {"behavior": library["name"], "performance": mode, "dynamics": "source"},
        )
        assert result["ok"], result
        audio, rate = sf.read(target)
        assert rate > 0 and np.isfinite(audio).all() and np.max(np.abs(audio)) > 0.01
    assert source.read_bytes() == before
    print(
        f"PASS: MIDI timing, WAV, capture, {library['n_notes']} notes, Classic, Phrase, Reference"
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temporary:
        smoke(Path(temporary))
