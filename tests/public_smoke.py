"""Exercise the desktop bridge with synthetic recordings, without opening a sound device."""

import queue
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from desktop.exchange import export_new, read_midi
from desktop.paths import configure
from ui.bridge import QuillBridge


def capture(bridge, root, name, vibrato):
    rate = 44100
    t = np.arange(rate // 2) / rate
    notes = []
    for hz in (220, 261.63, 329.63, 392, 329.63, 261.63):
        f0 = hz * (1 + vibrato * np.sin(2 * np.pi * 5 * t))
        phase = 2 * np.pi * np.cumsum(f0) / rate
        wave = np.sin(phase) + (0.25 if vibrato else 0.05) * np.sin(2 * phase)
        notes.append(0.3 * wave * np.hanning(len(t)))
    source = root / f"{name}.wav"
    sf.write(source, np.concatenate(notes), rate)
    original = source.read_bytes()
    imported = bridge.capture_from_file(source)
    assert imported["ok"], imported
    saved = bridge.save_timbre(name)
    assert saved["ok"], saved
    deadline = time.monotonic() + 180
    while True:
        status = bridge.behavior_status(saved["behavior"]["id"])
        if status["state"] != "extracting":
            break
        assert time.monotonic() < deadline, status
        time.sleep(0.1)
    result = status["result"]
    assert result and result["ok"] and result["n_notes"] >= 2, status
    assert source.read_bytes() == original
    return saved["name"], result["name"]


def play_pair(bridge, tone, behavior):
    assert bridge.load_tone(tone)["ok"]
    bridge.set_expressive_keys(True)
    loaded = bridge.set_live_behavior(behavior, wait=True)
    status = bridge.live_behavior_status()
    assert loaded["ok"] and status["ready"] and status["expressive"], status
    assert status["name"] == behavior
    bridge.note_on(62, 80)
    bridge.note_on(65, 104)
    bridge.note_off(62)
    bridge.note_off(65)
    events = []
    while True:
        try:
            events.append(bridge._q.get_nowait())
        except queue.Empty:
            break
    controls = [e for e in events if e.kind in ("ctl", "ctl_legato")]
    assert [e.kind for e in controls] == ["ctl", "ctl_legato"]
    for event in controls:
        pitch, level, _, tilt, noise, _, _ = event.value
        assert len(pitch) == len(level) == len(tilt) == len(noise) > 0
        assert np.isfinite([pitch, level, tilt, noise]).all()
    return np.stack([controls[0].value[i] for i in (0, 1, 3, 4)])


def check(root):
    configure(root / "user")
    bridge = QuillBridge()
    a, b = [capture(bridge, root, name, v) for name, v in (("A", 0), ("B", 0.018))]
    pairs = {item["name"]: item.get("behavior") for item in bridge.list_tones()}
    assert a[0] != b[0] and a[1] != b[1]
    assert pairs[a[0]] == a[1] and pairs[b[0]] == b[1]
    notes = [
        {"midi": key, "start": 0.25 + i * 0.5, "len": 0.45, "vel": 90, "art": "pluck"}
        for i, key in enumerate((62, 65, 60, 67))
    ]
    midi = root / "new melody.mid"
    result = export_new(bridge, notes, 120, "midi", midi, None)
    assert result["ok"], result
    original = midi.read_bytes()
    score = read_midi(midi)["notes"]
    assert [n["midi"] for n in score] == [62, 65, 60, 67]
    assert abs(score[0]["start"] - 0.25) < 0.002
    for tone, _ in (a, b):
        first = play_pair(bridge, tone, a[1])
        second = play_pair(bridge, tone, b[1])
        assert first.shape != second.shape or not np.allclose(first, second), tone
        print(f"Timbre {tone}: note-on and legato controls with both behaviors")
    for tone, behavior in ((a[0], b[1]), (b[0], a[1])):
        dest = root / f"{tone}-{behavior}.wav"
        fmt = f"wav_neural:tone:{tone}"
        options = {"behavior": behavior, "randomness": 0}
        rendered = export_new(bridge, score, 120, fmt, dest, options)
        assert rendered["ok"], rendered
        audio, rate = sf.read(dest)
        assert rate > 0 and np.isfinite(audio).all() and np.max(np.abs(audio)) > 0.001
        before = dest.read_bytes()
        assert not export_new(bridge, score, 120, fmt, dest, options)["ok"]
        assert before == dest.read_bytes()
        print(f"Timbre {tone}, behavior {behavior}, {len(audio)} frames at {rate} Hz")
    assert original == midi.read_bytes()


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable all checks.")
    with tempfile.TemporaryDirectory() as tmp:
        check(Path(tmp))
