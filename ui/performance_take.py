"""Desktop recording. The editable roll and the original performance have separate lifetimes."""

from __future__ import annotations

import json
import os
import re
import tempfile
import uuid
from pathlib import Path

import numpy as np

from desktop.trained_keys import DesktopEngine, NoteAudio
from ui.sound_controls import NEUTRAL, KeyOutput, Monitor
from ui.studio_ddsp import CenteredPickup
from ui.studio_instant import StrumOn

MAX_SECONDS = 300


class Recording:
    """One writer for audio, one for ordered key/controller events. No file I/O on the audio thread."""

    def __init__(self, rate, seconds=MAX_SECONDS):
        self.rate = rate
        self.samples = np.empty(int(rate * seconds), np.float32)
        self.end = 0
        self.overflow = False
        self.sounding = False
        self.events = []

    def append(self, block, *, before_limiter=False):
        if self.overflow or not self.sounding:
            return
        end = self.end + len(block)
        if end > len(self.samples):
            self.overflow = True
            return
        dest = self.samples[self.end:end]
        if before_limiter:
            # The bus applies its final limiter after mixing in the click.
            # Only process this private copy, never the engine's audio buffer.
            np.tanh(block, out=dest)
        else:
            dest[:] = block
        self.end = end


class RecordingEngine(DesktopEngine):
    """Tap the existing desktop output, excluding the metronome."""

    recording = None
    _block_take = None

    shape = NEUTRAL
    monitor_gain = 1.

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._scratch = np.empty(self.blocksize, dtype=np.float64)
        self._monitor = Monitor(self.sr)

    meters = None

    def _audio_callback(self, outdata, frames, time_info, status):
        super()._audio_callback(outdata, frames, time_info, status)
        if self.meters is not None:
            self.meters.live.push(outdata[:frames, 0])

    def roll_mixer(self):
        # Only snapshot the insert. Monitoring, voices and the recorder stay live.
        shape = self.shape
        if shape.bypass:
            return DesktopEngine(self.instrument, eval_mode=True)
        mixer = RecordingEngine(self.instrument, eval_mode=True)
        mixer.shape = shape
        return mixer

    def key_insert(self, voice, event, acoustic, options):
        shape = self.shape
        if not shape.decoder_active and not isinstance(acoustic.controls, CenteredPickup):
            return voice
        from ui.studio_ddsp import key_insert
        return key_insert(shape, voice, event, acoustic, options)

    def _apply_event(self, ev):
        rec = self._block_take
        if rec is not None and ev.kind in ("on", "slide", "legato", "ctl", "ctl_legato"):
            rec.sounding = True
        super()._apply_event(ev)
        if isinstance(ev, StrumOn):
            self._note2voice[ev.note].short_strum = True
        if ev.kind in ("ctl", "ctl_legato") and isinstance(ev.value, NoteAudio):
            shape = self.shape
            if shape.mix_active:
                # Keep the original handoff crossfade intact.
                if ev.kind == "ctl_legato" and shape.soften:
                    from dataclasses import replace
                    shape = replace(shape, soften=0.)
                self.trained[-1] = KeyOutput(self.trained[-1], self.sr, self._scratch, shape)

    def _render_click(self, buf, n, block_start, ck):
        if self._block_take is not None:
            self._block_take.append(buf[:n], before_limiter=True)
            self._block_take = None
        super()._render_click(buf, n, block_start, ck)

    def process_block(self, out, n, block_start):
        self._block_take = self.recording
        try:
            super().process_block(out, n, block_start)
            if self._block_take is not None:
                self._block_take.append(out[:n])
            if block_start == 0:
                self._monitor.current = self.monitor_gain
            self._monitor.apply(out[:n], self.monitor_gain)
        finally:
            self._block_take = None


def take_path(bridge, token):
    if not isinstance(token, str) or not re.fullmatch("[0-9a-f]{32}", token):
        raise ValueError("Invalid take ID")
    return Path(bridge._session_path()).parent / "performances" / (token + ".npz")


def with_key_timing(notes, events):
    """Preserve overlapping key holds even when a solo voice has already moved on."""
    starts = []
    held = {}
    for stamp, kind, key, velocity in events:
        if kind == "on":
            if key in held:
                held[key][1] = stamp
            held[key] = [stamp, None, key, velocity]
            starts.append(held[key])
        elif kind == "off" and key in held:
            held.pop(key)[1] = stamp
    if not starts or len(starts) != len(notes):
        return notes
    # Use the sounding roll for strums or interrupted inputs whose note order changed.
    if any((key, velocity) != (n["midi"], n["vel"]) for (_, _, key, velocity), n in zip(starts, notes)):
        return notes
    origin = starts[0][0]
    result = []
    for (start, release, _, _), note in zip(starts, notes):
        length = note["len"] if release is None else max(.0001, round(release - start, 4))
        result.append(dict(note, start=round(start - origin, 4), len=length))
    return result


def finish(bridge):
    rec, bridge.engine.recording = bridge.engine.recording, None
    notes = bridge.record_stop()
    result = {"notes": notes}
    if not notes or rec is None:
        return result
    events = sorted(rec.events, key=lambda event: event[0])
    notes = result["notes"] = with_key_timing(notes, events)
    audio = rec.samples[:rec.end]
    if rec.overflow:
        result["warning"] = "Over five minutes. Only the editable notes were kept."
        return result
    if not len(audio) or not np.isfinite(audio).all() or not np.any(audio):
        result["warning"] = "No audio captured. Playing from notes."
        return result
    token = uuid.uuid4().hex
    path = take_path(bridge, token)
    try:
        path.parent.mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as staging:
            tmp = Path(staging) / "take.npz"
            np.savez(tmp, samples=audio, rate=rec.rate, events=json.dumps(events), notes=json.dumps(notes))
            os.replace(tmp, path)
        result.update(id=token, duration=len(audio)/rec.rate)
    except (OSError, ValueError):
        result["warning"] = "Could not save the original audio. The notes are still available."
    return result


def read(bridge, token):
    path = take_path(bridge, token)
    if path.is_symlink() or not path.is_file():
        raise ValueError("Original take missing. Switch to Notes.")
    with np.load(path, allow_pickle=False) as data:
        samples, rate = data["samples"], int(data["rate"])
        if not (8000 <= rate <= 192000 and samples.ndim == 1 and 0 < len(samples) <= rate * MAX_SECONDS
                and samples.dtype == np.float32 and np.isfinite(samples).all()):
            raise ValueError("Invalid take. Switch to Notes.")
        return samples, rate, json.loads(str(data["events"]))


def play(bridge, token, take):
    from ui.playback import STOPPED, playback

    try:
        ticket = playback.request(take)
        samples, rate, _ = read(bridge, token)
        if not playback.play(ticket, samples, rate, device=bridge._out_dev, monitor=getattr(bridge, "engine", None)):
            return dict(STOPPED)
        return {"ok": True, "dur": len(samples) / rate}
    except Exception as exc:
        return {"ok": False, "msg": str(exc)[:120]}


def write_midi(events, path, bpm, duration):
    import mido

    midi = mido.MidiFile(ticks_per_beat=960)
    track = midi.add_track()
    tempo = mido.bpm2tempo(float(bpm))
    track.append(mido.MetaMessage("set_tempo", tempo=tempo))
    start = next(t for t, kind, *_ in events if kind == "on")
    last = 0
    held = set()
    pedal = False

    def emit(t, kind, **kwargs):
        nonlocal last
        tick = max(last, round(mido.second2tick(t, midi.ticks_per_beat, tempo)))
        track.append(mido.Message(kind, time=tick-last, **kwargs))
        last = tick

    for stamp, kind, key, value in events:
        t = max(0, stamp - start)
        if kind == "on":
            if key in held:
                emit(t, "note_off", note=key, velocity=0)
            held.add(key)
            emit(t, "note_on", note=key, velocity=int(value))
        elif kind == "off" and key in held:
            held.remove(key)
            emit(t, "note_off", note=key, velocity=0)
        elif kind == "bend":
            emit(t, "pitchwheel", pitch=max(-8192, min(8191, round(value * 4096))))
        elif kind in ("cc", "pedal"):
            if kind == "pedal":
                pedal = value >= .5
            emit(t, "control_change", control=1 if kind == "cc" else 64, value=round(value * 127))
    for key in sorted(held):
        emit(duration, "note_off", note=key, velocity=0)
    if pedal:
        emit(duration, "control_change", control=64, value=0)
    midi.save(str(path))


def export(bridge, token, bpm, fmt, path):
    try:
        audio, rate, events = read(bridge, token)
        if fmt == "midi":
            write_midi(events, path, bpm, len(audio) / rate)
        else:
            import soundfile as sf

            sf.write(str(path), audio, rate, subtype="PCM_16")
        return {"ok": True, "path": str(path)}
    except Exception as exc:
        return {"ok": False, "msg": str(exc)[:120]}
