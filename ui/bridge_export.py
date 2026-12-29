"""Export a recorded performance or an editable score.

The roll pairs timestamped key events for display. The original performance
keeps its audio and MIDI controls separately in ui.performance_take.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager


class _SpectralControls:
    """One offline renderer at a time uses the process-wide voice settings.

    The lock protects admission and deferred writes, never the render itself.
    Reject a second job instead of silently giving it the first job's controls.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._active = False
        self._pending = {}

    def update(self, setter, value):
        with self._lock:
            if self._active:
                # A drag sends many positions. Apply only its final value when
                # the active render releases the shared spectral controls.
                self._pending[setter] = value
            else:
                setter(value)

    @contextmanager
    def render(self):
        with self._lock:
            if self._active:
                raise RuntimeError("A render is in progress. Wait for it to finish and try again.")
            self._active = True
        try:
            yield
        finally:
            with self._lock:
                self._active = False
                pending, self._pending = self._pending, {}
                for setter, value in pending.items():
                    setter(value)


# Plain WAV and Instant Notes share synth.voice settings across all bridges.
_spectral_controls = _SpectralControls()


class BridgeExportMixin:

    def _take_events(self, notes):
        """Piano-roll notes -> engine cooked events (seconds)."""
        return self._gi.notes_to_events(notes)

    def export_take(self, notes, bpm=120.0, fmt="wav", path=None, neural_opts=None):
        """Write to a staging path. desktop.exchange publishes the finished file."""
        if isinstance(neural_opts, dict) and neural_opts.get("recorded_id") and path:
            from ui.performance_take import export

            return export(self, neural_opts["recorded_id"], bpm, fmt, path)
        if str(fmt).startswith("wav_neural"):
            if not notes:
                return {"ok": False, "msg": "Nothing to export"}
            if not path:
                return {"ok": False, "msg": "No path"}
            try:
                import soundfile as sf

                inst = fmt.split(":", 1)[1] if ":" in fmt else "violin"
                y, sr = self._render_neural(notes, inst, neural_opts)
                sf.write(str(path), y, sr)
                return {"ok": True, "path": str(path)}
            except Exception as e:
                return {"ok": False, "msg": str(e)[:80]}
        if not notes:
            return {"ok": False, "msg": "Nothing to export. Record or draw notes first."}
        if not path:
            return {"ok": False, "msg": "No path"}
        try:
            if fmt == "midi":
                import mido

                mid = mido.MidiFile(ticks_per_beat=480)
                tr = mido.MidiTrack()
                mid.tracks.append(tr)
                tr.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(float(bpm)), time=0))
                evs = []
                for n in notes:
                    t0 = float(n["start"])
                    t1 = t0 + float(n["len"])
                    evs.append((t0, "note_on", int(n["midi"]), int(n.get("vel", 100))))
                    evs.append((t1, "note_off", int(n["midi"]), 0))
                evs.sort(key=lambda e: (e[0], e[1] == "note_on"))
                last = 0
                for t, kind, m, v in evs:
                    tick = int(round(t * float(bpm) / 60.0 * 480))
                    tr.append(mido.Message(kind, note=m, velocity=v, time=max(0, tick - last)))
                    last = tick
                mid.save(str(path))
            else:
                import copy

                import soundfile as sf

                from neural.loudness import level
                from runtime.engine import Engine

                with _spectral_controls.render():
                    inst = copy.copy(self.engine.instrument)
                    from ui.studio_instant import PICK, configure_pick

                    eng = Engine(inst, eval_mode=True)
                    configure_pick(eng, self.params.get("pick", PICK))
                    # Keep the roll's envelope and vibrato controls, not its
                    # running voices, MIDI state or monitor volume. WAVs use level().
                    eng.adsr = dict(self.engine.adsr)
                    eng.vib_rate_hz = self.engine.vib_rate_hz
                    eng.vib_max_cents = self.engine.vib_max_cents
                    evs = self._take_events(notes)
                    dur = max(float(n["start"]) + float(n["len"]) for n in notes) + 1.5
                    samples = eng.render_offline(evs, dur)
                y = level(samples, eng.sr)
                sf.write(str(path), y, eng.sr)
            return {"ok": True, "path": str(path)}
        except Exception as e:
            return {"ok": False, "msg": str(e)[:80]}

    def click_on(self, bpm, bpb=4):
        self.engine.set_click(float(bpm), accent=int(bpb))
        return True

    def click_off(self):
        self.engine.set_click(None)
        return True

    # ---- Recording ----
    def record_start(self):
        self._q.arm()
        return True

    @staticmethod
    def _pair(log, end_t):
        """Pair sounding notes. A voice handoff ends its source even if the key stays down."""
        ART = {"on": "pluck", "ctl": "pluck", "slide": "slide", "legato": "legato", "ctl_legato": "legato"}
        notes, open_ = [], {}

        def close(m, t):
            t0, v0, a0, joined_vibrato = open_.pop(m)
            notes.append(
                {
                    "midi": m,
                    "start": round(t0, 4),
                    "len": round(max(0.05, round(t, 4) - round(t0, 4)), 4),
                    "vel": v0,
                    "art": a0,
                    **({"legato": True} if joined_vibrato else {}),
                }
            )

        for t, ev in log:
            m = int(ev.note)
            if ev.kind in ("slide", "legato", "ctl_legato") and ev.note2 in open_:
                close(ev.note2, t)
            art = ART.get(ev.kind)
            if ev.kind in ("ctl", "ctl_legato") and isinstance(ev.value, str):
                art = ev.value
            if art is not None and m >= 0:
                if m in open_:
                    close(m, t)
                open_[m] = (t, int(ev.vel) or 100, art, ev.kind == "ctl_legato" and art == "vibrato")
            elif ev.kind == "off" and m in open_:
                close(m, t)
        for m in list(open_):
            close(m, end_t)
        notes.sort(key=lambda n: (n["start"], n["midi"]))
        return notes

    def record_poll(self):
        log, elapsed = self._q.snapshot()
        return {"notes": self._pair(log, elapsed), "t": round(elapsed, 4)}

    def record_stop(self):
        log, end_t = self._q.snapshot(stop=True)
        notes = self._pair(log, end_t)
        if notes and notes[0]["start"] > 0:
            t0 = notes[0]["start"]
            for n in notes:
                n["start"] = round(n["start"] - t0, 4)
        return notes
