"""Piano-roll export (MIDI / WAV / neural WAV), metronome and recording (Bridge mixin).

Recording uses timestamped events from the engine queue. record_poll pairs the logged events
into notes for live display in the piano roll, and record_stop pairs them and aligns the first note to 0.
"""

from __future__ import annotations


class BridgeExportMixin:

    def _take_events(self, notes):
        """Piano-roll notes -> engine cooked events (seconds)."""
        return self._gi.notes_to_events(notes)

    def export_take(self, notes, bpm=120.0, fmt="wav", path=None, neural_opts=None):
        """Export the whole piano roll: fmt='midi' / 'wav' / 'wav_neural:<instrument>'."""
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

                import numpy as np
                import soundfile as sf

                from runtime.engine import Engine

                inst = copy.copy(self.engine.instrument)
                eng = Engine(inst, eval_mode=True)
                evs = self._take_events(notes)
                dur = max(float(n["start"]) + float(n["len"]) for n in notes) + 1.5
                from neural.loudness import level

                y = level(eng.render_offline(evs, dur), eng.sr)  # same loudness as the neural export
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
