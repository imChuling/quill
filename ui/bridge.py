"""Quill app bridge: UI events -> real-time engine (runtime/engine).

Key presses and knobs in the WebView call in through the pywebview js_api, which runs each method on its own thread.
This class pushes events into the engine's SimpleQueue (the same path as midi_in); the engine consumes them on the
sounddevice audio callback thread. UI-side calls only enqueue, change scalars or swap whole objects, so no work runs
on the callback thread. Features are split into mixins: devices, neural rendering, capture, export, session.
"""

from __future__ import annotations

import queue
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from runtime.engine import Event  # noqa: E402
from runtime.gesture import GestureInterpreter  # noqa: E402
from ui.bridge_capture import BridgeCaptureMixin  # noqa: E402
from ui.bridge_device import BridgeDeviceMixin  # noqa: E402
from ui.bridge_export import BridgeExportMixin  # noqa: E402
from ui.bridge_neural import BridgeNeuralMixin  # noqa: E402
from ui.bridge_session import BridgeSessionMixin  # noqa: E402

DEFAULT_SNAPSHOT = ROOT / "assets" / "snapshots" / "synth_pad.npz"  # warm sustained pad, default timbre at startup
USER_TONES = ROOT / "assets" / "user_tones"  # user-saved captured tones (.npz)


class _RecQueue:
    """Event queue proxy that every note source (on-screen keyboard, computer keyboard, external MIDI) goes through.
    While recording, each event is timestamped into log. The engine only calls get_nowait()."""

    def __init__(self):
        self._q: queue.SimpleQueue[Event] = queue.SimpleQueue()
        self._lock = threading.Lock()
        self.rec = False
        self._t0 = 0.0
        self.log = []  # [(t_sec, Event)]

    def arm(self):
        with self._lock:
            self.log = []
            self._t0 = time.perf_counter()
            self.rec = True

    def snapshot(self, *, stop=False):
        with self._lock:
            if not self.rec:
                return [], 0.0
            elapsed = time.perf_counter() - self._t0
            if stop:
                self.rec = False
                log, self.log = self.log, []
                return log, elapsed
            return list(self.log), elapsed

    def put(self, ev, record_art=None):
        with self._lock:
            if self.rec:
                # The roll needs the articulation; only the audio engine needs the control arrays.
                logged = ev if record_art is None else ev._replace(value=record_art)
                self.log.append((time.perf_counter() - self._t0, logged))
            self._q.put(ev)

    def get_nowait(self):
        return self._q.get_nowait()


class _MidiRouter:
    """Routes external MIDI through the on-screen keyboard's articulation logic (on/off via note_on/off; other events go to the queue).

    put() runs on the CoreMIDI callback thread, whose stack is 512 KB. Note handling reaches LAPACK through the behavior
    retrieval, which overflows a stack that small (bus error). So put() only enqueues; one worker thread with Python's
    default stack handles the events in order."""

    _jobs: queue.Queue = queue.Queue()
    _worker = None
    _wlock = threading.Lock()

    def __init__(self, bridge):
        self._b = bridge
        self.error_flag = False

    @classmethod
    def _ensure_worker(cls):
        with cls._wlock:
            if cls._worker is None or not cls._worker.is_alive():
                prev = threading.stack_size(16 * 1024 * 1024)  # explicit, whatever the process default is
                try:
                    cls._worker = threading.Thread(target=cls._run, name="quill-midi-router", daemon=True)
                    cls._worker.start()
                finally:
                    threading.stack_size(prev)

    @classmethod
    def _run(cls):
        while True:
            router, ev = cls._jobs.get()
            try:
                router._handle(ev)
            except Exception:
                router.error_flag = True  # a bad event must not stop MIDI handling
            finally:
                cls._jobs.task_done()

    def put(self, ev):
        self._ensure_worker()
        self._jobs.put((self, ev))

    def flush(self):
        """Block until every queued event has been handled."""
        self._jobs.join()

    def _handle(self, ev):
        if ev.kind == "on":
            art = self._b.note_on(ev.note, ev.vel, "auto")
            hook = getattr(self._b, "on_art", None)  # show the MIDI note's articulation in the UI
            if hook and art:
                try:
                    hook(art)
                except Exception:
                    pass
        elif ev.kind == "off":
            self._b.note_off(ev.note)
        elif ev.kind == "cc":  # MidiInput translates CC1 to a normalized depth.
            self._b.vibrato(ev.value)
        else:
            self._b._q.put(ev)  # bend and pedal pass straight through


class QuillBridge(
    BridgeDeviceMixin,
    BridgeNeuralMixin,
    BridgeCaptureMixin,
    BridgeExportMixin,
    BridgeSessionMixin,
):
    """Real-time engine bridge: performance events, knobs, timbre hot swap. Other features live in the mixins."""

    def __init__(
        self, snapshot=DEFAULT_SNAPSHOT, noise_level=0.02
    ):  # noise layer defaults to 2%, adjustable with the Noise knob
        import numpy as np

        from runtime.engine import Engine
        from snapshot import load_snapshot
        from synth.instrument import build_instrument

        self._state_lock = threading.Lock()
        self._key_lock = threading.Lock()
        self._pending_strums = {}
        self._q = _RecQueue()  # recording proxy queue shared by all note sources
        snap = load_snapshot(str(snapshot))
        inst = build_instrument(snap, noise_level=noise_level)
        # the default timbre's steady energy is the reference level for captured tones
        self._ref_energy = float(np.sqrt((np.asarray(inst.H_steady, np.float64) ** 2).sum())) or 0.3
        self.engine = Engine(inst, eval_mode=False)
        self.params = {}
        self._running = False
        self._midi = None
        self._default_path = Path(snapshot)  # default timbre snapshot
        self._last_snap = None  # most recently captured/loaded snapshot (for saving)
        self._inst_gen = 0  # bumped by every timbre swap (_swap_instrument); a debounced rebuild checks it before it lands
        self._last_centroid = 6.0
        self._gi = GestureInterpreter()  # single source of thresholds and durations (legato_max_st, velocity -> slide speed, ...)
        self._held = []  # keys currently held live (in press order)
        self._onsets = []  # recent onset times (strum window)
        self._sep_model = None  # lazily loaded Demucs cache
        self._in_dev = None  # selected recording input device (None=system default)
        self._out_dev = None  # selected output device (None=system default)

    def _classify(self, midi):
        """Classify a live note with GestureInterpreter.process's rules and parameters:
        ≥3 notes within an 80 ms window -> strum; with a held note, |interval| ≤ legato_max_st -> legato, larger -> slide;
        otherwise pluck."""
        now = time.perf_counter()
        self._onsets = [t for t in self._onsets if now - t < self._gi.strum_window]
        self._onsets.append(now)
        if len(self._onsets) >= self._gi.strum_min:
            return "strum", -1
        if getattr(self, "_voice_mode", "solo") == "poly":
            return "pluck", -1  # poly: overlap means a chord, no legato/slide
        frm = self._held[-1] if self._held else None
        if frm is not None and frm != midi:
            if abs(midi - frm) <= self._gi.legato_max_st:
                return "legato", frm
            return "slide", frm
        return "pluck", -1

    @staticmethod
    def _safe_name(name, default="tone"):
        """User-given asset name -> filename-safe form. Timbres, behavior libraries and bakes share this rule so names match across them."""
        import re

        return re.sub(r"[^\w\- ]", "", str(name or "")).strip()[:40] or default

    @staticmethod
    def _auto_noise_level(Hs):
        """Default capture noise level from the spectral centroid. Near-sinusoidal sources (rubbed glass, whistling; centroid ≤1.2
        harmonics) carry all their texture in the noise layer: 30%. Harmonic sources (voice, guitar; centroid ≥1.8): 2%. Linear in between."""
        import numpy as np

        hs = np.abs(np.asarray(Hs, np.float64))
        cen = float((np.arange(1, len(hs) + 1) * hs).sum() / (hs.sum() + 1e-12))
        u = min(1.0, max(0.0, (1.8 - cen) / 0.6))
        return round(0.02 + 0.28 * u, 3)

    def _balance(self, inst):
        """Scale the captured instrument's steady harmonics to the reference level (the attack grain scales with it)."""
        import numpy as np

        Hs = np.asarray(inst.H_steady, np.float64)
        norm = float(np.sqrt((Hs**2).sum()))
        if norm > 1e-6:
            g = self._ref_energy / norm
            inst.H_steady = (Hs * g).astype(np.float32)
            if getattr(inst, "pitch_map_H", None) is not None:
                inst.pitch_map_H = inst.pitch_map_H * g
            ag = np.asarray(getattr(inst, "attack_grain", []), np.float64)
            if ag.size:
                inst.attack_grain = (ag * g).astype(np.float32)
        return inst

    # ---- Lifecycle ----
    def start(self):
        """Open the real-time audio stream (sounddevice OutputStream with its own callback thread) and try to connect external MIDI."""
        if not self._running:
            self.engine.start(queue=self._q)
            self._running = True
            self._open_midi()
        return self._running

    def stop(self):
        self._close_cap_stream()
        prev = getattr(self, "_stems_dir", None)
        if prev:
            import shutil

            shutil.rmtree(prev, ignore_errors=True)
            self._stems_dir = None
        if self._midi:
            try:
                self._midi.close()
            except Exception:
                pass
            self._midi = None
        if self._running:
            try:
                self.engine.stop()
            finally:
                self._running = False
        with self._key_lock:
            for timer in self._pending_strums.values():
                timer.cancel()
            self._pending_strums.clear()

    # ---- Performance (called from JS / MIDI) ----
    def note_on(self, midi, vel=100, art="auto", prev=-1):
        """art="auto" (live playing) classifies the note with gesture.py rules; an explicit art (piano-roll playback) is used as given.
        Returns the articulation, which the UI shows on its label."""
        midi = int(midi)
        with self._key_lock:
            self._cancel_strum(midi)
            return self._press_key(midi, int(vel), art, int(prev))

    def _press_key(self, midi, vel, art, prev):
        if art == "auto":
            art, frm = self._classify(midi)
            if prev < 0:
                prev = frm  # slide/legato starts from the held note
            if midi in self._held:
                self._held.remove(midi)
            self._held.append(midi)
        if getattr(self, "_live_behavior", None) and getattr(self, "_live_ready", False):
            return self._note_on_live(midi, vel, art, prev)
        if art == "slide" and prev >= 0:
            self._q.put(Event("slide", midi, vel, self._gi._slide_dur(vel), prev))  # velocity -> slide speed
        elif art == "legato" and prev >= 0:
            self._q.put(Event("legato", midi, vel, self._gi.legato_dur, prev))
        elif art == "strum" and len(self._onsets) >= 2:
            self._later(self._strum_delay(), Event("on", midi, vel, 0.0, -1))
        else:
            self._q.put(Event("on", midi, vel, 0.0, -1))  # pluck: normal attack
        return art

    def _note_on_live(self, midi, vel, art, prev):
        """Live attack in behavior mode: retrieve a trajectory and send a ctl / ctl_legato event. Falls back to the rule path on failure."""
        label = self._live_art_label(art, prev)
        try:
            ctl = self._live_ctl(midi, vel, art, prev, label=label)
        except Exception as e:  # a retrieval error must not silence live playing
            print(f"[bridge] live behavior fallback: {str(e)[:80]}")
            self._q.put(Event("on", midi, vel, 0.0, -1))
            return art
        self._live_on_t[midi] = time.perf_counter()
        if art in ("slide", "legato") and prev >= 0:
            ev = Event("ctl_legato", midi, vel, ctl, prev)  # reuse the previous note's voice, no re-attack
            record_art = art
        else:
            ev = Event("ctl", midi, vel, ctl, -1)
            record_art = "pluck"
        if label == 1:
            record_art = "vibrato"
        if art == "strum" and len(self._onsets) >= 2:
            self._later(self._strum_delay(), ev, record_art)
        else:
            self._q.put(ev, record_art)
        return art

    def _strum_delay(self):
        """Live strum stagger: note k of the cluster lands k×spread after the first (STRUM knob); 0 if that time has passed."""
        k = len(self._onsets) - 1
        return max(0.0, self._onsets[0] + k * self._gi.strum_spread - time.perf_counter())

    def note_off(self, midi):
        m = int(midi)
        with self._key_lock:
            self._cancel_strum(m)
            if m in self._held:
                self._held.remove(m)
            self._q.put(Event("off", m, 0, 0.0, -1))
            t_on = getattr(self, "_live_on_t", {}).pop(m, None)
            if t_on is not None:
                d = time.perf_counter() - t_on
                if 0.05 < d < 4.0:
                    self._live_dur = 0.6 * float(self._live_dur) + 0.4 * d
        return True

    # ---- Piano-roll playback: sample-accurate engine scheduling on the click's clock ----
    def play_notes(self, notes, bpm=120.0, metro=False, bpb=4):
        """Write the whole phrase into engine._sched (absolute sample times, consumed per block by the audio callback).
        notes: [{midi,start(seconds),len,vel,art}]. With metro=True the click starts on the same sample as the first note."""
        eng = self.engine
        sr = eng.sr
        base = int(getattr(eng, "_stream_samples", 0)) + int(0.05 * sr)  # 50 ms start-up margin
        plan, midis = [], set()
        for t, kind, m, v, value, note2 in self._gi.notes_to_events(notes):
            plan.append((base + int(t * sr), Event(kind, m, v, value, note2)))
            midis.add(m)
        plan.sort(key=lambda x: x[0])
        self._play_midis = midis
        eng._sched_i = 0  # reset before swapping the plan so the old plan's remaining events are skipped
        eng._sched = plan
        if metro:
            eng.set_click(float(bpm), accent=int(bpb), start=base)
        return True

    def stop_playback(self):
        """Cancel pending events, release all scheduled notes and turn off the click."""
        eng = self.engine
        eng._sched = []
        eng.set_click(None)
        for m in getattr(self, "_play_midis", set()):
            self._q.put(Event("off", int(m), 0, 0.0, -1))
        import sounddevice as sd

        try:
            sd.stop()  # also stop neural render playback
        except Exception:
            pass
        return True

    def vibrato(self, depth01):
        # CC1 and the knob control held-note depth and determine the next note's articulation.
        self._live_vib = float(depth01)
        self._q.put(Event("vibrato", -1, 0, float(depth01), -1))
        return True

    # ---- Live playing with a behavior library ----
    def set_live_behavior(self, name=None, wait=False):
        """Drive live playing from a behavior library. A key press retrieves a trajectory by (pitch, previous note, label)
        and its control stream drives the Voice. The duration is unknown at key down, so it follows recent note lengths
        (starting from the library median); the last frame holds until key up. An empty name turns this off and returns
        to the rule path (GestureInterpreter).
        Loading and warm-up (about 3 s the first time: imports, checkpoint, JIT) run on a background thread and key
        presses use the rule path until ready. Poll `live_behavior_status()`, or pass wait=True to block (for tests)."""
        name = str(name or "").strip()
        self._live_ready = False
        self._live_error = None
        if not name:
            self._live_behavior = None
            return {"ok": True, "name": None, "ready": True}
        self._live_behavior = name

        def _warm():
            import numpy as np

            try:
                nn, env = self._neural().resolve_behavior(name)  # same resolver as NeuralTake.render
                if hasattr(nn, "clone"):
                    nn = nn.clone()  # keep last_idx separate from offline rendering (MIDI thread vs UI thread)
                feats = getattr(nn, "features", None)
                med = float(np.median(feats[:, 1])) if feats is not None and len(feats) else 0.5
                self._live_src = (nn, env)
                self._live_dur = min(2.0, max(0.25, med))  # duration prior: library median, then an EMA of played notes
                self._live_on_t = {}
                self._live_ctl(60, 100, "pluck", -1)  # warm-up: imports and JIT for retrieval and filtering
                self._live_ctl(62, 100, "legato", 60)
                with self._state_lock:
                    if self._live_behavior == name:  # still the selected library
                        self._live_ready = True
            except Exception as e:
                with self._state_lock:
                    self._live_error = f"behavior {name!r} unusable: {str(e)[:60]}"
                    if self._live_behavior == name:
                        self._live_behavior = None

        t = threading.Thread(target=_warm, daemon=True, name="live-behavior-warmup")
        t.start()
        if wait:
            t.join()
            if self._live_error:
                return {"ok": False, "msg": self._live_error}
            return {"ok": True, "name": name, "ready": True, "dur_prior": round(self._live_dur, 3)}
        return {"ok": True, "name": name, "ready": False}

    def live_behavior_status(self):
        return {
            "name": getattr(self, "_live_behavior", None),
            "ready": bool(getattr(self, "_live_ready", False)),
            "error": getattr(self, "_live_error", None),
        }

    def _live_art_label(self, art, prev):
        """Label for a live note: slide from the gesture decision; vibrato if the latest vibrato depth (knob or CC1) is >0.15;
        otherwise plain."""
        if art == "slide" and prev >= 0:
            return 2
        from neural.neural_take import UI_FIXED_PITCH_BEHAVIORS

        if getattr(self, "_live_behavior", None) in UI_FIXED_PITCH_BEHAVIORS:
            return 0  # a glass cannot vibrato (see UI_FIXED_PITCH_BEHAVIORS)
        depth = getattr(self, "_live_vib", None)
        if depth is None:
            depth = float(self.params.get("vibdepth", 0.0))
        return 1 if depth > 0.15 else 0

    def _live_ctl(self, midi, vel, art, prev, *, label=None):
        """Build Voice.drive arguments, including a sustain cycle for the vibrato tail.
        With a previous note (legato/slide), retrieve a two-note phrase and keep the second note's frames, so retrieval
        sees a note change inside a phrase. Otherwise retrieve a single note (phrase-start attack)."""
        import numpy as np

        from neural.perform import FPS, control_from_behavior
        from runtime.engine import loud_to_amp

        nn, env = self._live_src
        # Retrieval duration: EMA of recent notes, at least 0.8 s. Short notes lose nothing when key release cuts them,
        # and long notes get enough trajectory. A stable final vibrato cycle can loop until key release.
        dur = max(0.8, float(self._live_dur))
        art_i = self._live_art_label(art, prev) if label is None else label
        score = []
        if prev >= 0 and art in ("slide", "legato"):
            score.append({"midi": int(prev), "dur": 0.2, "art": 0})
        # 0.12 s extra, so cutting at dur drops the phrase-end bow release. With the vibrato depth (knob or CC1) down,
        # the note is straight: the player asked for no vibrato, so it is not left to the library.
        score.append({"midi": int(midi), "dur": dur + 0.12, "art": art_i, "straight": art_i == 0})
        if getattr(self, "_live_follow", True):
            # At key down nobody knows this is the last note of a phrase. Without a following note the query says
            # "a phrase of one note", and the nearest library entries are the few isolated notes, the same ones for
            # every pitch and rarely with vibrato. A placeholder after it makes the query "a note inside a phrase".
            score.append({"midi": int(midi), "dur": 0.3, "art": 0})
        from neural.neural_take import UI_BEHAVIOR_ATTACK_S

        f0, loud = control_from_behavior(
            score, nn, pitch_glide=False, envelope=env,
            traj_gain=float(getattr(self, "_live_gain", 1.0)),
            preserve_vibrato_rate=True,
            sustain_anchor=True,
            attack_s=UI_BEHAVIOR_ATTACK_S.get(self._live_behavior) if not (prev >= 0 and art in ("slide", "legato")) else None,  # a fresh attack only
        )[:2]
        f0 = f0.numpy()[0, :, 0].astype(np.float64)
        loud = loud.numpy()[0, :, 0].astype(np.float64)
        if prev >= 0 and art in ("slide", "legato"):
            start = int(0.2 * FPS) - 5  # second note's start in the control stream (minus the 20 ms crossfade overlap)
            f0, loud = f0[start:], loud[start:]
        keep = max(8, int(dur * FPS))
        f0, loud = f0[:keep], loud[:keep]
        f0_nom = 440.0 * 2.0 ** ((int(midi) - 69) / 12.0)
        if art_i == 1:
            from neural.vibrato_retime import prepare_live_loop

            f0, loop = prepare_live_loop(f0, f0_nom, FPS)
            if loop is not None:
                return np.ascontiguousarray(f0), loud_to_amp(loud), float(FPS), None, None, loop
        # A held final frame must be on pitch when handing off to the fallback LFO.
        r = min(len(f0), int(0.1 * FPS))
        if r > 1:
            w = np.linspace(0.0, 1.0, r)
            f0[-r:] = np.exp(np.log(f0[-r:]) * (1.0 - w) + np.log(f0_nom) * w)

        return np.ascontiguousarray(f0), loud_to_amp(loud), float(FPS)

    # ---- Knobs (called from JS) ----
    def set_param(self, name, value):
        """Apply a knob to the engine in real time.
        master/noise/vibrate/vibdepth/brightness/artint set scalars that take effect immediately.
        strum/gsens change the gesture interpreter's durations. pick reshapes the attack grain, so it triggers a debounced rebuild."""
        from synth.voice import set_articulation_intensity, set_tone_tilt

        v = float(value)
        self.params[name] = v
        eng = self.engine
        if name == "master":
            eng.master_gain = max(0.0, v * 1.4)  # output multiplier (see process_block)
        elif name == "noise":
            if eng.instrument is not None:  # the Voice reads noise_level every block
                eng.instrument.noise_level = v
        elif name == "vibrate":
            eng.vib_rate_hz = 2.0 + v * 8.0  # 2 to 10 Hz
        elif name == "vibdepth":
            eng.vib_max_cents = v * 80.0
            self._live_vib = v
            # Update held notes as well as the label used for subsequent attacks.
            self._q.put(Event("vibrato", -1, 0, v, -1))
        elif name == "brightness":
            set_tone_tilt((v - 0.5) * 12.0)  # ±6 dB/oct, matches the UI label
        elif name == "artint":
            set_articulation_intensity(v * 2.0)  # knob 0.5 gives the default intensity, 1.0 doubles friction and dips
            # With a behavior library the same knob is the trajectory strength (traj_gain) for the keys and the piano
            # roll: 0.5 plays the library as recorded, 1.0 doubles its pitch and loudness movement, 0.15 and below
            # leaves 30% of it. Same range as the web panel's INTENSITY (0.3 to 2.0).
            self._live_gain = min(2.0, max(0.3, v * 2.0))
        elif name == "strum":
            self._gi.strum_spread = (8.0 + v * 70.0) / 1000.0  # string-to-string offset 8 to 78 ms (same formula as the UI)
        elif name == "gsens":
            glide = (20.0 + v * 80.0) / 1000.0  # legato glide 20 to 100 ms (same formula as the UI)
            self._gi.legato_dur = glide
            self._gi.slide_dur = glide * 2.2  # keep the default 130/60 ratio
            self._gi.slide_dur_min = glide * 0.9
        elif name == "pick":
            self._rebuild_instrument_later()
        return True

    def _swap_instrument(self, inst, snap):
        """Put a newly loaded or captured timbre into the engine and record its snapshot, as one step. A debounced
        rebuild that started from the previous snapshot then finds a newer generation and does not overwrite it."""
        with self._state_lock:
            self._inst_gen += 1
            self._last_snap = snap
            self.engine.set_instrument(inst)

    def _rebuild_instrument(self):
        """Rebuild the instrument from the current snapshot and pick/noise knobs, then hot swap (the attack grain is shaped at build time).

        Runs on a timer thread about 60 ms after a Pick change. A timbre loaded meanwhile wins: it was built with the
        current Pick value already. Without that check, restoring a session (knobs first, then the timbre) could leave
        the engine on the instrument this rebuild started from, the default tone, under the restored timbre's name."""
        from snapshot import load_snapshot
        from synth.instrument import build_instrument

        with self._state_lock:
            gen = self._inst_gen
            snap = self._last_snap
        snap = snap or load_snapshot(str(self._default_path))
        tex = bool((snap.get("meta", {}) or {}).get("texture"))
        inst = build_instrument(
            snap, noise_level=0.6 if tex else 0.02, pick=float(self.params.get("pick", 0.5))
        )
        self._balance(inst)
        if not tex and "noise" in self.params:
            inst.noise_level = float(self.params["noise"])
        with self._state_lock:
            if gen != self._inst_gen:
                return  # a newer timbre arrived while this was building
            self.engine.set_instrument(inst)

    def _rebuild_instrument_later(self, delay_s=0.06):
        """Dragging a knob sends dozens of events per second; rebuild once, 60 ms after the last one (latest value wins)."""
        t = getattr(self, "_rebuild_timer", None)
        if t is not None:
            t.cancel()
        t = threading.Timer(delay_s, self._rebuild_instrument)
        t.daemon = True
        self._rebuild_timer = t
        t.start()

    def _cancel_strum(self, midi):
        timer = self._pending_strums.pop(midi, None)
        if timer is not None:
            timer.cancel()

    def _later(self, delay_s, ev, record_art=None):
        """Post an engine event after a delay (strum stagger; Timer jitter of about 1 ms is far below the string offsets)."""
        if delay_s <= 0.0:
            self._q.put(ev, record_art)
            return
        def fire():
            with self._key_lock:
                if self._pending_strums.get(ev.note) is t:
                    del self._pending_strums[ev.note]
                    self._q.put(ev, record_art)

        t = threading.Timer(delay_s, fire)
        self._pending_strums[ev.note] = t
        t.daemon = True
        t.start()

