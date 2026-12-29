"""Quill app bridge: UI events -> real-time engine (runtime/engine).

The MIDI router and WebView workers prepare gestures and trained attacks.
The sounddevice callback consumes queued events, mixes voices and limits output.
Device, neural rendering, capture, export and session methods live in mixins.
"""

from __future__ import annotations

import queue
import sys
import threading
import time
from pathlib import Path
from time import perf_counter_ns

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from runtime.engine import Event  # noqa: E402
from runtime.gesture import GestureInterpreter  # noqa: E402
from ui.bridge_capture import BridgeCaptureMixin  # noqa: E402
from ui.bridge_device import BridgeDeviceMixin  # noqa: E402
from ui.bridge_export import BridgeExportMixin, _spectral_controls  # noqa: E402
from ui.bridge_neural import BridgeNeuralMixin  # noqa: E402
from ui.bridge_session import BridgeSessionMixin  # noqa: E402

DEFAULT_SNAPSHOT = ROOT / "assets" / "snapshots" / "synth_pad.npz"  # warm sustained pad, default timbre at startup
USER_TONES = ROOT / "assets" / "user_tones"  # user-saved captured tones (.npz)


class _RecQueue:
    """Feed the audio engine while keeping a separate event log for the roll.

    Recording reads the log under the lock. The audio callback consumes the
    queue directly, without waiting for a recording snapshot.
    """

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


_arrival = threading.local()


def _gesture_time(bridge):
    """Use MIDI arrival, including a zero timestamp, before background work."""
    mode = getattr(bridge, "_technique_mode", "") or ""
    if mode == "inflect" or mode.startswith("label_"):
        stamp = getattr(_arrival, "stamp", None)
        if stamp is not None and getattr(_arrival, "owner", None) is bridge:
            return stamp
    return time.perf_counter()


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
        self._switches = set()
        if getattr(bridge, "_technique_mode", None) in ("label_chain", "label_context", "label_evolution", "label_factor61", "label_intent60", "label_grace60", "label_shape59", "label_course", "label_residual", "label_residual_context", "label_stable", "label_contour56"):
            # Prepare the worker on connection, outside the CoreMIDI callback.
            self._ensure_worker()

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
            router, ev, arrival = cls._jobs.get()
            _arrival.owner, _arrival.stamp = router._b, arrival
            try:
                router._handle(ev)
            except Exception:
                router.error_flag = True  # a bad event must not stop MIDI handling
            finally:
                _arrival.owner = _arrival.stamp = None
                cls._jobs.task_done()

    def put(self, ev):
        arrival = time.perf_counter()
        self._ensure_worker()
        self._jobs.put((self, ev, arrival))

    def flush(self):
        """Block until every queued event has been handled."""
        self._jobs.join()

    def _handle(self, ev):
        # Only the opt-in external MIDI mode reserves notes 0..5. Consume the
        # matching release even if the player changes modes while holding it.
        if ev.kind == "off" and ev.note in self._switches:
            self._switches.discard(ev.note)
            return
        if ev.kind == "on" and 0 <= ev.note < 6 and getattr(self._b, "_technique_mode", "") == "label_keys":
            from desktop.techniques import KEY_LABELS
            with self._b._key_lock:
                if self._b._technique_mode == "label_keys" and ev.note not in self._b._held:
                    self._b._key_label = KEY_LABELS[ev.note]
                    self._switches.add(ev.note)
                    return
        if ev.kind in ("bend", "pedal", "cc") and hasattr(self._b, "_record_input"):
            self._b._record_input(ev.kind, -1, ev.value)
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
        self, snapshot=DEFAULT_SNAPSHOT, noise_level=0.02, *, key_pipeline=None
    ):  # noise layer defaults to 2%, adjustable with the Noise knob
        import numpy as np

        from desktop.key_meter import KeyMeter
        from snapshot import load_snapshot
        from synth.instrument import build_instrument
        from ui.performance_take import RecordingEngine

        self._key_meter = KeyMeter()
        self._key_pipeline = key_pipeline
        self._state_lock = threading.Lock()
        self._plan_lock = threading.Lock()
        self._plan_take = 0
        self._click_take = 0
        self._key_lock = threading.Lock()
        self._pending_strums = {}
        self._q = _RecQueue()  # recording proxy queue shared by all note sources
        snap = load_snapshot(str(snapshot))
        inst = build_instrument(snap, noise_level=noise_level)
        # the default timbre's steady energy is the reference level for captured tones
        self._ref_energy = float(np.sqrt((np.asarray(inst.H_steady, np.float64) ** 2).sum())) or 0.3
        from ui.studio_instant import configure_pick

        self.engine = RecordingEngine(inst, eval_mode=False)
        configure_pick(self.engine)
        self._trained = None
        self._timbre_request = 0
        self._page_selection = 0
        self.params = {}
        self._running = False
        self._midi = None
        self._default_path = Path(snapshot)  # default timbre snapshot
        self._last_snap = None  # most recently captured/loaded snapshot (for saving)
        self._inst_gen = 0  # bumped by every timbre swap (_swap_instrument); a debounced rebuild checks it before it lands
        self._last_centroid = 6.0
        self._gi = GestureInterpreter()  # single source of thresholds and durations (legato_max_st, velocity -> slide speed, ...)
        self._held = []  # keys currently held live (in press order)
        from desktop.performance_options import KEY_FLAGS

        for flag in KEY_FLAGS:
            setattr(self, "_" + flag, False)
        self._technique_mode = "off"
        self._live_player = None
        self._live_generation = 0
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
        if len(self._onsets) >= self._gi.strum_min and not (
            self._expressive_keys and self._live_player is not None
            and (len(set(self._held)) < self._gi.strum_min - 1 or midi in self._held)
        ):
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
            for timer, _, _ in self._pending_strums.values():
                timer.cancel()
            self._pending_strums.clear()

    # ---- Performance (called from JS / MIDI) ----
    def performance_status(self):
        """Rolling trained-key costs and the engine's cumulative short-buffer counter."""
        return self._key_meter.snapshot(self.engine.short_loops)

    def _record_input(self, kind, key, value):
        rec = getattr(self.engine, "recording", None)
        if rec is not None:
            stamp = _arrival.stamp if getattr(_arrival, "owner", None) is self else time.perf_counter()
            rec.events.append((stamp, kind, int(key), float(value)))

    def note_on(self, midi, vel=100, art="auto", prev=-1):
        """art="auto" (live playing) classifies the note with gesture.py rules; an explicit art (piano-roll playback) is used as given.
        Returns the articulation, which the UI shows on its label."""
        midi = int(midi)
        with self._key_lock:
            self._record_input("on", midi, vel)
            self._cancel_strum(midi)
            if self._key_pipeline is None:
                return self._press_key(midi, int(vel), art, int(prev))
            held, onsets = self._held.copy(), self._onsets.copy()
            history = getattr(self._live_player, "key_history", None)
            try:
                return self._press_key(midi, int(vel), art, int(prev))
            except Exception:
                self._held, self._onsets = held, onsets
                if self._live_player is not None:
                    self._live_player.key_history = history
                raise

    def _begin_timbre(self, selection):
        """Order both Instant and model loads by the original click, not thread start."""
        with self._state_lock:
            if selection is not None:
                if selection <= self._page_selection:
                    return None
                self._page_selection = selection
            self._timbre_request += 1
            return self._timbre_request

    def load_trained_timbre(self, instrument, resonance=True, expressive_detail=True, noise_mode="balanced", coupled=True, register=True, dynamic=True, acoustic=True, span=True, continuous=True, contrast=True, selection=None):
        """Load the original checkpoint once. Slow requests never replace a newer selection."""
        from desktop.trained_keys import TrainedKeys

        ticket = self._begin_timbre(selection)
        if ticket is None:
            return {"ok": False, "msg": "Another timbre was selected"}
        try:
            model = TrainedKeys(instrument, self.engine.sr, resonance=resonance,
                                noise_mode=noise_mode if expressive_detail else "original", coupled=coupled, register=register, dynamic=dynamic, acoustic=acoustic, span=span, continuous=continuous, contrast=contrast)
            model.expressive_detail = bool(expressive_detail and resonance and model.detail)
        except Exception as exc:
            return {"ok": False, "msg": f"Could not load DDSP: {str(exc)[:120]}"}
        with self._state_lock:
            if ticket != self._timbre_request:
                return {"ok": False, "msg": "Another timbre was selected"}
            if self._protect_timbre:
                try:
                    model.calibrate_excitation()
                except Exception as exc:
                    return {"ok": False, "msg": f"DDSP calibration failed: {str(exc)[:120]}"}
            model.modal_enabled = self._modal_response
            self._trained = model
        return {"ok": True, "trained": True, "capture_spectrum": getattr(model,"capture_spectrum",None) is not None, "matched": model.match, "native": getattr(model, "native", ""), "name": instrument, "disp": instrument.split(":")[-1]}

    def _press_key(self, midi, vel, art, prev):
        automatic = art == "auto"
        if automatic:
            art, frm = self._classify(midi)
            if prev < 0:
                prev = frm  # slide/legato starts from the held note
            if midi in self._held:
                self._held.remove(midi)
            self._held.append(midi)
        trained = getattr(self, "_trained", None)
        if trained is not None:
            from desktop.performance import play_key, recorded_art

            started_ns = perf_counter_ns()
            now = _gesture_time(self)
            plan = None
            recorded = getattr(self._key_pipeline, "use_recorded_techniques", True)
            labeled = recorded and getattr(self, "_technique_mode", "").startswith("label_")
            if labeled:
                from desktop.labels import choose_label
                request = None if automatic else {
                    "vibrato": "vibrato", "slide": "slide", "legato": "legato",
                }.get(art, "plain")
                plan = choose_label(self, midi, vel, prev, art, now, request)
            elif recorded and automatic and getattr(self, "_technique_mode", "off") in ("interpret", "perform", "inflect"):
                from desktop.technique_policy import interpret
                plan = interpret(self, midi, prev, art, now)
            if plan is not None:
                decision, _, source = plan
                if source >= 0 and (prev >= 0 or decision.join is not None or decision.slide is not None):
                    prev = source
                    art = "slide" if decision.slide is not None else "legato"
                elif labeled and source < 0:
                    art = "pluck"
                elif art == "slide":
                    art = "legato"
                # Let the independent technique path supply measured vibrato once.
                label = 2 if decision.slide is not None else 0
            else:
                if recorded and automatic:
                    art = recorded_art(self, art, midi, prev, now)
                label = self._live_art_label(art, prev)
            note = play_key(self, trained, midi, vel, art, prev, label, now,
                            getattr(self, "_live_ready", False), plan=plan)
            if plan is not None and decision.wave is not None and label != 2:
                label = 1
            # In Solo a detached reattack still retires the previous voice.
            joined = prev >= 0 and (art in ("slide", "legato") or (labeled and plan is not None))
            ev = Event("ctl_legato" if joined else "ctl", midi, vel, note, prev if joined else -1)
            recorded_articulation = "vibrato" if label == 1 else art
            spread = getattr(getattr(self.engine, "shape", None), "spread", 0.)
            if automatic and art == "strum" and spread and len(self._onsets) >= 2:
                # No look-ahead: only stagger notes after a cluster is recognized.
                due = self._onsets[0] + (len(self._onsets)-1)*.078*spread
                self._later(due - time.perf_counter(), ev, recorded_articulation)
            else:
                self._q.put(ev, recorded_articulation)
            self._key_meter.queued(started_ns, note, self.engine.sr)
            if labeled and plan is not None and label == 1 and decision.manual:
                return "vibrato"
            return art
        if getattr(self, "_live_behavior", None) and getattr(self, "_live_ready", False):
            return self._note_on_live(midi, vel, art, prev)
        if art == "slide" and prev >= 0:
            self._q.put(Event("slide", midi, vel, self._gi._slide_dur(vel), prev))  # velocity -> slide speed
        elif art == "legato" and prev >= 0:
            self._q.put(Event("legato", midi, vel, self._gi.legato_dur, prev))
        elif art == "strum" and len(self._onsets) >= 2:
            from ui.studio_instant import StrumOn
            self._later(self._strum_delay(), StrumOn("on", midi, vel, 0.0, -1))
        else:
            self._q.put(Event("on", midi, vel, 0.0, -1))  # pluck: normal attack
        return art

    def _note_on_live(self, midi, vel, art, prev):
        """Live attack in behavior mode: retrieve a trajectory and send a ctl / ctl_legato event. Falls back to the rule path on failure."""
        label = self._live_art_label(art, prev)
        try:
            from ui.studio_instant import live_curve

            ctl = self._live_ctl(midi, vel, art, prev, label=label)
            ctl = live_curve(ctl, midi, self.params)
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
            self._record_input("off", m, 0)
            pending = self._pending_strums.get(m)
            if pending and pending[1].kind == "off":
                return True
            missed = self._cancel_strum(m)
            if m in self._held:
                self._held.remove(m)
            release = Event("off", m, 0, 0.0, -1)
            if missed:
                # A short chord ended before this string sounded. Play it now
                # and leave a brief attack before releasing it. A same-key
                # re-press flushes the pending release under the same lock.
                ev, label = missed
                self._q.put(ev, label)
                self._later(.045, release)
            else:
                self._q.put(release)
            if self._expressive_keys and self._live_player is not None:
                self._live_player.release(m, _gesture_time(self))
            t_on = getattr(self, "_live_on_t", {}).pop(m, None)
            if t_on is not None:
                d = time.perf_counter() - t_on
                if 0.05 < d < 4.0:
                    self._live_dur = 0.6 * float(self._live_dur) + 0.4 * d
        return True

    # ---- Piano-roll playback: sample-accurate engine scheduling on the click's clock ----
    def play_notes(self, notes, bpm=120.0, metro=False, bpb=4, take=None):
        """Write the whole phrase into engine._sched (absolute sample times, consumed per block by the audio callback).
        notes: [{midi,start(seconds),len,vel,art}]. With metro=True the click starts on the same sample as the first note."""
        with self._plan_lock:
            take = self._plan_take + 1 if take is None else int(take)
            if take <= self._plan_take:
                return False
            self._plan_take = take
        eng = self.engine
        sr = eng.sr
        base = int(getattr(eng, "_stream_samples", 0)) + int(0.05 * sr)  # 50 ms start-up margin
        plan, midis = [], set()
        for t, kind, m, v, value, note2 in self._gi.notes_to_events(notes):
            plan.append((base + int(t * sr), Event(kind, m, v, value, note2)))
            midis.add(m)
        plan.sort(key=lambda x: x[0])
        with self._plan_lock:
            if take != self._plan_take:
                return False
            self._clear_plan()
            self._play_midis = midis
            eng._sched_i = 0
            eng._sched = plan
            if take >= self._click_take:
                self._click_take = take
                if metro:
                    eng.set_click(float(bpm), accent=int(bpb), start=base)
                else:
                    eng.set_click(None)
        return True

    def stop_playback(self, take=None):
        """Cancel pending events and renders, release all scheduled notes and turn off the click."""
        from .playback import playback

        with self._plan_lock:
            number = max(self._click_take, self._plan_take) + 1 if take is None else int(take)
            if number >= self._plan_take:
                self._plan_take = number
                self._clear_plan()
            if number >= self._click_take:
                self._click_take = number
                self.engine.set_click(None)
        playback.stop(take)
        return True

    def _clear_plan(self):
        self.engine._sched = []
        for m in getattr(self, "_play_midis", set()):
            self._q.put(Event("off", int(m), 0, 0.0, -1))
        self._play_midis = set()

    def set_roll_click(self, bpm, bpb, take):
        with self._plan_lock:
            if take < self._click_take:
                return False
            self._click_take = take
            return self.click_on(bpm, bpb) if bpm is not None else self.click_off()

    def vibrato(self, depth01):
        # CC1 and the knob control held-note depth and determine the next note's articulation.
        self._live_vib = float(depth01)
        self._q.put(Event("vibrato", -1, 0, float(depth01), -1))
        return True

    # ---- Live playing with a behavior library ----
    def set_technique_mode(self, mode):
        from desktop.techniques import MODES
        if mode not in MODES:
            return {"ok": False, "mode": self._technique_mode}
        if mode in ("label_chain", "label_context", "label_evolution", "label_factor61", "label_intent60", "label_grace60", "label_shape59", "label_course", "label_residual", "label_residual_context", "label_stable", "label_contour56"):
            # Resolve the previously lazy first-key dependencies before playing.
            from desktop import identity, key_detail, receiver  # noqa: F401
        with self._key_lock:
            if mode != self._technique_mode and self._live_player is not None:
                self._live_player.reset()
            if mode != self._technique_mode:
                self._key_label = "auto"
            self._technique_mode = mode
            return {"ok": True, "mode": mode}

    def _reset_sequence_motion(self):
        for name in ("choice69", "sequence70"):
            policy = getattr(self._live_player, name, None)
            if policy is not None:
                policy.reset()

    def set_context_response(self, enabled):
        with self._key_lock:
            self._context_response = bool(enabled)
            return {"ok": True, "enabled": self._context_response}
    def set_breath_response(self, enabled):
        with self._key_lock:
            self._breath_response = bool(enabled)
            return {"ok": True, "enabled": self._breath_response}
    def set_target_response(self, enabled):
        with self._key_lock:
            self._target_response = bool(enabled)
            return {"ok": True, "enabled": self._target_response}

    def set_position_response(self, enabled):
        with self._key_lock:
            self._position_response = bool(enabled)
            return {"ok": True, "enabled": self._position_response}
    def set_structure_response(self, enabled):
        with self._key_lock:
            self._structure_response = bool(enabled)
            return {"ok": True, "enabled": self._structure_response}
    def set_trajectory86(self, enabled):
        with self._key_lock:
            self._trajectory86 = bool(enabled)
            return {"ok": True, "enabled": self._trajectory86}

    def set_evidence87(self, enabled):
        with self._key_lock:
            self._evidence87 = bool(enabled)
            return {"ok": True, "enabled": self._evidence87}

    def set_sequence88(self, enabled):
        with self._key_lock:
            self._sequence88 = bool(enabled)
            return {"ok": True, "enabled": self._sequence88}

    def set_phrase85(self, enabled):
        with self._key_lock:
            self._phrase85 = bool(enabled)
            return {"ok": True, "enabled": self._phrase85}

    def set_touch84(self, enabled):
        with self._key_lock:
            self._touch84 = bool(enabled)
            return {"ok": True, "enabled": self._touch84}

    def set_profile83(self, enabled):
        with self._key_lock:
            self._profile83 = bool(enabled)
            return {"ok": True, "enabled": self._profile83}

    def set_decision82(self, enabled):
        with self._key_lock:
            self._decision82 = bool(enabled)
            return {"ok": True, "enabled": self._decision82}

    def set_technique81(self, enabled):
        with self._key_lock:
            self._technique81 = bool(enabled)
            return {"ok": True, "enabled": self._technique81}

    def set_flow_response(self, enabled):
        with self._key_lock:
            self._flow_response = bool(enabled)
            return {"ok": True, "enabled": self._flow_response}

    def set_support_response(self, enabled):
        with self._key_lock:
            self._support_response = bool(enabled)
            return {"ok": True, "enabled": self._support_response}

    def set_modal_response(self, enabled):
        with self._state_lock:
            self._modal_response = bool(enabled)
            if self._trained is not None:
                self._trained.modal_enabled = self._modal_response
            return {"ok": True, "enabled": self._modal_response}

    def set_nonlinear_response(self, enabled):
        with self._key_lock:
            if self._nonlinear_response != bool(enabled):
                self._reset_sequence_motion()
            self._nonlinear_response = bool(enabled)
            return {"ok": True, "enabled": self._nonlinear_response}



    def set_response_control(self, enabled):
        with self._key_lock:
            if self._response_control != bool(enabled):
                self._reset_sequence_motion()
            self._response_control = bool(enabled)
            return {"ok": True, "enabled": self._response_control}


    def set_sequence_motion(self, enabled):
        with self._key_lock:
            if self._sequence_motion != bool(enabled):
                self._reset_sequence_motion()
            self._sequence_motion = bool(enabled)
            return {"ok": True, "enabled": self._sequence_motion}

    def set_action_choice(self, enabled):
        with self._key_lock:
            if self._action_choice != bool(enabled):
                self._reset_sequence_motion()
            self._action_choice = bool(enabled)
            return {"ok": True, "enabled": self._action_choice}

    def set_energy_motion(self, enabled):
        with self._key_lock:
            if self._energy_motion != bool(enabled):
                self._reset_sequence_motion()
            self._energy_motion = bool(enabled)
            return {"ok": True, "enabled": self._energy_motion}

    def set_motion_paths(self, enabled):
        with self._key_lock:
            if self._motion_paths != bool(enabled) and self._live_player is not None:
                self._live_player.action_credit = None
            self._motion_paths = bool(enabled)
            return {"ok": True, "enabled": self._motion_paths}


    def set_resonant_actions(self, enabled):
        with self._key_lock:
            if self._resonant_actions != bool(enabled) and self._live_player is not None:
                self._live_player.action_credit = None
            self._resonant_actions = bool(enabled)
            return {"ok": True, "enabled": self._resonant_actions}

    def set_held_actions(self, enabled):
        with self._key_lock:
            if self._held_actions != bool(enabled) and self._live_player is not None:
                self._live_player.action_credit = None
            self._held_actions = bool(enabled)
            return {"ok": True, "enabled": self._held_actions}

    def set_portable_behavior(self, enabled):
        with self._key_lock:
            self._portable_behavior = bool(enabled)
            return {"ok": True, "enabled": self._portable_behavior}

    def set_capture_response(self, enabled):
        with self._key_lock:
            self._capture_response = bool(enabled)
            return {"ok": True, "enabled": self._capture_response}

    def set_timbre_protection(self, enabled):
        """Subsequent DDSP key-downs take a snapshot of this setting."""
        with self._state_lock:
            if enabled and self._trained is not None:
                try:
                    self._trained.calibrate_excitation()
                except Exception as exc:
                    return {"ok": False, "msg": f"DDSP calibration failed: {str(exc)[:120]}"}
            self._protect_timbre = bool(enabled)
            return {"ok": True, "enabled": self._protect_timbre}

    def set_articulation(self, enabled):
        """Opt in without changing the receiver or the underlying asset."""
        with self._key_lock:
            self._articulation = bool(enabled)
            if self._live_player is not None:
                self._live_player.reset()
            return {"ok": True, "enabled": self._articulation}

    def set_receiver_response(self, enabled, habits=False):
        """Adapt the selected gesture to the receiving DDSP voice."""
        with self._key_lock:
            self._receiver_response = bool(enabled)
            self._habits = self._receiver_response and bool(habits)
            if self._live_player is not None:
                self._live_player.reset()
            return {"ok": True, "enabled": self._receiver_response, "habits": self._habits}

    def set_player_response(self, enabled):
        """Use a capture-specific response on top of phrase memory."""
        with self._key_lock:
            self._player_response = bool(enabled)
            if self._live_player is not None:
                self._live_player.reset()
            return {"ok": True, "enabled": self._player_response}

    def set_phrase_memory(self, enabled):
        """A preference. The loaded capture determines availability."""
        with self._key_lock:
            self._phrase_memory = bool(enabled)
            if self._live_player is not None:
                self._live_player.reset()
            return {"ok": True, "enabled": self._phrase_memory}

    def set_learned_behavior(self, enabled):
        """Only active for Solo + expressive Follow take + detailed Native voices."""
        with self._key_lock:
            self._learned_behavior = bool(enabled)
            if self._live_player is not None:
                self._live_player.reset()
        return {"ok": True, "enabled": self._learned_behavior}

    def set_follow_take(self, enabled):
        """Enabling again restarts the phrase on the next key."""
        with self._key_lock:
            self._follow_take = bool(enabled)
            if self._live_player is not None:
                self._live_player.reset()
            return {"ok": True, "enabled": self._follow_take}

    def set_expressive_keys(self, enabled):
        """Change the next live note only. No transport or piano-roll changes."""
        with self._key_lock:
            self._expressive_keys = bool(enabled)
            if self._live_player is not None:
                self._live_player.reset()
        return {"ok": True, "enabled": self._expressive_keys, "available": self._live_player is not None}

    def set_live_behavior(self, name=None, wait=False):
        """Drive live playing from a behavior library. A key press retrieves a trajectory by (pitch, previous note, label)
        and its control stream drives the Voice. The duration is unknown at key down, so it follows recent note lengths
        (starting from the library median); the last frame holds until key up. An empty name turns this off and returns
        to the rule path (GestureInterpreter).
        Loading and warm-up (about 3 s the first time: imports, checkpoint, JIT) run on a background thread and key
        presses use the rule path until ready. Poll `live_behavior_status()`, or pass wait=True to block (for tests)."""
        name = str(name or "").strip()
        with self._key_lock:
            self._live_generation += 1
            generation = self._live_generation
            self._live_ready = False
            self._live_error = None
            self._live_player = None
            self._roll_template = None
            self._live_behavior = name or None
        if not name:
            return {"ok": True, "name": None, "ready": True}

        def _warm():
            import copy

            import numpy as np

            try:
                nn, env = self._neural().resolve_behavior(name)  # same resolver as NeuralTake.render
                if hasattr(nn, "clone"):
                    nn = nn.clone()  # keep last_idx separate from offline rendering (MIDI thread vs UI thread)
                feats = getattr(nn, "features", None)
                med = float(np.median(feats[:, 1])) if feats is not None and len(feats) else 0.5
                # Build on a private copy. Slow loads must never overwrite a newer selection.
                staging = copy.copy(self)
                staging._live_src = (nn, env)
                staging._live_behavior = name
                staging._live_dur = min(2.0, max(0.25, med))
                staging._expressive_keys = False
                staging._live_ctl(60, 100, "pluck", -1)
                staging._live_ctl(62, 100, "legato", 60)
                player = None
                if hasattr(nn, "_pool_and_dist") and nn.trajectories.shape[1] >= 4:
                    from desktop.live_behavior import LiveBehavior

                    player = LiveBehavior(nn, env, name)
                    player.controls(60, 100, "pluck", -1, 0, 1.0, 0.0)
                    player.controls(62, 90, "legato", 60, 1, 1.0, 0.3)
                    player.reset()
                # Capture a clean graph before publishing this generation. A roll
                # can then fork outside the live lock, even during a held key.
                template = player.fork() if player is not None else None
                with self._key_lock:
                    if self._live_generation != generation:
                        return
                    self._live_src = staging._live_src
                    self._live_dur = staging._live_dur
                    self._live_on_t = {}
                    self._roll_template = template
                    self._live_player = player
                    self._live_ready = True
            except Exception as e:
                with self._key_lock:
                    if self._live_generation != generation:
                        return
                    self._live_error = f"behavior {name!r} unusable: {str(e)[:60]}"
                    if self._live_behavior == name:
                        self._live_behavior = None

        t = threading.Thread(target=_warm, daemon=True, name="live-behavior-warmup")
        t.start()
        if wait:
            t.join()
            if generation != self._live_generation:
                return {"ok": False, "msg": "Another behavior was selected"}
            if self._live_error:
                return {"ok": False, "msg": self._live_error}
            return {"ok": True, "name": name, "ready": True, "dur_prior": round(self._live_dur, 3)}
        return {"ok": True, "name": name, "ready": False}

    def live_behavior_status(self):
        phrase = getattr(self._live_player, "phrase", None)
        return {
            "phrase_notes": len(phrase.order) if phrase is not None else 0,
            "techniques": getattr(getattr(self._live_player, "techniques", None), "summary", {}),
            "articulation_ready": getattr(self._live_player, "interpretation", None) is not None,
            "habits_ready": getattr(self._live_player, "habits", None) is not None,
            "response_ready": getattr(self._live_player, "response", None) is not None,
            "memory_ready": getattr(self._live_player, "memory", None) is not None,
            "learned_rows": len(model.rows) if (model := getattr(self._live_player, "model", None)) is not None else 0,
            "expressive": self._expressive_keys and self._live_player is not None,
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
            return 0  # Skip automatic vibrato labels for sources marked as fixed pitch.
        depth = getattr(self, "_live_vib", None)
        if depth is None:
            depth = float(self.params.get("vibdepth", 0.0))
        return 1 if depth > 0.15 else 0

    def _live_ctl(self, midi, vel, art, prev, *, label=None, now=None):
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
        if self._expressive_keys and self._live_player is not None:
            ctl = self._live_player.controls(
                midi, vel, art, prev, art_i, float(getattr(self, "_live_gain", 1.0)),
                time.perf_counter() if now is None else now,
                sequential=getattr(self, "_voice_mode", "solo") != "poly" and art != "strum",
                follow_take=self._follow_take,
            )
            if (self._follow_take and art_i == 1 and prev < 0 and art in ("pluck", "vibrato")
                    and getattr(self, "_voice_mode", "solo") != "poly"):
                player = self._live_player
                phrase = getattr(player, "phrase", None)
                if (phrase is not None and len(phrase.order) and player.row == phrase.order[0]
                        and player.bank.features[player.row, 6] == 1):
                    from ui.studio_ddsp import center_pickup
                    # Only the captured motion uses the same frame clock as
                    # this key. A retrieved, retimed note has no safe reference.
                    motion = getattr(player, "motion", {}).get(player.row)
                    if motion is not None:
                        return center_pickup(ctl, midi, reference=motion[0])
            return ctl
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
    def set_output(self, values):
        from ui.bridge_session import clean_session
        from ui.sound_controls import settings

        safe = clean_session({"output": values}).get("output", {})
        self.engine.shape = settings(safe)
        self.engine.monitor_gain = safe.get("monitor", 1.)
        return True

    def set_param(self, name, value):
        """Apply a knob to the engine in real time.
        Offline spectral renders defer updates to the shared brightness and articulation controls.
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
            _spectral_controls.update(set_tone_tilt, (v - 0.5) * 12.0)  # ±6 dB/oct, matches the UI label
        elif name == "artint":
            _spectral_controls.update(set_articulation_intensity, v * 2.0)  # knob 0.5 gives the default intensity, 1.0 doubles friction and dips
            # With a behavior library the same knob is the trajectory strength (traj_gain) for the keys and the piano
            # roll: 0.5 plays the library as recorded, 1.0 doubles its pitch and loudness movement, 0.15 and below
            # leaves 30% of it. Same range as the web panel's INTENSITY (0.3 to 2.0).
            self._live_gain = min(2.0, max(0.3, v * 2.0))
        elif name == "strum":
            self._gi.strum_spread = (8.0 + v * 70.0) / 1000.0  # string-to-string offset 8 to 78 ms (same formula as the UI)
        elif name == "gsens":
            glide = (20.0 + v * 80.0) / 1000.0  # Map glide to 20–100 ms before scaling slide duration.
            self._gi.legato_dur = glide
            self._gi.slide_dur = glide * 2.2  # Approximate the original 130 ms slide to 60 ms glide ratio.
            self._gi.slide_dur_min = glide * 0.9
        elif name == "pick":
            from ui.studio_instant import configure_pick

            configure_pick(eng, v)
            self._rebuild_instrument_later()
        return True

    def _swap_instrument(self, inst, snap, *, ticket=None, noise=None, centroid=None):
        """Put a newly loaded or captured timbre into the engine and record its snapshot, as one step. A debounced
        rebuild that started from the previous snapshot then finds a newer generation and does not overwrite it."""
        with self._state_lock:
            if ticket is not None and ticket != self._timbre_request:
                return False
            if noise is not None:
                self.params["noise"] = noise
                self._last_centroid = centroid
            self._timbre_request += 1
            self._trained = None
            self._inst_gen += 1
            self._last_snap = snap
            self.engine.set_instrument(inst)
            return True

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
        pending = self._pending_strums.pop(midi, None)
        if pending is not None:
            timer, event, label = pending
            timer.cancel()
            if event.kind == "off":
                self._q.put(event)
            else:
                return event, label
        return None

    def _later(self, delay_s, ev, record_art=None):
        """Post an engine event after a delay (strum stagger; Timer jitter of about 1 ms is far below the string offsets)."""
        if delay_s <= 0.0:
            self._q.put(ev, record_art)
            return
        def fire():
            with self._key_lock:
                pending = self._pending_strums.get(ev.note)
                if pending and pending[0] is t:
                    del self._pending_strums[ev.note]
                    self._q.put(ev, record_art)

        t = threading.Timer(delay_s, fire)
        self._pending_strums[ev.note] = (t, ev, record_art)
        t.daemon = True
        t.start()
