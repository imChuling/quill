"""Desktop entry point for python -m desktop.

Each window calls Api through window.pywebview.api. Calls can overlap, so
Api coordinates capture, file dialogs, session revisions and window closure.
QuillBridge owns playback and sends UI updates through the window hooks.
"""

from __future__ import annotations

import sys
import threading
from pathlib import Path

import webview

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))  # when run as a script, put the repo root on the path so ui/, runtime/ etc. import
UI_HTML = ROOT / "web" / "quill.dc.html"  # main window page; needs support.js in the same directory
CAPTURE_HTML = ROOT / "web" / "capture.html"  # standalone capture window


_BEH_ANNOUNCE_LOCK = threading.Lock()


class Api:
    """js_api bridge: the UI calls these Python methods through window.pywebview.api.*."""

    def __init__(self):
        self.bridge = None
        self.err = None
        self.main_window = None  # main window (updates the color card after capture)
        self.capture_window = None  # capture window (only one may be open)
        self._capture_gate = threading.Lock()
        self._closing = False
        self._exporting = False
        self._behavior_lock = threading.Lock()
        self._behavior_revision = 0
        self._behavior_request = None
        self._session_lock = threading.Lock()
        self._saved_revision = 0
        self._last_capture = None
        try:
            from ui.bridge import QuillBridge

            self.bridge = QuillBridge()
            from ui.panel_audio import Meters
            self.bridge.engine.meters = Meters(self.bridge.engine.sr)
            self.bridge.set_expressive_keys(True)
            self.bridge.start()  # open the real-time audio stream (sounddevice)
            self.bridge.on_art = self._push_art  # show external MIDI articulations on the main window label
        except Exception as e:  # keep the window alive even if audio fails to start
            self.err = str(e)
            print("[Api] engine start failed:", e)

    def _push_art(self, art):
        """Forward articulation updates from the MIDI router worker to the WebView."""
        if self.main_window is not None:
            import json

            try:
                self.main_window.evaluate_js(
                    f"window.quillShowArt&&window.quillShowArt({json.dumps(str(art))})"
                )
            except Exception:
                pass

    def note_on(self, midi, vel=110, art="auto", prev=-1):
        """Return the articulation (decided here when art="auto"); the UI shows it on its label."""
        if self.bridge:
            return self.bridge.note_on(midi, vel, art, prev)
        return "pluck"

    def note_off(self, midi):
        if self.bridge:
            self.bridge.note_off(midi)
        return True

    def begin_performance(self):
        from ui.performance_take import Recording

        if not self.bridge:
            return False
        self.bridge.engine.recording = Recording(self.bridge.engine.sr)
        return self.bridge.record_start()

    def finish_performance(self):
        from ui.performance_take import finish

        return finish(self.bridge)

    def play_performance(self, token, take):
        from ui.performance_take import play

        return play(self.bridge, token, take)

    def performance_exists(self, token):
        from ui.performance_take import take_path

        file = take_path(self.bridge, token)
        return file.is_file() and not file.is_symlink()

    def record_start(self):
        if self.bridge:
            self.bridge.record_start()
        return True

    def play_notes(self, notes, bpm=120.0, metro=False, bpb=4, take=None):
        """Piano-roll playback: sample-accurate engine scheduling (notes and click on the same clock)."""
        return self.bridge.play_notes(notes, bpm, metro, bpb, take) if self.bridge else False

    def stop_playback(self, take=None):
        return self.bridge.stop_playback(take) if self.bridge else False

    def play_notes_neural(
        self,
        notes,
        bpm=120.0,
        instrument="violin",
        behavior=None,
        traj_gain=1.0,
        vibrato_source="retrieval",
        randomness=0.3,
        timing=None,
        continuity=None,
        performance="classic",
        dynamics="blend",
        take=None,
    ):
        """Piano-roll playback with a neural timbre. Each note's art sets its articulation (vibrato/slide/plain);
        instrument is the timbre, behavior the style source, traj_gain the trajectory strength."""
        return (
            self.bridge.play_notes_neural(
                notes, bpm, instrument, behavior, traj_gain, vibrato_source, randomness,
                timing, continuity, performance, dynamics, take,
            )
            if self.bridge
            else {"ok": False, "msg": "Engine not started"}
        )

    def reference_notes(self, name):
        if not self.bridge:
            return {"ok": False, "msg": "Engine not started"}
        return self.bridge.reference_notes(name)

    def try_demo(self):
        """One-click preview of the glass timbre with violin behavior. Plays a prerendered WAV if present, else renders it."""
        from pathlib import Path

        demo = Path(__file__).resolve().parent.parent / "assets" / "demos" / "ab_l0ctrl" / "B2b_l0_glass_x_violin_fixed.wav"
        if demo.exists():
            try:
                import soundfile as sf

                from ui.playback import STOPPED, playback

                take = playback.request()
                y, sr = sf.read(str(demo), dtype="float32")
                out = getattr(self.bridge, "_out_dev", None) if self.bridge else None
                if not playback.play(take, y, sr, device=out, monitor=getattr(self.bridge, "engine", None)):
                    return dict(STOPPED)
                return {"ok": True, "source": "demo_wav", "dur": round(len(y) / sr, 2)}
            except Exception:
                pass
        if not self.bridge:
            return {"ok": False, "msg": "Engine not started"}
        notes = [
            {"midi": 72, "start": 0, "len": 0.4, "vel": 100},
            {"midi": 74, "start": 0.5, "len": 0.3, "vel": 90},
            {"midi": 76, "start": 0.9, "len": 0.5, "vel": 95},
            {"midi": 79, "start": 1.5, "len": 0.8, "vel": 100},
            {"midi": 76, "start": 2.5, "len": 0.4, "vel": 85},
            {"midi": 74, "start": 3.0, "len": 0.3, "vel": 80},
            {"midi": 72, "start": 3.4, "len": 1.0, "vel": 100},
        ]
        return self.bridge.play_notes_neural(notes, 120.0, "glass", "violin")

    def list_instruments(self):
        """Neural timbre names available on this machine (the UI's Neural button cycles through them)."""
        if not self.bridge:
            return []
        try:
            return self.bridge.list_instruments()
        except Exception:
            return []

    def list_behavior_sources(self):
        """List available behavior sources (built-in instruments and user-imported libraries)."""
        if not self.bridge:
            return []
        try:
            return self.bridge.list_behavior_sources()
        except Exception:
            return []

    def import_style_wav(self):
        """Pick a WAV in a file dialog, run extract_style and import the result as a behavior source."""
        if not self.bridge:
            return {"ok": False, "msg": "Engine not started"}
        try:
            import webview as wv

            win = self.main_window
            paths = win.create_file_dialog(
                wv.OPEN_DIALOG,
                allow_multiple=False,
                file_types=("Audio (*.wav;*.mp3;*.m4a;*.flac)",),
            )
        except Exception as e:
            return {"ok": False, "msg": str(e)[:60]}
        if not paths:
            return {"ok": False, "msg": "cancelled"}
        p = paths[0] if isinstance(paths, (list, tuple)) else paths
        return self.bridge.import_style_from_wav(p)

    def delete_behavior_source(self, name):
        if not self.bridge:
            return {"ok": False}
        return self.bridge.delete_behavior_source(name)

    def export_take(self, notes, bpm=120.0, fmt="wav", neural_opts=None):
        """Save the selected performance or render the edited score.

        A recorded_id in neural_opts selects a saved performance for either
        file type. Otherwise the score and renderer options drive the export.
        """
        if not self.bridge:
            return {"ok": False, "msg": "Engine not started"}
        # Reserve the save dialog and file publication as one operation.
        # Share the close check with capture, but never hold this gate during I/O.
        with self._capture_gate:
            if self._closing:
                return {"ok": False, "msg": "Window is closing."}
            if self._exporting:
                return {"ok": False, "msg": "An export is in progress. Try again when it finishes."}
            self._exporting = True
        try:
            return self._save_take(notes, bpm, fmt, neural_opts)
        finally:
            with self._capture_gate:
                self._exporting = False

    def _save_take(self, notes, bpm, fmt, neural_opts):
        if not notes and not (isinstance(neural_opts, dict) and neural_opts.get("recorded_id")):
            return {"ok": False, "msg": "Nothing to export. Record or draw notes first."}
        try:
            import webview as wv

            fname = "quill_take." + ("mid" if fmt == "midi" else "wav")
            p = self.main_window.create_file_dialog(wv.SAVE_DIALOG, save_filename=fname)
        except Exception as e:
            return {"ok": False, "msg": str(e)[:50]}
        if not p:
            return {"ok": False, "msg": "cancelled"}
        path = p if isinstance(p, str) else (p[0] if p else None)
        from desktop.exchange import export_new

        return export_new(self.bridge, notes, bpm, fmt, path, neural_opts)

    def choose_midi(self):
        files = self.main_window.create_file_dialog(
            webview.OPEN_DIALOG, allow_multiple=False, file_types=("Standard MIDI (*.mid;*.midi)",)
        )
        if files:
            self._documents.add(files if isinstance(files, str) else files[0])

    def desktop_ready(self):
        self._documents.ready.set()

    def open_document(self, path):
        self._documents.add(path)

    def read_midi_drop(self, encoded):
        import base64
        from tempfile import NamedTemporaryFile

        from desktop.exchange import read_midi

        try:
            with NamedTemporaryFile(suffix=".mid") as tmp:
                tmp.write(base64.b64decode(encoded, validate=True))
                tmp.flush()
                return {"ok": True, **read_midi(tmp.name)}
        except Exception as exc:
            return {"ok": False, "msg": str(exc)}

    def click_on(self, bpm, bpb=4, take=None):
        if self.bridge and take is not None:
            return self.bridge.set_roll_click(bpm, bpb, take)
        return self.bridge.click_on(bpm, bpb) if self.bridge else False

    def click_off(self, take=None):
        if self.bridge and take is not None:
            return self.bridge.set_roll_click(None, 4, take)
        return self.bridge.click_off() if self.bridge else False

    def list_devices(self):
        return (
            self.bridge.list_devices()
            if self.bridge
            else {"input": [], "output": [], "midi": [], "engine": {}}
        )

    def set_input_device(self, idx):
        return self.bridge.set_input_device(idx) if self.bridge else {"ok": False}

    def set_output_device(self, idx):
        return self.bridge.set_output_device(idx) if self.bridge else {"ok": False}

    def set_midi_input(self, name):
        return self.bridge.set_midi_input(name) if self.bridge else {"ok": False}

    def probe_input(self, ms=350):
        return self.bridge.probe_input(ms) if self.bridge else {"ok": False}

    def save_session(self, state, revision=None):
        """Serialize writes in page order, including the final save on window close."""
        if not self.bridge:
            return {"ok": False, "msg": "Engine not started"}
        with self._session_lock:
            if revision is not None and revision <= self._saved_revision:
                return {"ok": True, "superseded": True}
            result = self.bridge.save_session(state)
            if result.get("ok") and revision is not None:
                self._saved_revision = revision
            return result

    def load_session(self):
        """Tell the page when an empty result must not enable autosave."""
        if not self.bridge:
            return {"session_error": "The audio bridge is unavailable."}
        with self._session_lock:
            state = self.bridge.load_session()
            error = getattr(self.bridge, "session_error", "")
            return {"session_error": error} if error else state

    def panel_levels(self, epoch=None):
        """Poll from one UI worker, never from the sound device."""
        if self.bridge and self.bridge.engine.meters is not None:
            return self.bridge.engine.meters.read(epoch)
        return None

    def panel_reference(self, instrument):
        from ui.panel_audio import reference
        try:
            return reference(self.bridge, instrument) if self.bridge else None
        except (OSError, KeyError, ValueError, RuntimeError, AttributeError):
            return None

    def get_status(self):
        """Status bar data: MIDI device, audio output (running or not, device name) and the latency the driver reports."""
        if not self.bridge:
            return {"midi": None, "audio": {"on": False, "name": None}, "latency_ms": None}
        audio, lat = self.bridge.audio_status(), None
        if audio["on"]:
            try:
                lat = self.bridge.engine.stream_latency_ms()
                lat = round(float(lat), 1) if lat == lat else None  # NaN guard
            except Exception:
                lat = None
        return {"midi": self.bridge.midi_name(), "audio": audio, "latency_ms": lat,
                "performance": self.bridge.performance_status()}

    def record_poll(self):
        """Notes and elapsed time so far while recording (the piano roll polls this to scroll along)."""
        return self.bridge.record_poll() if self.bridge else {"notes": [], "t": 0.0}

    def record_stop(self):
        """Stop recording and return the recorded notes [{midi,start,len,vel}] (seconds) for the piano roll."""
        return self.bridge.record_stop() if self.bridge else []

    def set_output(self, values):
        return bool(self.bridge and self.bridge.set_output(values))

    def set_param(self, name, value):
        if self.bridge:
            self.bridge.set_param(name, value)
        return True

    def set_adsr(self, a, d, s, r):
        if self.bridge:
            self.bridge.set_adsr(a, d, s, r)
        return True

    # ---- Capture (standalone window) ----
    def open_capture(self, mode=None):
        """Open the standalone capture window, or focus it if it is already open (only one is allowed).
        mode='song' goes straight to song extraction (pick a file, then separate), matching FROM A SONG in the main window."""
        if self.capture_window is not None:  # already open: bring it to the front
            try:
                self.capture_window.restore()  # restore first if minimized
                self.capture_window.show()  # bring to front and focus
                self.capture_window.evaluate_js("typeof loadLast==='function'&&loadLast()")
            except Exception:
                pass
            if mode == "song":
                try:
                    self.capture_window.evaluate_js("typeof fromSong==='function'&&fromSong()")
                except Exception:
                    pass
            return True
        win = webview.create_window(
            "Capture",
            str(CAPTURE_HTML),
            js_api=self,
            width=484,
            height=792,
            min_size=(460, 530),
            background_color="#191917",
        )
        self.capture_window = win

        def _closed():
            self.capture_window = None  # clear on close so it can be opened again

        try:
            win.events.closed += _closed
        except Exception:
            pass
        if mode == "song":  # wait for the page to load before starting song selection

            def _loaded():
                try:
                    win.evaluate_js("typeof fromSong==='function'&&fromSong()")
                except Exception:
                    pass

            try:
                win.events.loaded += _loaded
            except Exception:
                pass
        return True

    def last_capture(self):
        """Latest capture result, so the Capture window can continue a take made in the main window."""
        return self._last_capture

    def capture_start(self):
        return self.bridge.capture_start() if self.bridge else False

    def set_voice_mode(self, mode="solo"):
        return self.bridge.set_voice_mode(mode) if self.bridge else "solo"

    def set_technique_mode(self, mode):
        return self.bridge.set_technique_mode(mode) if self.bridge else {"ok": False}

    def set_context_response(self, enabled):
        return self.bridge.set_context_response(enabled) if self.bridge else {"ok": False}
    def set_breath_response(self, enabled):
        return self.bridge.set_breath_response(enabled) if self.bridge else {"ok": False}
    def set_position_response(self, enabled):
        return self.bridge.set_position_response(enabled) if self.bridge else {"ok": False}
    def set_structure_response(self, enabled):
        return self.bridge.set_structure_response(enabled) if self.bridge else {"ok": False}
    def set_trajectory86(self, enabled):
        return self.bridge.set_trajectory86(enabled) if self.bridge else {"ok": False}

    def set_evidence87(self, enabled):
        return self.bridge.set_evidence87(enabled) if self.bridge else {"ok": False}

    def set_sequence88(self, enabled):
        return self.bridge.set_sequence88(enabled) if self.bridge else {"ok": False}

    def set_phrase85(self, enabled):
        return self.bridge.set_phrase85(enabled) if self.bridge else {"ok": False}

    def set_touch84(self, enabled):
        return self.bridge.set_touch84(enabled) if self.bridge else {"ok": False}

    def set_profile83(self, enabled):
        return self.bridge.set_profile83(enabled) if self.bridge else {"ok": False}

    def set_decision82(self, enabled):
        return self.bridge.set_decision82(enabled) if self.bridge else {"ok": False}

    def set_technique81(self, enabled):
        return self.bridge.set_technique81(enabled) if self.bridge else {"ok": False}

    def set_target_response(self, enabled):
        return self.bridge.set_target_response(enabled) if self.bridge else {"ok": False}

    def set_flow_response(self, enabled):
        return self.bridge.set_flow_response(enabled) if self.bridge else {"ok": False}

    def set_support_response(self, enabled):
        return self.bridge.set_support_response(enabled) if self.bridge else {"ok": False}

    def set_modal_response(self, enabled):
        return self.bridge.set_modal_response(enabled) if self.bridge else {"ok": False}

    def set_nonlinear_response(self, enabled):
        return self.bridge.set_nonlinear_response(enabled) if self.bridge else {"ok": False}
    def set_response_control(self, enabled):
        return self.bridge.set_response_control(enabled) if self.bridge else {"ok": False}
    def set_sequence_motion(self, enabled):
        return self.bridge.set_sequence_motion(enabled) if self.bridge else {"ok": False}


    def set_action_choice(self, enabled):
        return self.bridge.set_action_choice(enabled) if self.bridge else {"ok": False}


    def set_energy_motion(self, enabled):
        return self.bridge.set_energy_motion(enabled) if self.bridge else {"ok": False}


    def set_motion_paths(self, enabled):
        return self.bridge.set_motion_paths(enabled) if self.bridge else {"ok": False}


    def set_resonant_actions(self, enabled):
        return self.bridge.set_resonant_actions(enabled) if self.bridge else {"ok": False}

    def set_held_actions(self, enabled):
        return self.bridge.set_held_actions(enabled) if self.bridge else {"ok": False}

    def set_portable_behavior(self, enabled):
        return self.bridge.set_portable_behavior(enabled) if self.bridge else {"ok": False}

    def set_capture_response(self, enabled):
        return self.bridge.set_capture_response(enabled) if self.bridge else {"ok": False}

    def set_timbre_protection(self, enabled):
        return self.bridge.set_timbre_protection(enabled) if self.bridge else {"ok": False}

    def set_articulation(self, enabled):
        return self.bridge.set_articulation(enabled) if self.bridge else {"ok": False}

    def set_receiver_response(self, enabled, habits=False):
        if not self.bridge:
            return {"ok": False, "msg": "Engine not started"}
        return self.bridge.set_receiver_response(enabled, habits)

    def set_player_response(self, enabled):
        if not self.bridge:
            return {"ok": False, "msg": "Engine not started"}
        return self.bridge.set_player_response(enabled)

    def set_phrase_memory(self, enabled):
        if not self.bridge:
            return {"ok": False, "msg": "Engine not started"}
        return self.bridge.set_phrase_memory(enabled)

    def set_learned_behavior(self, enabled):
        if not self.bridge:
            return {"ok": False, "msg": "Engine not started"}
        return self.bridge.set_learned_behavior(enabled)

    def set_follow_take(self, enabled):
        if not self.bridge:
            return {"ok": False, "msg": "Engine not started"}
        return self.bridge.set_follow_take(enabled)

    def set_expressive_keys(self, enabled):
        if not self.bridge:
            return {"ok": False, "msg": "Engine not started"}
        return self.bridge.set_expressive_keys(enabled)

    def set_live_behavior(self, name=None, revision=None):
        """Choose the behavior library for live playing (empty = off, rule path). It loads in the background and the result
        is pushed to the main window (`window.quillLiveBehavior(name, ready, error)`); key presses use the rule path meanwhile."""
        if not self.bridge:
            return {"ok": False, "msg": "Engine not started"}
        try:
            # WebView dispatches calls on separate threads. Order the request, not the warm-up.
            with self._behavior_lock:
                if revision is not None:
                    if int(revision) <= self._behavior_revision:
                        return {"ok": False, "msg": "Superseded behavior selection"}
                    self._behavior_revision = int(revision)
                request = self._behavior_request = object()
                r = self.bridge.set_live_behavior(name)
        except Exception as e:
            return {"ok": False, "msg": str(e)[:80]}
        if r.get("ok") and not r.get("ready"):
            import json
            import threading
            import time

            def _watch():
                for _ in range(300):  # wait at most 30 s
                    if self._behavior_request is not request:
                        return
                    st = self.bridge.live_behavior_status()
                    if st["ready"] or st["error"] or st["name"] != name:
                        break
                    time.sleep(0.1)
                if not st["ready"] and not st["error"] and st["name"] == name:
                    # Warm-up is stuck (unreadable checkpoint or a hanging import): go back to the rule path
                    # and report the timeout to the page as an error.
                    try:
                        with self._behavior_lock:
                            if self._behavior_request is not request:
                                return
                            self.bridge.set_live_behavior(None)
                    except Exception:
                        pass
                    st = {"name": name, "ready": False, "error": f"behavior {name!r} did not load in 30 s; using rules"}
                # The loader clears its name on failure. Report the failed request
                # to the page so it can unlock playback and fall back to Your keys.
                if st["error"] and not st["name"]:
                    st = dict(st, name=name)
                if self._behavior_request is not request or st["name"] != name:
                    return
                self._refresh_main(
                    "window.quillLiveBehavior&&window.quillLiveBehavior("
                    f"{json.dumps(st['name'])},{json.dumps(bool(st['ready']))},{json.dumps(st['error'])},"
                    f"{json.dumps(bool(st.get('expressive')))},{int(st.get('phrase_notes', 0))},{int(st.get('learned_rows', 0))},{json.dumps(bool(st.get('memory_ready')))},{json.dumps(bool(st.get('response_ready')))},{json.dumps(bool(st.get('habits_ready')))},{json.dumps(bool(st.get('articulation_ready')))},{json.dumps(st.get('techniques', {}))},{json.dumps(revision)})"
                )

            threading.Thread(target=_watch, daemon=True, name="live-behavior-watch").start()
        return r

    def live_behavior_status(self):
        return self.bridge.live_behavior_status() if self.bridge else {"name": None, "ready": False}

    def set_capture_mode(self, texture=False):
        """Toggle texture mode (non-musical capture such as rain, wind or machines)."""
        return self.bridge.set_capture_mode(texture) if self.bridge else False

    def capture_level(self):
        """Live level while recording (polled by the capture window's level meter)."""
        return self.bridge.capture_level() if self.bridge else 0.0

    def play_take(self, t0=None, t1=None):
        """Capture window preview: play the take or a selection (in waveform time)."""
        return self.bridge.play_take(t0, t1) if self.bridge else {"ok": False}

    def stop_take(self):
        return self.bridge.stop_take() if self.bridge else True

    def capture_meter(self):
        """Level and recording state for the main window's SOURCE waveform (shared bridge, so it follows the capture window)."""
        return self.bridge.capture_meter() if self.bridge else {"lvl": 0.0, "active": False}

    def _push_tone_name(self, r, captured=True, selection=None):
        """Update the main window after a capture or timbre change: tone name, name field, preset name and SOURCE f0.

        captured=True means the engine now plays an unsaved capture and the page's pairing should follow it.
        Pass False when loading a saved timbre; otherwise the pairing would be labeled "(unsaved)"."""
        if r.get("ok") and captured:
            self._last_capture = r
        if r.get("ok") and self.main_window is not None:
            import json
            import math

            nm = json.dumps(r.get("disp") or r.get("name") or "Capture")
            # the name field belongs to "+ Save": a built-in timbre's stand-in cannot be saved, so it gets no name there
            field = '""' if r.get("proxy") or not captured else nm
            js = (
                f"var e=document.getElementById('quillToneName'); if(e) e.textContent={nm};"
                f"var i=document.getElementById('quillToneInput'); if(i) i.value={field};"
            )
            f0 = r.get("f0")
            if f0:
                midi = int(round(69 + 12 * math.log2(float(f0) / 440.0)))
                names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
                nn = f"{names[midi % 12]}{midi // 12 - 1}"
                js += (
                    f"var s=document.getElementById('quillSrcF0');"
                    f" if(s) s.textContent='f\u2080 {float(f0):.1f} Hz \u00b7 {nn}';"
                )
            wave = r.get("wave")
            if wave:
                js += f"window._quillWave={json.dumps(wave)};window._quillWaveT0=performance.now();"
            if r.get("noise") is not None:  # the Air/Noise knob follows the automatic noise level
                js += f"window.quillSetKnob&&window.quillSetKnob('noise',{float(r['noise']):.3f});"
            # animation: name fade-in and a light sweep across the timbre card
            js += (
                "var tn=document.getElementById('quillToneName');"
                " if(tn){tn.classList.remove('nameSwap'); void tn.offsetWidth; tn.classList.add('nameSwap');}"
                "var tc=document.getElementById('quillToneCard');"
                " if(tc){tc.classList.remove('sweepGo'); void tc.offsetWidth; tc.classList.add('sweepGo');}"
            )
            if captured:  # the engine now plays the unsaved capture; the page's pair follows it
                js += f"window.quillCaptured&&window.quillCaptured({nm});"
            if selection is not None:
                js = f"if (window.quillSelection === {int(selection)}) {{" + js + "}"
            try:
                self.main_window.evaluate_js(js)
            except Exception:
                pass

    def capture_stop(self):
        if not self.bridge:
            return {"ok": False, "msg": "Engine not started"}
        try:
            r = self.bridge.capture_stop()
        except Exception as e:
            return {"ok": False, "msg": str(e)[:70]}
        self._push_tone_name(r)
        return r

    def open_file_capture(self):
        """OPEN FILE... button: capture straight from a file (single notes or one instrument; whole songs go through pick_song)."""
        if not self.bridge:
            return {"ok": False, "msg": "Engine not started"}
        try:
            import webview as wv

            win = self.capture_window or self.main_window
            paths = win.create_file_dialog(wv.OPEN_DIALOG, allow_multiple=False)
        except Exception as e:
            return {"ok": False, "msg": str(e)[:60]}
        if not paths:
            return {"ok": False, "msg": "No file chosen"}
        p = paths[0] if isinstance(paths, (list, tuple)) else paths
        r = self.capture_from_file(p)
        self._push_tone_name(r)
        return r

    # ---- Extract an instrument from a song (Demucs separation, then capture a stem) ----
    def capture_capabilities(self):
        from importlib.util import find_spec

        from neural.neural_take import INSTRUMENTS, available_instruments

        return {
            "separate": find_spec("demucs") is not None,
            "match": available_instruments(),
            "train": [k for k, spec in INSTRUMENTS.items() if spec["ckpt"].is_file()],
        }

    def pick_song(self):
        """Pick a song in a file dialog, separate it and return the stems."""
        if not self.bridge:
            return {"ok": False, "msg": "Engine not started"}
        from importlib.util import find_spec

        if find_spec("demucs") is None:
            return {"ok": False, "msg": "Splitting a song needs Demucs, which this build does not include."}
        try:
            import webview as wv

            win = self.capture_window or self.main_window
            paths = win.create_file_dialog(wv.OPEN_DIALOG, allow_multiple=False)
        except Exception as e:
            return {"ok": False, "msg": str(e)[:60]}
        if not paths:
            return {"ok": False, "msg": "No file chosen"}
        p = paths[0] if isinstance(paths, (list, tuple)) else paths
        return self.bridge.separate_stems(p)

    def capture_stem(self, path):
        """Capture from one separated stem (the keyboard plays it immediately)."""
        r = self.capture_from_file(path)
        self._push_tone_name(r)
        return r

    def capture_from_file(self, path):
        if not self.bridge:
            return {"ok": False, "msg": "Engine not started"}
        try:
            return self.bridge.capture_from_file(path)
        except Exception as e:  # non-audio file or decode failure: return msg, not an exception
            return {"ok": False, "msg": str(e)[:70]}

    def refine_capture(
        self, f0_hint=None, lo_hz=None, hi_hz=None, t0=None, t1=None, denoise="auto"
    ):
        """Refine the latest capture (reference pitch, low/high cut, selected span, denoise level), then reanalyze and hot-swap."""
        if not self.bridge:
            return {"ok": False, "msg": "Engine not started"}
        try:
            r = self.bridge.refine_capture(f0_hint, lo_hz, hi_hz, t0, t1, denoise)
        except Exception as e:
            return {"ok": False, "msg": str(e)[:70]}
        self._push_tone_name(r)
        return r

    def capture_path(self, path):
        """Capture from a dragged file (pywebview gives the real path), then hot-swap."""
        r = self.capture_from_file(path)
        self._push_tone_name(r)
        return r

    def capture_bytes(self, b64, name="drop"):
        """Drag-and-drop fallback: the page sends base64 bytes, written to a temp file and captured."""
        if not self.bridge:
            return {"ok": False, "msg": "Engine not started"}
        import base64
        import os
        import tempfile

        try:
            data = base64.b64decode(b64)
            ext = os.path.splitext(name)[1] or ".wav"
            fd, tmp = tempfile.mkstemp(suffix=ext, prefix="quill_drop_")
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            try:
                r = self.capture_from_file(tmp)
            finally:
                os.unlink(tmp)
            self._push_tone_name(r)
            return r
        except Exception as e:
            return {"ok": False, "msg": str(e)[:70]}

    # ---- Timbre library (save/list/load/delete) ----
    def behavior_preview(self, name):
        from ui.profiles import behavior_preview

        return behavior_preview(name)

    def asset_preview(self, name, kind):
        from neural.neural_take import USER_STYLES_DIR
        from ui.bridge import USER_TONES
        from ui.profiles import preview

        return preview(USER_TONES if kind == "tone" else USER_STYLES_DIR, name, kind)

    def list_tones(self):
        return self.bridge.list_tones() if self.bridge else []

    def _refresh_main(self, js):
        if self.main_window is not None:
            try:
                self.main_window.evaluate_js(js)
            except Exception:
                pass

    def _begin_close(self):
        # No new job may slip between the final pending check and window teardown.
        with self._capture_gate:
            if self._exporting:
                return False
            from desktop.capture_pairs import library_lock

            with library_lock:
                jobs = getattr(self.bridge, "_capture_jobs", {})
                if any(job["state"] == "extracting" for job in jobs.values()):
                    return False
            self._closing = True
            return True

    def save_timbre(self, name, train=False, base=None, match=False):
        """Save the timbre; on success the main window refreshes SAVED TONES and the piano-roll Neural list (new tone: entry)."""
        if not self.bridge:
            return {"ok": False}
        with self._capture_gate:
            if self._closing:
                return {"ok": False, "msg": "Window is closing. Save again after cancelling close."}
            if match:
                r = self.bridge.save_timbre(name, train, base, match=match)
            else:
                r = self.bridge.save_timbre(name, True, base) if train else self.bridge.save_timbre(name)
        if (r.get("training") or {}).get("ok"):
            self._bake_announced = False
        if r.get("ok"):
            import json

            self._refresh_main("window.quillRefreshTones&&window.quillRefreshTones()")
            self._refresh_main("window.quillRefreshInstruments&&window.quillRefreshInstruments()")
            # saved from the capture window: the main window's pair follows the new tone
            self._refresh_main(f"window.quillTimbreSaved&&window.quillTimbreSaved({json.dumps(str(r.get('name')))},{json.dumps(bool((r.get('behavior') or {}).get('state') == 'extracting'))})")
            job_id = r["behavior"]["id"]

            def _watch():
                import time

                while self.behavior_status(job_id).get("state") == "extracting":
                    time.sleep(0.5)
                if (r.get("training") or {}).get("ok"):
                    while self.bake_status().get("state") in ("preparing", "training"):
                        time.sleep(2)

            threading.Thread(target=_watch, daemon=True, name="behavior-announce").start()
        return r

    def behavior_status(self, job_id=None):
        """Poll this save only. The main window also receives completion if Capture closes."""
        if not self.bridge:
            return {"state": "idle"}
        d = self.bridge.behavior_status(job_id)
        if d.get("state") != "done":
            return d
        with _BEH_ANNOUNCE_LOCK:
            seen = vars(self).setdefault("_announced_jobs", set())
            if d["id"] in seen:
                return d
            seen.add(d["id"])
        import json

        res = d.get("result") or {}
        n = int(res.get("n_notes", 0) or 0) if res.get("ok") else 0
        args = [d["name"], n, res.get("name") or "", res.get("msg") or ""]
        if "match" in res:
            args.append(res["match"])
        self._refresh_main("window.quillAssetsNew&&window.quillAssetsNew(..." + json.dumps(args) + ")")
        return d

    def bake_ddsp(self, name, base=None, steps=1000):
        """Bake a DDSP timbre after capture (background subprocess); progress is polled through bake_status."""
        if not self.bridge:
            return {"ok": False, "msg": "Engine not started"}
        return self.bridge.bake_ddsp(name, base or None, steps)

    def bake_status(self):
        if not self.bridge:
            return {"state": "idle"}
        d = self.bridge.bake_status()
        if d.get("state") == "done" and not getattr(self, "_bake_announced", False):
            self._bake_announced = True
            import json

            self._refresh_main(f"window.quillModelReady&&window.quillModelReady({json.dumps(d['name'])})")
            self._refresh_main("window.quillRefreshTones&&window.quillRefreshTones()")
            self._refresh_main("window.quillRefreshInstruments&&window.quillRefreshInstruments()")
        elif d.get("state") != "done":
            self._bake_announced = False
        return d

    def rename_tone(self, name, new_name):
        return self.bridge.rename_tone(name, new_name) if self.bridge else {"ok": False}

    def load_tone(self, name, selection=None, restored_noise=None):
        if not self.bridge:
            return {"ok": False}
        r = self.bridge.load_tone(name) if selection is None else self.bridge.load_tone(name, selection)
        if r.get("ok") and selection is not None and restored_noise is not None:
            # On restore the user's Air value wins over the automatic level.
            # A subsequent manual pick still uses the level of the new snapshot.
            with self.bridge._state_lock:
                if self.bridge._page_selection == selection:
                    self.bridge.set_param("noise", restored_noise)
            self._push_tone_name(dict(r, noise=None), captured=False, selection=selection)
        else:
            self._push_tone_name(r, captured=False, selection=selection)
        return r

    def load_trained_timbre(self, instrument, resonance=True, expressive_detail=True, noise_mode="balanced", coupled=True, register=True, dynamic=True, acoustic=True, span=True, continuous=True, contrast=True, selection=None):
        return self.bridge.load_trained_timbre(instrument, resonance, expressive_detail, noise_mode, coupled, register, dynamic, acoustic, span, continuous, contrast, selection) if self.bridge else {"ok": False}

    def load_timbre_proxy(self, instrument, selection=None):
        """Keys follow a render-only (DDSP) timbre through its live stand-in."""
        if not self.bridge:
            return {"ok": False}
        r = self.bridge.load_timbre_proxy(instrument, selection)
        self._push_tone_name(r, captured=False, selection=selection)
        return r

    def delete_tone(self, name):
        return self.bridge.delete_tone(name) if self.bridge else {"ok": False}


def _set_dock_icon():
    """Set the macOS Dock icon (assets/brand); skipped on other platforms or without pyobjc."""
    icon = ROOT.parent / "assets" / "brand" / "quill_icon_1024.png"
    if not icon.exists():
        return
    try:
        from AppKit import NSApplication, NSImage

        img = NSImage.alloc().initWithContentsOfFile_(str(icon))
        if img:
            NSApplication.sharedApplication().setApplicationIconImage_(img)
    except Exception:
        pass


def _guard_close(api):
    """Keep Cocoa responsive while the roll finishes recording and saves its last edit."""
    window = api.main_window
    pending = threading.Event()
    saved = threading.Event()

    def finish(ok):
        if ok is True:
            if not api._begin_close():
                pending.clear()
                api._refresh_main("window.quillResumePanels?.(); window.quillToast?.('Still saving. Close again when it finishes.', 'err')")
                return
            saved.set()
            if api.capture_window:
                api.capture_window.destroy()
            window.destroy()
        else:
            pending.clear()

    def after_flush(ok):
        # Cocoa delivers the JS reply on its own event loop. A synchronous
        # evaluate_js from that thread would wait forever for the same loop.
        threading.Thread(target=finish, args=(ok,), daemon=True).start()

    def flush():
        try:
            window.evaluate_js(
                "window.quillPrepareClose ? window.quillPrepareClose() : Promise.resolve(true)",
                callback=after_flush,
            )
        except Exception:
            pending.clear()

    def closing():
        if saved.is_set() or not window.events.loaded.is_set():
            return True
        if not pending.is_set():
            pending.set()
            threading.Thread(target=flush, daemon=True).start()
        return False

    window.events.closing += closing


def main(files=()):
    if not UI_HTML.exists():
        print(f"UI missing: {UI_HTML}")
        return 1
    from desktop.documents import Documents

    api = Api()
    api._documents = Documents(api)
    for path in files:
        api._documents.add(path)
    if sys.platform == "darwin":
        from desktop.macos import install

        install(api._documents)
    api.main_window = webview.create_window(
        "Quill",
        str(UI_HTML),
        js_api=api,
        width=1280,
        height=800,
        min_size=(960, 600),
        background_color="#191917",
    )
    _guard_close(api)
    webview.start(_set_dock_icon)
    from ui.playback import playback

    playback.stop()
    if api.bridge:
        api.bridge.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
