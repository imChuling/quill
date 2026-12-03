"""Quill desktop app (pywebview): a WebView draws the HTML UI and the real-time engine runs in the Python process.

Api is pywebview's js_api object. The page calls its methods through window.pywebview.api.*, and pywebview runs each
call on its own thread. Api only forwards arguments and manages windows; the engine logic lives in ui/bridge.QuillBridge
and audio goes through sounddevice. Python calls back into the page with main_window.evaluate_js, through window.quill*
hooks (quillShowArt, quillLiveBehavior, quillRefreshTones, quillTimbreSaved, etc.).

Run:  python ui/app_web.py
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
        try:
            from ui.bridge import QuillBridge

            self.bridge = QuillBridge()
            self.bridge.start()  # open the real-time audio stream (sounddevice)
            self.bridge.on_art = self._push_art  # show external MIDI articulations on the main window label
        except Exception as e:  # keep the window alive even if audio fails to start
            self.err = str(e)
            print("[Api] engine start failed:", e)

    def _push_art(self, art):
        """Show an external MIDI articulation in the main window (runs on the mido thread; pywebview marshals evaluate_js)."""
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

    def record_start(self):
        if self.bridge:
            self.bridge.record_start()
        return True

    def play_notes(self, notes, bpm=120.0, metro=False, bpb=4):
        """Piano-roll playback: sample-accurate engine scheduling (notes and click on the same clock)."""
        return self.bridge.play_notes(notes, bpm, metro, bpb) if self.bridge else False

    def stop_playback(self):
        return self.bridge.stop_playback() if self.bridge else False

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
    ):
        """Piano-roll playback with a neural timbre. Each note's art sets its articulation (vibrato/slide/plain);
        instrument is the timbre, behavior the style source, traj_gain the trajectory strength."""
        return (
            self.bridge.play_notes_neural(
                notes, bpm, instrument, behavior, traj_gain, vibrato_source, randomness,
                timing, continuity,
            )
            if self.bridge
            else {"ok": False, "msg": "Engine not started"}
        )

    def try_demo(self):
        """One-click preview of the glass timbre with violin behavior. Plays a prerendered WAV if present, else renders it."""
        from pathlib import Path

        demo = Path(__file__).resolve().parent.parent / "assets" / "demos" / "ab_l0ctrl" / "B2b_l0_glass_x_violin_fixed.wav"
        if demo.exists():
            try:
                import sounddevice as sd
                import soundfile as sf

                y, sr = sf.read(str(demo), dtype="float32")
                out = getattr(self.bridge, "_out_dev", None) if self.bridge else None
                sd.play(y, sr, device=out)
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
        """Piano-roll export through a save dialog: MIDI (.mid) or WAV (offline render with the current timbre).
        neural_opts (wav_neural only): {behavior, traj_gain, vibrato_source, randomness}."""
        if not self.bridge:
            return {"ok": False, "msg": "Engine not started"}
        if not notes:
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
        return self.bridge.export_take(notes, bpm, fmt, path, neural_opts)

    def click_on(self, bpm, bpb=4):
        return self.bridge.click_on(bpm, bpb) if self.bridge else False

    def click_off(self):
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

    def save_session(self, state):
        """Persist UI state (knobs, ADSR, mode, behavior library, piano roll). The UI debounces; this validates and writes atomically."""
        return self.bridge.save_session(state) if self.bridge else {"ok": False, "msg": "Engine not started"}

    def load_session(self):
        """Last session; {} if missing or corrupt."""
        return self.bridge.load_session() if self.bridge else {}

    def get_status(self):
        """Status bar data: MIDI device name and measured output stream latency."""
        if not self.bridge:
            return {"midi": None, "latency_ms": None}
        try:
            lat = self.bridge.engine.stream_latency_ms()
            lat = round(float(lat), 1) if lat == lat else None  # NaN guard
        except Exception:
            lat = None
        return {"midi": self.bridge.midi_name(), "latency_ms": lat}

    def record_poll(self):
        """Notes and elapsed time so far while recording (the piano roll polls this to scroll along)."""
        return self.bridge.record_poll() if self.bridge else {"notes": [], "t": 0.0}

    def record_stop(self):
        """Stop recording and return the recorded notes [{midi,start,len,vel}] (seconds) for the piano roll."""
        return self.bridge.record_stop() if self.bridge else []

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
            width=400,
            height=612,
            resizable=False,  # 612: fits the NOISE row and the stem picker
            background_color="#15130e",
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

    def capture_start(self):
        return self.bridge.capture_start() if self.bridge else False

    def set_voice_mode(self, mode="solo"):
        return self.bridge.set_voice_mode(mode) if self.bridge else "solo"

    def set_live_behavior(self, name=None):
        """Choose the behavior library for live playing (empty = off, rule path). It loads in the background and the result
        is pushed to the main window (`window.quillLiveBehavior(name, ready, error)`); key presses use the rule path meanwhile."""
        if not self.bridge:
            return {"ok": False, "msg": "Engine not started"}
        try:
            r = self.bridge.set_live_behavior(name)
        except Exception as e:
            return {"ok": False, "msg": str(e)[:80]}
        if r.get("ok") and not r.get("ready"):
            import json
            import threading
            import time

            def _watch():
                for _ in range(300):  # wait at most 30 s
                    st = self.bridge.live_behavior_status()
                    if st["ready"] or st["error"] or st["name"] != name:
                        break
                    time.sleep(0.1)
                if not st["ready"] and not st["error"] and st["name"] == name:
                    # Warm-up is stuck (unreadable checkpoint or a hanging import): go back to the rule path
                    # and report the timeout to the page as an error.
                    try:
                        self.bridge.set_live_behavior(None)
                    except Exception:
                        pass
                    st = {"name": name, "ready": False, "error": f"behavior {name!r} did not load in 30 s; using rules"}
                self._refresh_main(
                    "window.quillLiveBehavior&&window.quillLiveBehavior("
                    f"{json.dumps(st['name'])},{json.dumps(bool(st['ready']))},{json.dumps(st['error'])})"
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

    def _push_tone_name(self, r, captured=True):
        """Update the main window after a capture or timbre change: tone name, name field, preset name and SOURCE f0.

        captured=True means the engine now plays an unsaved capture and the page's pairing should follow it.
        Pass False when loading a saved timbre; otherwise the pairing would be labeled "(unsaved)"."""
        if r.get("ok") and self.main_window is not None:
            import json
            import math

            nm = json.dumps(r.get("disp") or r.get("name") or "Capture")
            # the name field belongs to "+ Save": a built-in timbre's stand-in cannot be saved, so it gets no name there
            field = '""' if r.get("proxy") else nm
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
    def pick_song(self):
        """Pick a song in a file dialog, separate it and return the stems."""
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
    def list_tones(self):
        return self.bridge.list_tones() if self.bridge else []

    def _refresh_main(self, js):
        if self.main_window is not None:
            try:
                self.main_window.evaluate_js(js)
            except Exception:
                pass

    def save_timbre(self, name):
        """Save the timbre; on success the main window refreshes SAVED TONES and the piano-roll Neural list (new tone: entry)."""
        r = self.bridge.save_timbre(name) if self.bridge else {"ok": False}
        if r.get("ok"):
            import json

            self._refresh_main("window.quillRefreshTones&&window.quillRefreshTones()")
            self._refresh_main("window.quillRefreshInstruments&&window.quillRefreshInstruments()")
            # saved from the capture window: the main window's pair follows the new tone
            self._refresh_main(f"window.quillTimbreSaved&&window.quillTimbreSaved({json.dumps(str(r.get('name')))},{json.dumps(bool((r.get('behavior') or {}).get('state') == 'extracting'))})")
            self._beh_announced = False
            if (r.get("behavior") or {}).get("state") == "extracting":
                # The capture page polls behavior_status, and that poll is what tells the main window about the new
                # library. Closing the capture window during the extraction stopped the poll, so the library was
                # written to disk but never appeared in BEHAVIOR. Watch the job from here as well.
                import time

                def _watch():
                    for _ in range(480):  # extract_style is capped at 180 s
                        time.sleep(0.5)
                        if self.behavior_status().get("state") != "extracting":
                            return

                threading.Thread(target=_watch, daemon=True, name="behavior-announce").start()
        return r

    def behavior_status(self):
        """Progress of the behavior library extracted after saving a timbre; refreshes the piano roll's behavior list when done."""
        if not self.bridge:
            return {"state": "idle"}
        d = self.bridge.behavior_status()
        if d.get("state") != "done":
            return d
        with _BEH_ANNOUNCE_LOCK:  # the capture page and the watcher thread both call this; announce once
            first = not getattr(self, "_beh_announced", False)
            self._beh_announced = True
        if first:
            import json

            res = d.get("result") or {}
            n = int(res.get("n_notes", 0) or 0) if res.get("ok") else 0
            self._refresh_main("window.quillBehaviorsChanged&&window.quillBehaviorsChanged()")
            # one recording gives two assets; tell the main window so it can offer to combine them
            self._refresh_main(f"window.quillAssetsNew&&window.quillAssetsNew({json.dumps(str(d.get('name') or ''))},{n})")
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
            self._refresh_main("window.quillRefreshTones&&window.quillRefreshTones()")
            self._refresh_main("window.quillRefreshInstruments&&window.quillRefreshInstruments()")
        elif d.get("state") != "done":
            self._bake_announced = False
        return d

    def rename_tone(self, name, new_name):
        return self.bridge.rename_tone(name, new_name) if self.bridge else {"ok": False}

    def load_tone(self, name):
        if not self.bridge:
            return {"ok": False}
        r = self.bridge.load_tone(name)
        self._push_tone_name(r, captured=False)  # sync name, preset and SOURCE f0; not a new capture
        return r

    def load_timbre_proxy(self, instrument):
        """Keys follow a render-only (DDSP) timbre through its live stand-in."""
        if not self.bridge:
            return {"ok": False}
        r = self.bridge.load_timbre_proxy(instrument)
        self._push_tone_name(r, captured=False)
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


def main():
    if not UI_HTML.exists():
        print(f"UI missing: {UI_HTML}")
        return 1
    api = Api()
    # The page is laid out at 1440×900 and scaled uniformly; windows with another aspect ratio get dark margins.
    api.main_window = webview.create_window(
        "Quill",
        str(UI_HTML),
        js_api=api,
        width=1280,
        height=800,
        min_size=(960, 600),
        background_color="#15130e",
    )
    webview.start(_set_dock_icon)
    if api.bridge:
        api.bridge.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
