"""Microphone capture, Demucs separation and timbre library management (Bridge mixin).

Capture flow: capture_start opens its own InputStream (44.1 kHz mono, buffers at most 65 s).
capture_stop or capture_from_file passes the audio to _capture_audio, which trims silence, applies a spectral gate,
runs analyze_timbre for the snapshot, builds the instrument and hot-swaps it into the engine. User tones are .npz
files under USER_TONES; _tone_path keeps names inside that directory.
"""

from __future__ import annotations

from pathlib import Path


def _publish_take(path, audio, sr):
    """Readers opening this path always see a complete capture."""
    from tempfile import NamedTemporaryFile

    import soundfile as sf

    with NamedTemporaryFile(dir=path.parent, suffix=".wav", delete=False) as tmp:
        staged = Path(tmp.name)
    try:
        sf.write(str(staged), audio, sr)
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


class BridgeCaptureMixin:

    def _close_cap_stream(self):
        st = getattr(self, "_cap_stream", None)
        if st is not None:
            try:
                st.stop()
                st.close()
            except Exception:
                pass
            self._cap_stream = None

    def capture_start(self):
        """Start microphone recording (its own InputStream)."""
        import sounddevice as sd

        self._close_cap_stream()
        self._cap_frames = []
        self._cap_stream = sd.InputStream(
            samplerate=44100,
            channels=1,
            device=self._in_dev,
            callback=self._cap_cb,
        )
        self._cap_stream.start()
        return True

    def _cap_cb(self, indata, frames, t, status):
        if len(self._cap_frames) * indata.shape[0] < 44100 * 65:
            self._cap_frames.append(indata[:, 0].copy())

    def capture_level(self):
        """Live level while recording (about 50 ms RMS, scaled to 0..1)."""
        fr = getattr(self, "_cap_frames", None)
        if not fr:
            return 0.0
        import numpy as np

        x = np.concatenate(fr[-3:]) if len(fr) > 1 else fr[-1]
        return float(min(1.0, np.sqrt(float((x**2).mean())) * 4.0))

    def capture_active(self):
        """Whether the recording stream is running."""
        st = getattr(self, "_cap_stream", None)
        try:
            return bool(st is not None and st.active)
        except Exception:
            return False

    def capture_meter(self):
        """Live level and recording state in one call."""
        return {"lvl": self.capture_level(), "active": self.capture_active()}

    def capture_stop(self):
        """Stop recording, capture the timbre and hot-swap the current instrument."""
        import numpy as np

        try:
            self._cap_stream.stop()
            self._cap_stream.close()
        except Exception:
            pass
        frames = getattr(self, "_cap_frames", [])
        y = np.concatenate(frames).astype(np.float32) if frames else np.zeros(4410, np.float32)
        if len(y) > 22050 and float(np.abs(y).max()) < 1e-5:
            dev = "input"
            try:
                import sounddevice as sd

                dev = sd.query_devices(kind="input")["name"]
            except Exception:
                pass
            return {
                "ok": False,
                "msg": f"Silent input: '{dev}' gave no signal. "
                f"Pick your real mic: System Settings → Sound → Input.",
            }
        return self._capture_audio(y, 44100, name="capture")

    def separate_stems(self, path):
        """Separate instruments from a song with Demucs htdemucs_6s (first 30 s, CPU). Silent stems are dropped."""
        import tempfile

        import numpy as np
        import soundfile as sf

        try:
            import torch
            from demucs.apply import apply_model
            from demucs.pretrained import get_model

            from analysis.io import load
        except Exception as e:
            return {"ok": False, "msg": f"Demucs unavailable: {str(e)[:50]}"}
        try:
            y, sr = load(str(path), sr=44100)
            y = y[: 44100 * 30]
            if self._sep_model is None:
                m = get_model("htdemucs_6s")
                m.eval()
                self._sep_model = m
            model = self._sep_model
            wav = torch.tensor(np.asarray(y, np.float32))
            if wav.ndim == 1:
                wav = wav[None].repeat(2, 1)
            with torch.no_grad():
                out = apply_model(model, wav[None], device="cpu", progress=False)[0]
            prev = getattr(self, "_stems_dir", None)
            if prev:
                import shutil

                shutil.rmtree(prev, ignore_errors=True)
            outdir = Path(tempfile.mkdtemp(prefix="quill_stems_"))
            self._stems_dir = str(outdir)
            stems = []
            for i, name in enumerate(model.sources):
                x = out[i].mean(0).numpy()
                rms = float(np.sqrt((x**2).mean()))
                if rms < 1e-4:
                    continue
                p = outdir / f"{name}.wav"
                sf.write(str(p), x, 44100)
                stems.append({"name": name, "path": str(p), "rms": round(rms, 4)})
            stems.sort(key=lambda s: -s["rms"])
            return {"ok": True, "stems": stems}
        except Exception as e:
            return {"ok": False, "msg": str(e)[:80]}

    def capture_from_file(self, path):
        """Capture from a dropped file."""
        from analysis.io import load

        y, sr = load(str(path), sr=44100)
        return self._capture_audio(y, sr, name=Path(path).stem)

    def set_voice_mode(self, mode="solo"):
        self._voice_mode = "poly" if str(mode) == "poly" else "solo"
        return self._voice_mode

    def set_capture_mode(self, texture=False):
        self._texture_mode = bool(texture)
        return True

    @staticmethod
    def _tone_path(name):
        """User tone name -> path inside USER_TONES, or None if the name would escape the
        directory (``../x``, absolute paths). Names come from the UI; checking here keeps
        every caller from loading or deleting outside the tone folder."""
        from .bridge import USER_TONES

        nm = str(name or "")
        if not nm or nm in (".", "..") or "/" in nm or "\\" in nm or "\x00" in nm:
            return None
        root = USER_TONES.resolve()
        p = (USER_TONES / (nm + ".npz")).resolve()
        return p if p.parent == root else None

    @staticmethod
    def _count_onsets(y, sr):
        """Rough note count of a take (librosa onset detector). Drives the capture page's
        'behavior library needs 2+ notes' hint; None when the detector is unavailable."""
        try:
            import librosa
            import numpy as np

            yy = np.asarray(y, dtype=np.float32)
            if yy.ndim > 1:
                yy = yy.mean(axis=1)
            if len(yy) < sr // 4:
                return 0
            on = librosa.onset.onset_detect(y=yy, sr=sr, hop_length=512, backtrack=False, units="frames")
            return int(len(on))
        except Exception:
            return None

    def _capture_audio(self, y, sr, name="capture", f0_hint=None, keep_raw=True, gate=1.0, behavior_audio=None, preview_audio=None):
        import warnings

        import numpy as np

        from analysis.io import trim_silence
        from analysis.timbre import analyze_timbre
        from synth.instrument import build_instrument

        from .bridge import USER_TONES

        tex = bool(getattr(self, "_texture_mode", False))
        USER_TONES.mkdir(parents=True, exist_ok=True)
        y = np.asarray(y, np.float32)
        # Keep this take independent of the playback selection and shared preview files.
        self._capture_source = None
        source_audio = (y if behavior_audio is None else behavior_audio).copy()
        if keep_raw:
            try:
                _publish_take(USER_TONES / "_last_take_raw.wav", y, sr)
            except Exception:
                pass
        y = trim_silence(y, sr)
        if len(y) < int(0.4 * sr):
            return {"ok": False, "msg": "Too short. Hold a steady note for at least 1 s."}
        if not tex and gate > 0:
            from analysis.denoise import spectral_gate

            y = spectral_gate(y, sr, strength=float(gate))
        if preview_audio is None:
            try:
                _publish_take(USER_TONES / "_last_take_gated.wav", y, sr)
            except Exception:
                pass
        if tex and f0_hint is None:
            seg = y[: int(4 * sr)].astype(np.float64)
            S = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
            fr = np.fft.rfftfreq(len(seg), 1.0 / sr)
            band = (fr > 60) & (fr < 1000)
            f0_hint = (
                float(fr[band][np.argmax(S[band])]) if band.any() and S[band].max() > 0 else 220.0
            )
            f0_hint = min(max(f0_hint, 60.0), 1000.0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            snap = analyze_timbre(
                y[: int(6 * sr)] if tex else y,
                sr=sr,
                name=name,
                denoise=not tex,
                window=None if tex else "auto",
                f0_hint=f0_hint,
                cross_check=False,
            )
        if not (np.isfinite(snap.get("f0_ref", 0)) and snap["f0_ref"] > 0):
            return {
                "ok": False,
                "msg": "No stable pitch. Hum or sing a held note; a moving melody works if one note is held somewhere.",
            }
        meta = snap.get("meta", {}) or {}
        warn = None
        if not tex:
            vr = float(meta.get("voiced_ratio", 1.0))
            cv = float(meta.get("f0_cv", 0.0))
            win_ok = meta.get("window_found", True)
            if not win_ok and (vr < 0.5 or cv > 0.15):
                if (keep_raw and behavior_audio is None and f0_hint is None
                        and getattr(self, "_technique_mode", "") in ("label_factor61", "label_intent60", "label_grace60", "label_shape59", "label_course", "label_residual", "label_residual_context", "label_stable", "label_contour56", "label_evolution", "label_context", "label_chain", "label_sequence", "label_gesture", "label_unified")):
                    from desktop.excitation_window import retry
                    refined = retry(self, source_audio, sr, name, y)
                    if refined is not None:
                        return refined
                if vr >= 0.85:
                    return {
                        "ok": False,
                        "msg": "Sounds like several notes at once. Use ♫ From a song to pull out one instrument.",
                    }
                return {
                    "ok": False,
                    "msg": "No steady note to capture. Hum or hold a single pitch for about 1 second, or turn on Texture mode.",
                }
            if cv > 0.09:
                warn = "Tip: hold a steadier note for a cleaner capture"
        try:
            from snapshot import save_snapshot

            save_snapshot(str(USER_TONES / "_last_capture.npz"), snap)
        except Exception:
            pass
        meta2 = dict(snap.get("meta", {}) or {})
        meta2["texture"] = tex
        snap["meta"] = meta2
        inst = build_instrument(
            snap, noise_level=0.6 if tex else 0.02, pick=float(self.params.get("pick", 0.5))
        )
        self._balance(inst)
        Hs = np.asarray(inst.H_steady, np.float64)
        nl = 0.6 if tex else self._auto_noise_level(Hs)
        inst.noise_level = nl
        meta2["noise_level"] = nl
        self.params["noise"] = nl
        self._swap_instrument(inst, snap)
        idx = np.arange(1, len(Hs) + 1)
        centroid = float((idx * Hs).sum() / (Hs.sum() + 1e-9))
        adj = (
            "Texture"
            if tex
            else "Bright"
            if centroid > 8
            else ("Warm" if centroid > 4 else "Mellow")
        )
        self._last_centroid = centroid
        self._capture_source = (snap, centroid, source_audio, sr)
        # The stable window is only for tone analysis. The Capture UI gates
        # native fitting by the duration of the full take it can audition.
        if preview_audio is not None:
            y = preview_audio
        take_s = round(len(y) / sr, 1)
        win_used = bool((snap.get("meta", {}) or {}).get("window_found"))
        n_bins = 96
        L = max(1, len(y) // n_bins)
        wave = [float(np.sqrt((y[i * L : (i + 1) * L] ** 2).mean())) for i in range(n_bins)]
        wmax = max(wave) or 1.0
        wave = [round(v / wmax, 3) for v in wave]
        n_onsets = self._count_onsets(y, sr)
        return {
            "ok": True,
            "name": name,
            "disp": adj + " Capture",
            "warn": warn,
            "wave": wave,
            "take_s": take_s,
            "n_onsets": n_onsets,
            "win_used": win_used,
            "f0": round(float(snap["f0_ref"]), 1),
            "n_harm": int((Hs > Hs.max() * 0.01).sum()),
            "harm": [float(x) for x in (Hs / (Hs.max() + 1e-9))[:24]],
            "noise": nl,
        }

    def play_take(self, t0=None, t1=None):
        """Preview the latest take."""
        import soundfile as sf

        from .bridge import USER_TONES
        from .playback import STOPPED, playback

        take = playback.request()

        p = USER_TONES / "_last_take_gated.wav"
        if not p.exists():
            return {"ok": False, "msg": "Nothing captured yet"}
        y, sr = sf.read(str(p), dtype="float32")
        if getattr(y, "ndim", 1) > 1:
            y = y.mean(axis=1)
        a = int(max(0.0, float(t0 or 0.0)) * sr)
        b = int(float(t1) * sr) if t1 else len(y)
        seg = y[a:b]
        if len(seg) < 100:
            return {"ok": False, "msg": "Empty span"}
        try:
            if not playback.play(take, seg, sr, device=self._out_dev, monitor=getattr(self, "engine", None)):
                return dict(STOPPED)
        except Exception as e:
            return {"ok": False, "msg": str(e)[:70]}
        return {"ok": True, "dur": round(len(seg) / sr, 3)}

    def stop_take(self):
        from .playback import playback

        playback.stop()
        return True

    def refine_capture(
        self, f0_hint=None, lo_hz=None, hi_hz=None, t0=None, t1=None, denoise="auto"
    ):
        """Re-capture the latest raw take with a band-pass, time selection, pitch hint or denoise setting."""
        import numpy as np
        import soundfile as sf

        from .bridge import USER_TONES

        raw = USER_TONES / "_last_take_raw.wav"
        if not raw.exists():
            return {"ok": False, "msg": "Nothing captured yet"}
        y, sr = sf.read(str(raw), dtype="float32")
        if getattr(y, "ndim", 1) > 1:
            y = y.mean(axis=1)
        # The selected stable note refines timbre. Keep the entire take for phrasing.
        full_take = y
        if lo_hz or hi_hz:
            from scipy.signal import butter, sosfiltfilt

            lo = max(20.0, float(lo_hz or 20.0))
            hi = min(sr / 2 - 200.0, float(hi_hz or sr / 2 - 200.0))
            if hi > lo + 50:
                sos = butter(4, [lo, hi], btype="band", fs=sr, output="sos")
                y = sosfiltfilt(sos, np.asarray(y, np.float64)).astype(np.float32)
        if t0 is not None or t1 is not None:
            from analysis.io import trim_silence

            y = trim_silence(y, sr)
            a = int(max(0.0, float(t0 or 0.0)) * sr)
            b = int(float(t1) * sr) if t1 else len(y)
            if b - a < int(0.35 * sr):
                return {"ok": False, "msg": "Selection too short. Drag a longer span."}
            y = y[a:b]
        gate = {"off": 0.0, "auto": 1.0, "strong": 1.6}.get(str(denoise), 1.0)
        return self._capture_audio(
            y,
            sr,
            name="capture",
            f0_hint=(float(f0_hint) if f0_hint else None),
            keep_raw=False,
            behavior_audio=full_take,
            gate=gate,
        )

    # ---- Timbre library ----
    @staticmethod
    def _tone_css(c, name=""):
        t = max(0.0, min(1.0, (float(c) - 2) / 12.0))
        lerp = lambda a, b, u: [a[i] + (b[i] - a[i]) * u for i in range(3)]
        s_t, g_t, r_t = (
            (190, 206, 220),
            (226, 192, 110),
            (234, 168, 146),
        )
        s_b, g_b, r_b = (116, 150, 184), (196, 148, 40), (212, 106, 82)
        top, bot = (
            (lerp(s_t, g_t, t * 2), lerp(s_b, g_b, t * 2))
            if t < 0.5
            else (lerp(g_t, r_t, (t - 0.5) * 2), lerp(g_b, r_b, (t - 0.5) * 2))
        )
        hx = lambda rgb: "".join(f"{int(v):02x}" for v in rgb)
        return (
            "linear-gradient(180deg,rgba(255,255,255,.44),rgba(255,255,255,.06) 15%,transparent 34%),"
            "linear-gradient(0deg,rgba(40,30,14,.23),transparent 42%),"
            f"linear-gradient(160deg,#{hx(top)},#{hx(bot)})"
        )

    def list_tones(self):
        """Default timbre plus user-saved tones."""
        from .bridge import USER_TONES

        out = [
            {
                "name": "__default__",
                "disp": "Synth Pad",
                "builtin": True,
                "css": self._tone_css(6.0, "Synth Pad"),
            }
        ]
        try:
            from snapshot import load_snapshot

            for f in sorted(USER_TONES.glob("*.npz")):
                if f.stem.startswith("_"):
                    continue
                from desktop.capture_pairs import behavior_for

                has_modes = False
                has_register = has_dynamic = has_contrast = has_continuous = has_span = has_acoustic = False
                matched, hybrid, native, detail, resonance, automatic = "", False, "", False, False, False
                disp, c, paired, trained = f.stem, 6.0, "", ""
                try:
                    m = load_snapshot(str(f)).get("meta", {}) or {}
                    disp = m.get("disp", f.stem)
                    c = float(m.get("centroid", 6.0))
                    paired = behavior_for(m, f.stem)
                    if paired and m.get("capture_id"):
                        from desktop.research_models import paired_model
                        trained = paired_model(m["capture_id"], f.stem)
                        if trained:
                            from desktop.match import matched_base, model_info
                            from desktop.hybrid_capture import METHOD
                            matched = matched_base(trained)
                            from desktop.native_capture import METHOD as NATIVE
                            info = model_info(trained)
                            hybrid = info.get("method") == METHOD
                            if info.get("method") == NATIVE:
                                native = info["base"]
                                detail = info.get("detail_version") == 2
                                resonance = detail and bool(info.get("resonance") or info.get("balance"))
                                automatic = bool(info.get("automatic"))
                                has_modes = bool(info.get('modal73'))
                                has_register = detail and bool(info.get("register"))
                                has_acoustic = bool(info.get("acoustics"))
                                has_span = has_acoustic and bool(info.get("span"))
                                has_continuous = has_span and bool(info.get("continuous"))
                                has_contrast = has_continuous and bool(info.get("contrast"))
                                has_dynamic = has_register and bool(info.get("dynamic"))
                except Exception:
                    pass
                out.append(
                    {"name": f.stem, "disp": disp, "builtin": False,
                     "behavior": paired, "trained": trained, "matched": matched, "hybrid": hybrid, "native": native, "modal73": has_modes, "automatic": automatic, "register": has_register, "dynamic": has_dynamic, "acoustic": has_acoustic, "span": has_span, "continuous": has_continuous, "contrast": has_contrast, "detail": detail, "resonance": resonance, "css": self._tone_css(c, disp)}
                )
        except Exception:
            pass
        return out

    def save_timbre(self, name, train=False, base=None, match=False):
        """Save one recording, independent of any subsequent keyboard preset switch."""
        from desktop.capture_pairs import save_capture

        try:
            return save_capture(self, name, train, base, match)
        except Exception as exc:
            return {"ok": False, "msg": str(exc)[:150]}

    def behavior_status(self, job_id=None):
        from desktop.capture_pairs import library_lock

        with library_lock:
            job = (getattr(self, "_capture_jobs", {}).get(job_id) if job_id
                   else getattr(self, "_beh_job", None))
            return dict(job) if job else {"state": "idle"}

    def load_tone(self, name, selection=None):
        """Load a tone from the library and hot-swap it."""
        from snapshot import load_snapshot

        ticket = self._begin_timbre(selection)
        if ticket is None:
            return {"ok": False, "msg": "Another timbre was selected"}
        path = self._default_path if name == "__default__" else self._tone_path(name)
        if path is None or not Path(path).exists():
            return {"ok": False, "msg": "Tone not found"}
        snap = load_snapshot(str(path))
        meta = snap.get("meta", {}) or {}
        disp = "Synth Pad" if name == "__default__" else meta.get("disp", name)
        return self._apply_snapshot(snap, name, disp, ticket)

    def _apply_snapshot(self, snap, name, disp, ticket):
        """Build the live instrument from a snapshot and hot-swap it into the real-time engine."""
        import numpy as np

        from synth.instrument import build_instrument

        meta = snap.get("meta", {}) or {}
        tex = bool(meta.get("texture"))
        inst = build_instrument(
            snap, noise_level=0.6 if tex else 0.02, pick=float(self.params.get("pick", 0.5))
        )
        self._balance(inst)
        Hs = np.asarray(inst.H_steady, np.float64)
        nl = 0.6 if tex else float(meta.get("noise_level") or self._auto_noise_level(Hs))
        inst.noise_level = nl
        idx = np.arange(1, len(Hs) + 1)
        centroid = float((idx * Hs).sum() / (Hs.sum() + 1e-9))
        if not self._swap_instrument(inst, snap, ticket=ticket, noise=nl, centroid=centroid):
            return {"ok": False, "msg": "Another timbre was selected"}
        return {
            "ok": True,
            "name": name,
            "disp": disp,
            "has_attack": bool(np.any(inst.attack_grain)),
            "has_noise": bool(np.any(inst.noise_table)),
            "f0": round(float(snap.get("f0_ref", 0)) or 0, 1),
            "harm": [float(x) for x in (Hs / (Hs.max() + 1e-9))[:24]],
            "noise": nl,
        }

    # ---- live stand-in for render-only (DDSP) timbres ----
    def _ddsp_ckpt(self, instrument):
        """Checkpoint path of a built-in or baked DDSP timbre, or None when the name is unknown."""
        from neural.neural_take import (
            USER_DDSP_DIR,
            available_instruments,
            timbre_ckpt,
            user_ddsp_instruments,
        )

        key = str(instrument or "")
        if key in available_instruments():
            return Path(timbre_ckpt(key, ui=True))  # the checkpoint the piano roll renders with
        if key in user_ddsp_instruments():
            return USER_DDSP_DIR / f"{key[5:]}.pt"
        return None

    PROXY_VERSION = 5  # 2: pitch map; 3: noise from the model's low-cut noise branch; 4: no residual attack grain; 5: trained harmonics only
    _PROXY_MIDI = tuple(range(36, 98, 2))  # sampled pitches: C2 to C7 in whole tones
    _PROXY_LOUD_Z = 0.2  # loudness (z units) the model is sampled at: the median of the control stream in app renders
    _PROXY_NOISE_KNOB = 0.2  # Air / Noise setting at which the stand-in has the model's own noise level

    def _ddsp_pitch_map(self, key):
        """Sample a DDSP timbre's decoder at steady pitches: {"f0": [P], "H": [P,K], "noise": [P]}.

        H is the harmonic amplitude vector the model produces for a held note at each pitch (harmonics above its Nyquist
        are zero, as in its own synthesis). noise is the RMS of its noise branch over the RMS of its harmonics, at the
        noise gain and low cut the piano roll renders with. "noise_spec" is the branch's band magnitudes at A4 with
        their frequencies ("noise_hz"), for the stand-in's noise color."""
        import numpy as np
        import torch

        from neural.neural_take import UI_NOISE_LOWCUT, ui_harm_max

        model = self._neural().voice(key).model
        dev = next(model.parameters()).device
        f0 = 440.0 * 2.0 ** ((np.asarray(self._PROXY_MIDI, np.float64) - 69.0) / 12.0)
        T = 400  # 1.6 s at 250 frames/s: the recurrent decoder has settled well before the frames that are read
        with torch.no_grad():
            f = torch.tensor(f0, dtype=torch.float32, device=dev).view(-1, 1, 1).expand(-1, T, 1).contiguous()
            z = torch.full_like(f, float(self._PROXY_LOUD_Z))
            amp, dist, nmag = model.dec(f, z)
            dist = dist / (dist.sum(-1, keepdim=True) + 1e-7)
            dist = dist * (f * model.harm.k < model.harm.sr / 2).float()
            hm = ui_harm_max(key, model.harm.sr)
            if hm:
                dist = dist * (model.harm.k <= float(hm)).float()  # trained harmonics only, as the piano roll renders
            H = (amp * dist)[:, -100:].median(dim=1).values.cpu().numpy().astype(np.float64)  # [P,K]
            nmag = nmag * model.noise_lowcut_gain(f, UI_NOISE_LOWCUT)  # as the piano roll renders it
            torch.manual_seed(0)
            nz = model.noise(nmag)[:, -(T // 2) * model.harm.hop :]
            n_rms = nz.pow(2).mean(dim=1).sqrt().cpu().numpy().astype(np.float64) * 0.6  # NeuralTake.render's noise_gain
            i_ref = int(np.argmin(np.abs(f0 - 440.0)))
            spec = nmag[i_ref, -100:].median(dim=0).values.cpu().numpy().astype(np.float64)
        h_rms = np.sqrt((H**2).sum(axis=1) / 2.0)
        return {
            "f0": f0,
            "H": H,
            "noise": n_rms / np.maximum(h_rms, 1e-9),
            "noise_spec": spec,
            "noise_hz": np.linspace(0.0, model.harm.sr / 2.0, len(spec)),
        }

    def load_timbre_proxy(self, instrument, selection=None):
        """Make the keys play a render-only timbre.

        A DDSP timbre has no real-time voice: the piano roll renders it offline. For live playing, one held note is
        rendered with the DDSP model and analyzed like a capture (attack, noise color, sustain motion), and the model's
        decoder is sampled at steady pitches from C2 to C7 for the harmonic amplitudes and noise level at each pitch
        (the pitch map). Both go into the real-time engine, so a key plays the spectrum the piano roll would render at
        that pitch. The snapshot is cached in the user tone folder as "_proxy_<name>.npz" (underscore files stay out of
        the tone list) and rebuilt when the checkpoint is newer or a different file. The piano roll still renders the model itself."""
        import warnings

        from snapshot import load_snapshot, save_snapshot

        from .bridge import USER_TONES

        key = str(instrument or "")
        ticket = self._begin_timbre(selection)
        if ticket is None:
            return {"ok": False, "msg": "Another timbre was selected"}
        ckpt = self._ddsp_ckpt(key)
        if ckpt is None:
            return {"ok": False, "msg": f"Unknown timbre {key!r}"}
        disp = key[5:] if key.startswith("ddsp:") else {"glass": "Wine Glass"}.get(key, key.capitalize())
        path = USER_TONES / f"_proxy_{self._safe_name(key.replace(':', '_'), 'ddsp')}.npz"
        try:
            if path.exists() and path.stat().st_mtime >= ckpt.stat().st_mtime:
                cached = load_snapshot(str(path))
                cm = cached.get("meta", {}) or {}
                if cm.get("proxy_ckpt") == ckpt.name and cm.get("proxy_version") == self.PROXY_VERSION:  # made from this checkpoint
                    return dict(self._apply_snapshot(cached, key, disp, ticket), proxy=True)
            import librosa
            import numpy as np

            from analysis.timbre import analyze_timbre

            held = [{"midi": 69, "start": 0.0, "len": 3.0, "vel": 100, "art": "pluck"}]
            y, sr = self._render_neural(held, key, {"behavior": None, "traj_gain": 0.0})  # flat pitch: a steady note to analyze
            y = np.asarray(y, np.float32)
            if sr != 44100:
                y = librosa.resample(y, orig_sr=sr, target_sr=44100)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                snap = analyze_timbre(y, sr=44100, name=key, denoise=False, window="auto", cross_check=False)
            if not (np.isfinite(snap.get("f0_ref", 0)) and snap["f0_ref"] > 0):
                return {"ok": False, "msg": f"No stable pitch in the {disp} render"}
            meta = dict(snap.get("meta", {}) or {})
            meta.update({"disp": disp, "proxy_of": key, "proxy_ckpt": ckpt.name, "proxy_version": self.PROXY_VERSION})
            snap["meta"] = meta
            pm = self._ddsp_pitch_map(key)
            snap["pitch_map"] = {k: pm[k] for k in ("f0", "H", "noise")}
            # Noise color from the model's own noise branch (constant in time), not from the analysis residual of the
            # rendered note: the residual also holds whatever the harmonic fit left over and comes out hissy.
            snap["attack_res"] = np.zeros(0, np.float32)  # the residual "attack grain" of a rendered note is not an attack
            centers = snap.get("noise_centers_hz")
            if centers is not None and float(np.max(pm["noise_spec"])) > 0:
                col = np.interp(np.asarray(centers, np.float64), pm["noise_hz"], pm["noise_spec"], right=0.0)
                snap["N_env"] = col[:, None].astype(np.float32)
            # Noise level from the model. The analyzed noise envelope has no fixed scale against the balanced harmonics,
            # so rescale it: at the Air / Noise setting _PROXY_NOISE_KNOB the engine's noise-to-harmonic ratio (noise
            # table RMS times the level, over the harmonic RMS) equals the model's at the reference pitch. The pitch
            # map scales it for other pitches.
            from synth.instrument import build_instrument

            probe = self._balance(build_instrument(snap, noise_level=0.02, pick=float(self.params.get("pick", 0.5))))
            ratio_ref = float(np.interp(np.log2(snap["f0_ref"]), np.log2(pm["f0"]), pm["noise"]))
            h_rms = float(np.sqrt((np.asarray(probe.H_steady, np.float64) ** 2).sum() / 2.0))
            t_rms = float(np.sqrt(np.mean(np.asarray(probe.noise_table, np.float64) ** 2)))
            if t_rms > 0 and ratio_ref > 0:
                snap["N_env"] = np.asarray(snap["N_env"], np.float64) * (ratio_ref * h_rms / (t_rms * self._PROXY_NOISE_KNOB))
                meta["noise_level"] = self._PROXY_NOISE_KNOB
            res = self._apply_snapshot(snap, key, disp, ticket)
            if not res["ok"]:
                return res
            meta["noise_level"] = res["noise"]  # the level in use, so later loads match
            USER_TONES.mkdir(parents=True, exist_ok=True)
            save_snapshot(str(path), snap)
            return dict(res, proxy=True)
        except Exception as e:
            return {"ok": False, "msg": str(e)[:80]}

    def rename_tone(self, name, new_name):
        from desktop.capture_pairs import behavior_for, editing_error, library_lock, publish
        from snapshot import load_snapshot

        if name == "__default__":
            return {"ok": False, "msg": "Cannot rename default"}
        safe = self._safe_name(new_name, "").lstrip("_")
        if not safe:
            return {"ok": False, "msg": "Empty name"}
        with library_lock:
            src, dst = self._tone_path(name), self._tone_path(safe)
            if src is None or not src.exists() or dst is None:
                return {"ok": False, "msg": "Tone not found"}
            if error := editing_error(self, name):
                return error
            if dst.exists() and dst != src:
                return {"ok": False, "msg": "Name already taken"}
            try:
                snap = load_snapshot(str(src))
                meta = snap["meta"]
                meta["disp"] = str(new_name).strip()
                meta.setdefault("captured_behavior", behavior_for(meta, name))
                publish(dst, snap, new=dst != src)
                if dst != src:
                    src.unlink()
                return {"ok": True, "name": safe, "disp": meta["disp"]}
            except Exception as exc:
                return {"ok": False, "msg": str(exc)[:100]}

    def delete_tone(self, name):
        from desktop.capture_pairs import editing_error, library_lock

        if name == "__default__":
            return {"ok": False, "msg": "Cannot delete default"}
        with library_lock:
            path = self._tone_path(name)
            if path is None:
                return {"ok": False, "msg": "Invalid tone name"}
            if error := editing_error(self, name):
                return error
            try:
                path.unlink()
                return {"ok": True}
            except Exception as exc:
                return {"ok": False, "msg": str(exc)[:60]}

    def set_adsr(self, a, d, s, r):
        self.engine.adsr = {
            "attack_ms": 5.0 + float(a) * 1000.0,
            "decay_ms": 20.0 + float(d) * 1000.0,
            "sustain": float(s),
            "release_ms": 50.0 + float(r) * 1400.0,
        }
        return True
