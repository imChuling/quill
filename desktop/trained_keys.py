"""Turn existing Quill DDSP models into playable keys without running Torch in PortAudio.

Only the attack is synchronous on the key router. A worker runs the same causal
model with a longer control horizon. Publish the complete buffer atomically.
The old spectral engine continues to own scheduling, pedal, gain and limiting.
"""
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

import numpy as np

from desktop.key_meter import Sustain
from desktop.key_pipeline import NoteAudio
from desktop.key_render import bind_decoder, offline_noise, submit_sustain
from desktop.key_synthesis import prepare_controls
from desktop.performance import play_key, response, warm_prefix
from runtime.engine import Engine

_WORKER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="Quill-DDSP")
_CONTINUATION = ThreadPoolExecutor(max_workers=1, thread_name_prefix="Quill-held")
_ATTACK = 40  # 160 ms of sound, not a wait for future MIDI events


def _buffer(audio, sr, long, extended=False, long_hold=False, *, window=None):
    """Crossfade into the most correlated nearby period, well past the onset."""
    n = len(audio)
    fade = min(int(.022 * sr), n // 8)
    end = n - int(.004 * sr)
    center = end - int((3.25 if long_hold else 1.82 if extended else .55 if long else .055) * sr)
    # An optional Studio playback window on the private voice only.
    if window is not None:
        end = min(end, round(window[0] * sr))
        center = end - round(window[1] * sr)
    radius = min(int(.012 * sr), center // 3)
    a = audio[end-fade:end]
    region = audio[center-radius-fade:center+radius]
    corr = np.correlate(region, a, "valid")
    energy = np.cumsum(np.r_[0., region.astype(float)**2])
    lag = int(np.argmax(corr / np.sqrt(energy[fade:] - energy[:-fade] + 1e-12)))
    restart = center - radius + lag
    mix = .5 - .5 * np.cos(np.linspace(0., np.pi, fade))
    a += mix * (audio[restart-fade:restart] - a)
    return audio[:end], restart


class _VoicePass(NamedTuple):
    """One note's decoder closure and the response state shared with its attack."""

    synthesize: Callable[[int], np.ndarray]
    length: int
    prefix: int
    contour: object
    motion89: object
    response90: object
    effort: Callable | None
    balance: object
    body89: object
    impact: bool
    state91: object
    support: object
    bank: object


class TrainedKeys:
    def __init__(self, instrument, sr, *, resonance=True, noise_mode="balanced", coupled=True, register=True, dynamic=True, acoustic=True, span=True, continuous=True, contrast=True):
        from neural.neural_take import NeuralTake, available_instruments, user_ddsp_instruments
        from neural.ddsp import SR, HOP

        if instrument not in available_instruments() + user_ddsp_instruments():
            raise ValueError("A trained model and its behavior library are required.")
        from desktop.match import matched_base, model_info

        from desktop.native_capture import native_base
        self.key = instrument
        self.native = native_base(instrument)
        info = model_info(instrument) if self.native else {}
        import os
        self.grain92 = None
        self.joint91 = None
        self.detail90 = None
        if info.get("detail90") and os.getenv("QUILL_DETAIL90", "on") == "on":
            from desktop.detail90 import Receiver
            self.detail90 = Receiver(info["detail90"])
            if info["detail90"].get("joint91") and os.getenv("QUILL_JOINT91", "on") == "on":
                from desktop.joint91 import Joint
                self.joint91 = Joint(info["detail90"]["joint91"])
                self.joint91.prime(self.detail90, _ATTACK, SR / HOP)
                if info["detail90"].get("grain92") and os.getenv("QUILL_GRAIN92", "on") == "on":
                    from desktop.grain92 import Grain
                    data = Grain(info["detail90"]["grain92"])
                    if data.table is not None or data.balance is not None:
                        self.grain92 = data
        self.body89 = None
        self.mode89 = os.environ.get("QUILL_TRIO89", "on")
        if info.get("body89") and self.mode89 in ("on", "motion", "tone"):
            from desktop.body89 import Body
            self.body89 = Body(info["body89"])
        self.expressive_detail = bool(resonance and info.get("detail_version") == 2)
        self.detail = info.get("detail_version") == 2
        from desktop.articulation import read_scale
        self.articulation_db = read_scale(info.get("articulation_db"))
        self.drive = float(info.get("drive", .16))
        if not -.04 <= self.drive <= .56:
            raise ValueError("Invalid DDSP calibration")
        self.match = matched_base(instrument)
        from desktop.hybrid import load
        self.hybrid = load(instrument, sr) if self.match else None
        self.sr, self.fps = sr, SR / HOP
        self.take = NeuralTake(device="cpu", ui_timbres=False)
        self.model = self.take.voice(instrument).model
        self._configure_tone(info, resonance, noise_mode, register)
        self.dynamic = None
        if dynamic and self.register and info.get("dynamic"):
            from desktop.dynamic import Dynamics
            self.dynamic = Dynamics(info["dynamic"], self.clarity, self.drive)
            self.model.dec.register_forward_hook(self.dynamic)
        self.acoustic = None
        if acoustic and self.clarity and info.get("acoustics"):
            from desktop.acoustics import AcousticResponse
            self.acoustic = AcousticResponse(info["acoustics"], self.clarity, self.drive)
        self.span = None
        if span and self.acoustic and info.get("span"):
            from desktop.span import KeyResponse
            self.span = KeyResponse(info["span"], self.acoustic)
        self.contrast = None
        self.continuous = None
        if continuous and self.span and info.get("continuous"):
            from desktop.continuum import Continuum
            self.continuous = Continuum(info["continuous"], self.span)
            if contrast and info.get("contrast"):
                from desktop.contrast import Contrast
                self.contrast = Contrast(info["contrast"])
                self.continuous.contrast = self.contrast
            self.model.dec.register_forward_hook(self.continuous)
        else:
            if self.acoustic is not None:
                self.model.dec.register_forward_hook(self.acoustic)
            if self.span is not None:
                self.model.dec.register_forward_hook(self.span)
        self.phase_slopes = None
        if self.continuous is not None:
            from desktop.phase_response import table
            self.phase_slopes = table(info.get("phase_response"))
            from desktop.fidelity import guarded_attack
            self.attack_support = guarded_attack(info.get("phase_response"))
        self.excitation = None
        if coupled and self.clarity and self.native:
            from desktop.excitation import Excitation
            dec = self.model.dec
            self.excitation = Excitation(dec.n_harm, dec.n_noise)
            self.excitation.paired_touch = self.contrast is not None
            dec.register_forward_hook(self.excitation)
            if self.dynamic is not None:
                self.dynamic.actions = self.excitation.state
            if self.continuous is not None:
                self.continuous.actions = self.excitation.state
                self.continuous.force = self.excitation.force
                self.continuous.local_response = self.excitation.local_response
        from desktop.nonlinear72 import Receiver
        self.nonlinear72 = Receiver(info)
        from desktop.modal73 import Bank
        self.modal73 = Bank(info.get('modal73'))
        self.modal_enabled = False
        from desktop.support74 import receiver
        self.receiver74 = receiver(info,instrument) if self.native else None
        from desktop.target78 import target_table
        self.target78 = target_table(info) if self.native else None
        from desktop.material79 import profile as material_profile
        value = info.get("motion80")
        self.motion80 = value if isinstance(value, float) and -3. <= value <= 3. else None
        self.material79 = material_profile(info.get("material79")) if self.target78 is not None else None
        self.capture_spectrum = None
        if self.clarity and info.get("capture_spectrum"):
            from desktop.capture_response import Spectrum
            self.capture_spectrum = Spectrum(info["capture_spectrum"], self.clarity, self.acoustic)
            self.model.dec.register_forward_hook(self.capture_spectrum)
        self.error = None
        # Calibrate once per model, never normalize each new key independently.
        self.gain = 1.
        # Use several pitches so a resonance or a weak fundamental at A4
        # cannot drive the whole keyboard into the bus limiter.
        reference = np.repeat(440. * 2**((np.arange(48, 85, 4) - 69) / 12), 48)
        ref = self._audio(reference, np.zeros(len(reference)))
        rms = np.sqrt(np.mean(ref[:len(ref)//10*10].reshape(10, -1)**2, axis=1))
        self.gain = .13 / max(.0001, float(np.percentile(rms, 90)))
        probe = self._audio(reference, np.full(len(reference), .45))
        self.response = response(ref * self.gain, probe)
        self._neutral = ref * self.gain
        self.losses = None
        _WORKER.submit(self._audio, np.full(_ATTACK, 440.), np.zeros(_ATTACK)).result()

    def calibrate_excitation(self):
        """Run once during selection, never during a key or audio callback."""
        if self.losses is not None or self.native or self.match:
            return
        from desktop.effort import loss_curve

        hz = np.repeat(440. * 2**((np.arange(48, 85, 4) - 69) / 12), 48)
        self.losses = loss_curve(self._neutral, self._audio(hz, np.full(len(hz), -1.7)))

    def _configure_tone(self, info, resonance, noise_mode, register):
        """Shared frozen receiver path for calibration and live playing."""
        self.resonance = bool(resonance and self.detail and info.get("resonance"))
        if self.resonance:
            from desktop.resonance import Response
            # NeuralTake owns a fresh voice. A model reload cannot alter an
            # already sounding note or the worker finishing its sustain.
            dec = self.model.dec
            dec.register_forward_hook(Response(info["resonance"], dec.n_harm))
        self.adaptation = None
        self.drive_span = .55
        if self.resonance and (info.get("voicing") or info.get("residual")):
            from desktop.voicing import Instrument
            self.adaptation = Instrument(dec, info)
            dec.register_forward_hook(self.adaptation)
        self.balance = None
        if resonance and self.detail and info.get("balance"):
            from desktop.generalize import Balance
            self.balance = Balance(info["balance"], self.model.dec.n_harm)
            self.model.dec.register_forward_hook(self.balance)
        self.clarity = None
        if self.native and self.expressive_detail and noise_mode != "original":
            from desktop.clarity import Clarity
            self.clarity = Clarity(self.native, self.model, noise_mode)
            self.model.dec.register_forward_pre_hook(self.clarity.register)
            self.model.dec.register_forward_hook(self.clarity)
        self.register = None
        if register and self.clarity and info.get("register"):
            from desktop.register import Register
            self.register = Register(info["register"], self.clarity)
            self.model.dec.register_forward_hook(self.register)

    def _audio(self, hz, loud):
        import torch
        import soxr
        from neural.ddsp import SR

        def tensor(a):
            return torch.as_tensor(a, dtype=torch.float32).view(1, -1, 1)

        with torch.inference_mode():
            y = self.model(tensor(hz), tensor(loud), noise_gain=.6, noise_gate_db=-1.)[0].numpy()
        if not np.isfinite(y).all():
            raise ValueError("Non-finite DDSP output")
        return soxr.resample(y, SR, self.sr) * self.gain

    def prepare_key(self, pitch, ctl, gesture, excitation, history):
        """Plan the decoder warm-up and the history to publish on success."""
        controls = prepare_controls(self, pitch, ctl, gesture, excitation)
        current = self.key, pitch, gesture.now, controls.hz, controls.loud
        hz, loud, prefix = warm_prefix(history, gesture.previous, gesture.now,
                                      self.key, pitch, controls.hz, controls.loud, self.fps)
        return (controls._replace(hz=hz, loud=loud), prefix), current

    def render_key(self, pitch, velocity, ctl=None, gesture=None, *, excitation=None, prepared=None):
        if prepared is None:  # Direct callers outside the bridge.
            controls = prepare_controls(self, pitch, ctl, gesture, excitation)
            prefix = 0
            if gesture is not None:
                hz, loud, prefix = gesture.prefix(self.key, pitch, controls.hz, controls.loud, self.fps)
                controls = controls._replace(hz=hz, loud=loud)
        else:
            controls, prefix = prepared
        voice = self._prepare_voice(pitch, velocity, ctl, gesture, controls, prefix)
        note, attack, deadline = self._start_note(pitch, gesture, controls, voice)
        return self._schedule_hold(note, gesture, attack, deadline, voice)

    def _prepare_voice(self, pitch, velocity, ctl, gesture, controls, prefix):
        hz, loud, clean, envelope, _, flow = controls
        # Snapshot once for the attack and worker continuations of this key.
        bank = self.modal73 if getattr(self, "modal_enabled", False) else None
        connected = getattr(gesture, "previous", -1) >= 0
        impact = getattr(gesture, "local_kind", "") in ("impact", "pulsed") or getattr(gesture, "held_restrike", False)
        strike = 1. if impact or not connected else .68
        gain = velocity / 110.

        body = self.hybrid.start(pitch, velocity, gesture, prefix, self.fps) if getattr(self, "hybrid", None) else None

        response = getattr(self, "adaptation", None)
        use_response = response is not None and hasattr(gesture, "boundary")
        amount = getattr(getattr(gesture,"boundary",None), "excitation", 1.)
        audio = bind_decoder(self._audio)
        def decode(length):
            if use_response:
                with response.key(prefix, amount):
                    y = audio(hz[:length], loud[:length])
            else:
                y = audio(hz[:length], loud[:length])
            return y

        motion = getattr(self, "excitation", None)
        plan = None
        force = None
        if motion is not None and hasattr(gesture, "boundary"):
            separate = hasattr(gesture, "identity_drive")
            if separate:
                from desktop.identity import plan as receiver_plan
                plan = receiver_plan(len(hz) - prefix)
            else:
                from desktop.excitation import curves
                player = gesture.player
                row = player.row
                plan = curves(player.bank.trajectories[row], player.bank.meta[row]["dur"],
                              gesture.boundary.strength, len(hz) - prefix)
            if plan is not None and not separate:
                from desktop.excitation import dynamics
                if hasattr(gesture, "learned_colour"):
                    from desktop.behavior_model import colour_plan
                    plan = colour_plan(plan, gesture)
                    if hasattr(gesture, "receiver"):
                        plan = gesture.receiver.plan(plan, self.fps)
                if hasattr(gesture, "sustain_colour"):
                    from desktop.sustain_motion import colour_plan
                    plan = colour_plan(gesture,plan)
                dynamics(gesture, ctl[2])
            if plan is not None and hasattr(gesture, "force_curve"):
                import torch
                x = gesture.force_curve
                force = torch.as_tensor(np.interp(np.arange(len(hz) - prefix),
                                                  np.arange(len(x)), x), dtype=torch.float32)

        # ContextVar values do not propagate to the worker threads.
        # Install the same note snapshot separately on every decoding pass.
        phase = getattr(gesture, "phase_response", None)

        support = getattr(gesture,"support74",None)
        body89 = getattr(gesture,"body89",None) if getattr(self,"mode89",None) != "motion" else None
        motion89 = getattr(gesture,"motion89",None)
        detail90 = getattr(self, "detail90", None) if body89 is not None else None
        response90 = None
        contact90 = None
        state91 = None
        grain = getattr(self, "grain92", None) if detail90 is not None else None
        balance = None
        effort = None
        if grain is not None:
            from desktop.grain92 import effort
            balance = grain.balance
        if detail90 is not None:
            response90 = detail90.prepare(pitch, motion89, getattr(gesture,"touch90",None), impact)
            joint = getattr(self, "joint91", None)
            if joint is not None:
                joint.bind(response90, pitch)
                if grain is not None:
                    grain.bind(response90, pitch, velocity)
                if joint.modal and support is not None:
                    support = joint.pump(support, getattr(gesture,"touch90",None))
                    state91 = support
            if bank is not None and support is not None and detail90.bank and detail90.bank.modes:
                bank = detail90.resonator(bank, support)
                contact90 = detail90.contact
        adapted = getattr(gesture, "capture_spectrum", False)
        contour = None
        if getattr(gesture, "phrase85", None) and not impact and adapted:
            from desktop.phrase85 import response_curve
            contour = response_curve(gesture.phrase85, self.receiver74, self.material79, self.sr)

        def synthesize(length):
            if not adapted:
                return synthesize_phase(length)
            from desktop.capture_response import ACTIVE
            drive = getattr(gesture, "action_drive", True)
            if hasattr(gesture, "response71"):
                drive = (drive, gesture.response71, getattr(gesture, "response72", None))
            if support is not None:
                drive = (getattr(gesture,"action_drive",True), getattr(gesture,"response71",None),
                         getattr(gesture,"response72",None),support)
            if body89 is not None and support is not None:
                drive = (*drive, (body89,pitch), response90)
            token = ACTIVE.set(drive)
            try:
                return synthesize_phase(length)
            finally:
                ACTIVE.reset(token)

        def synthesize_phase(length):
            if phase is None:
                return synthesize_profile(length)
            from desktop.phase_response import ACTIVE
            token = ACTIVE.set(phase)
            try:
                return synthesize_profile(length)
            finally:
                ACTIVE.reset(token)

        def synthesize_profile(length):
            profile = getattr(self, "acoustic", None)
            if profile is None:
                return synthesize_voice(length)
            response_map = getattr(self, "span", None)
            if response_map is not None:
                key_token = response_map.key.set(pitch)
            token = profile.touch.set(velocity)
            try:
                return synthesize_voice(length)
            finally:
                profile.touch.reset(token)
                if response_map is not None:
                    response_map.key.reset(key_token)

        def synthesize_voice(length):
            if clean is not None:
                with clean.key(prefix):
                    if plan is None:
                        y = decode(length)
                    else:
                        with motion.key(plan, prefix, velocity, adaptive=hasattr(gesture, "receiver"),
                                        force=force, local=getattr(gesture, "local_response", False)):
                            y = decode(length)
            else:
                y = decode(length)
            if body is not None:
                y = body.color(y, hz[:length])
            y = y[round(prefix*self.sr/self.fps):]
            if gesture is not None:
                shaper = getattr(gesture, "boundary", gesture)
                y = shaper.shape(y, self.sr, self.fps)
                if hasattr(shaper, "receiver"):
                    from desktop.receiver import settle
                    y = settle(y, self.sr, self.fps, shaper.goal, shaper.receiver)
            elif envelope is not None:
                y = envelope.shape(y, self.sr)
            plan80 = getattr(gesture, "structure80", None)
            if flow is not None and length > prefix + _ATTACK:
                from desktop.flow75 import realize
                y = realize(y, self.sr, flow)
            if plan80 is not None and length > prefix + _ATTACK:
                from desktop.structure80 import render as organize
                y = organize(y, self.sr, plan80)
            if flow is not None and length > prefix + _ATTACK:
                if getattr(gesture, "material79", None) is not None:
                    from desktop.material79 import render as respond
                    directional = self.motion80 if plan80 and plan80["dynamic"] else None
                    y = respond(y, self.sr, pitch, gesture.material79, flow.strength, directional)
            if support is not None and support.cycle is not None and length > prefix + _ATTACK:
                from desktop.support74 import correct_cycle
                y = correct_cycle(y, self.sr, support)
            if bank is not None and bank.modes:
                from desktop.support74 import resonate
                y = resonate(bank, support, y, self.sr, pitch, velocity, strike)
                if contact90 is not None:
                    contact90(y, self.sr, pitch, support, strike, getattr(gesture, "touch90", None))
            if contour is not None and length > prefix + _ATTACK:
                contour.apply(y)
            if length > prefix + _ATTACK:
                if motion89 is not None:
                    motion89.apply(y,self.sr)
                if response90 is not None:
                    response90.onset(y,self.sr)
                if grain is not None:
                    effort(y, self.sr, motion89, getattr(gesture, "touch90", None), balance is not None)
                if body89 is not None and body89.pair is not None:
                    y = body89.ring(y,self.sr,pitch,impact,state91,balance)
            return y * gain

        return _VoicePass(synthesize, len(hz), prefix, contour, motion89, response90,
                          effort, balance, body89, impact, state91, support, bank)

    def _start_note(self, pitch, gesture, controls, voice):
        envelope, release = controls.envelope, controls.release
        contour, motion89, response90 = voice.contour, voice.motion89, voice.response90
        body89, balance = voice.body89, voice.balance
        bank, support = voice.bank, voice.support
        attack = voice.synthesize(voice.prefix + _ATTACK)
        join = getattr(gesture, "join", .024)
        link86 = getattr(gesture, "trajectory86", {}).get("legato")
        if link86 and gesture.previous >= 0:
            _, depth, rise, intensity = link86
            # The old voice fades quadratically. Carry it slightly longer
            # for shallow measured joins and slow incoming attacks.
            overlap = min(.046, .024 + .25*rise + .001*(6-depth))
            join += intensity * max(0., overlap-join)
        if gesture is not None and gesture.previous >= 0:
            size = int(join*self.sr)
            if getattr(self, "native", ""):
                gesture.entry(attack, self.sr)
                target = getattr(gesture, "separation", None)
                if target is not None:
                    target.realize(attack, self.sr, join)
                    if getattr(gesture, "fidelity_join", False):
                        from desktop.fidelity import connection
                        connection(attack, self.sr, gesture, join)
                portable = getattr(gesture, "portable", None)
                if portable is not None:
                    gesture.portable_gain = portable.realize(attack, self.sr, join, gesture, self.fps)
            # Complement the previous voice's quadratic release in power.
            attack[:size] *= np.sqrt(1 - np.linspace(1., 0., size)**4)
        else:
            # On a re-strike the incoming note and previous voice still
            # overlap, but the legacy router intentionally starts a new attack.
            portable = getattr(gesture, "portable", None)
            if portable is not None:
                gesture.portable_gain = portable.realize(
                    attack, self.sr, join, gesture, self.fps, restrike=True)
            attack[:int(.003*self.sr)] *= np.linspace(0., 1., int(.003*self.sr))
        if getattr(gesture, "entry79", None) is not None:
            from desktop.position79 import render as shape_entry
            shape_entry(attack, self.sr, gesture.entry79)
        if getattr(gesture, "join81", None) is not None:
            from desktop.technique81 import connect
            connect(attack, self.sr, gesture.join81)
        if getattr(gesture, "touch84", None) is not None:
            from desktop.touch84 import render as render_touch
            render_touch(attack, self.sr, pitch, gesture.touch84, self.receiver74,
                         self.material79, self.motion80)
        if contour is not None:
            contour.anchor(attack, gesture.phrase85)
            contour.apply(attack)
        if link86 and gesture.previous >= 0:
            from desktop.trajectory86 import connect as connect86
            connect86(attack, self.sr, link86)
        if motion89 is not None:
            motion89.apply(attack,self.sr)
        if response90 is not None:
            response90.onset(attack,self.sr)
        if voice.effort is not None:
            voice.effort(attack, self.sr, motion89, getattr(gesture, "touch90", None), balance is not None)
        if body89 is not None and body89.pair is not None:
            attack = body89.ring(attack,self.sr,pitch,voice.impact,voice.state91,balance)
        note = NoteAudio(_buffer(attack.copy(), self.sr, False), release)
        note.join = join
        if envelope is not None and envelope.fall:
            from desktop.effort import decay
            note.energy_decay = decay(envelope.fall, self.sr)
        # Include time queued behind the previous key in the sustain budget.
        deadline = time.monotonic() + .29 if getattr(gesture, "articulated", False) else None

        if gesture is not None:
            note.tail = gesture.tail(self.sr, release)
            if hasattr(gesture, "energy_release"):
                from desktop.energy import set_release
                set_release(note, gesture, self.sr)
            if support is not None and not support.impact:
                from desktop.support74 import release as supported_release
                note.tail = supported_release(round(support.rate,1),self.sr)
                if bank is not None and bank.modes:
                    from desktop.support74 import tail_basis
                    note.ring_basis = tail_basis(self.sr, pitch, tuple(bank.modes), len(note.tail))

        if contour is not None and note.tail is not None:
            note.tail, note.long85 = contour.tails(note.tail)

        return note, attack, deadline

    def _schedule_hold(self, note, gesture, attack, deadline, voice):
        synthesize, prefix, length = voice.synthesize, voice.prefix, voice.length
        timing = note.sustain_timing = Sustain(len(note.data[0]))

        def splice(short, long, when):
            pos = int(when * self.sr)
            size = int(.025 * self.sr)
            long[:pos] = short[:pos]
            x = long[pos:pos+size]
            x += (short[pos:pos+size] - x) * np.linspace(1., 0., size)

        # A continuing key gets a longer, phase-aligned buffer. Reserve the
        # first worker for prompt attacks even while a prior note sustains.
        def continue_hold(first, deadline):
            try:
                while not note.cancelled:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    time.sleep(min(.012, remaining))
                if note.cancelled:
                    return
                full = synthesize(length)
                if not note.cancelled:
                    splice(first, full, .62)
                    note.data = _buffer(full, self.sr, True, True, True)
                    note.complete = True
            except Exception as exc:
                self.error = str(exc)[:120]
                print("[DDSP] continuation unavailable:", self.error)

        def finish():
            if note.cancelled:
                return
            try:
                if getattr(gesture, "long_hold", False):
                    first = synthesize(prefix + round(.86 * self.fps))
                    splice(attack, first, .103)
                    note.data = _buffer(first.copy(), self.sr, True)
                    timing.publish()
                    if gesture.streaming:
                        note.continuation = _CONTINUATION.submit(
                            continue_hold, first, deadline or time.monotonic() + .29)
                    else:
                        continue_hold(first, 0.)
                    return
                full = synthesize(length)
                # Prefix and continuation use the same oscillator phase.
                # Crossfade the two independent noise realizations.
                cut = int(.103*self.sr)
                size = int(.025*self.sr)
                full[:cut] = attack[:cut]
                full[cut:cut+size] += (attack[cut:cut+size] - full[cut:cut+size]) * np.linspace(1., 0., size)
                note.data = _buffer(full, self.sr, True, getattr(gesture, "extended", False),
                                    window=getattr(self, "sustain_window", None))
                timing.publish()
                note.complete = True
            except Exception as exc:
                self.error = str(exc)[:120]
                print("[DDSP] sustain unavailable:", self.error)

        note.future = submit_sustain(_WORKER, finish)
        return note


class _Playing:
    def __init__(self, event):
        self.note = event.note
        self.sound = event.value
        self.pos = 0.
        self.age = 0
        self.decay = getattr(self.sound, "energy_decay", None)
        self.pedal = False
        self.remaining = self.tail = None
        self.ring_tail = None

    def fade(self, samples):
        if self.remaining is None:
            self.remaining = self.length = max(1, samples)
            self.sound.cancelled = True

    def release_key(self, sr):
        if self.remaining is None:
            self.tail = self.sound.tail
            if self.age >= .65 * sr:
                self.tail = getattr(self.sound, "long85", self.tail)
            basis = getattr(self.sound,'ring_basis',None)
            if basis is not None:
                self.ring_tail = basis.snapshot(self.sound.data[0], int(self.pos))
            self.fade(len(self.tail) if self.tail is not None else int(.14*sr*self.sound.release))

    def mix(self, buf, ticks, rate):
        audio, start = self.sound.data
        p = self.pos + ticks * rate
        n = len(audio)
        over = p >= n
        if over.any():
            p[over] = start + (p[over] - start) % (n - start)
        self.pos = p[-1] + rate
        idx = p.astype(np.intp)
        x = audio[idx]
        y = audio[np.where(idx+1 < n, idx+1, start)]
        x = x + (y-x)*(p-idx)
        if self.decay is not None:
            # Wall-clock decay must not follow the sustain buffer's wrap
            # or a pitch-bend rate. The lookup is prepared on key-down.
            count = min(len(x), len(self.decay) - self.age)
            if count <= 0:
                return False
            x[:count] *= self.decay[self.age:self.age+count]
            x[count:] = 0.
        self.age += len(x)
        if self.remaining is not None:
            if self.tail is None:
                x *= np.maximum(0., (self.remaining - ticks) / self.length)**2
            else:
                pos = self.length - self.remaining
                count = min(self.remaining, len(x))
                if self.ring_tail is not None:
                    self.sound.ring_basis.mix(self.ring_tail, x[:count], pos)
                x[:count] *= self.tail[pos:pos+count]
                x[count:] = 0.
            self.remaining -= len(buf)
        buf += x
        return self.remaining is None or self.remaining > 0


class DesktopEngine(Engine):
    """Add a playback lane to Quill's existing block scheduler."""

    def __init__(self, *args, **kwargs):
        self.trained = []
        self.short_loops = 0
        super().__init__(*args, **kwargs)
        self._ticks = np.arange(self.blocksize, dtype=float)

    def reset(self):
        for voice in self.trained:
            voice.sound.cancelled = True
        self.trained.clear()
        super().reset()

    def _apply_event(self, ev):
        if ev.kind in ("ctl", "ctl_legato") and isinstance(ev.value, NoteAudio):
            for voice in self.trained:
                if voice.note == ev.note or (ev.kind == "ctl_legato" and voice.note == ev.note2):
                    voice.fade(int(getattr(ev.value, "join", .024)*self.sr))
            if len(self.trained) >= len(self.pool):
                self.trained.pop(0).sound.cancelled = True
            self.trained.append(_Playing(ev))
            return
        if self.trained:
            for voice in self.trained:
                if ev.kind == "off" and ev.note == voice.note:
                    if self._pedal_down:
                        voice.pedal = True
                    else:
                        voice.release_key(self.sr)
                if ev.kind == "pedal" and ev.value < .5 and voice.pedal:
                    voice.release_key(self.sr)
        super()._apply_event(ev)

    def _render_segment(self, buf, a, b):
        super()._render_segment(buf, a, b)
        if self.trained and b > a:
            for voice in self.trained[:]:
                if not voice.sound.complete and voice.remaining is None and voice.pos+b-a >= len(voice.sound.data[0]):
                    self.short_loops += 1
                if not voice.mix(buf[a:b], self._ticks[:b-a], 2**(self._bend_st/12.)):
                    self.trained.remove(voice)


def render_keys(bridge, notes, behavior, *, expected_voice=None):
    """Play a roll through the keyboard model using a private phrase cursor."""
    import copy

    with bridge._key_lock:
        player = copy.copy(bridge)
        if behavior and (not getattr(player, "_live_ready", False) or player._live_behavior != behavior):
            raise ValueError("Wait until the selected behavior has loaded.")
        if expected_voice is not None and player._trained is not expected_voice:
            raise ValueError("The timbre changed before rendering. Select it again.")
        # Keep the model and its hooks, but freeze per-render switches. The
        # live UI may change the original voice between any two roll notes.
        player._trained = copy.copy(player._trained)
        if hasattr(player._trained, "modal_enabled"):
            player._trained.modal_enabled = player._modal_response
        player.params = dict(bridge.params)
        template = getattr(player, "_roll_template", None)
        if template is None and player._live_player is not None:
            # Explicitly constructed research bridges may not have a loader.
            player._live_player = player._live_player.fork()
        if getattr(player, "_live_src", None) is not None:
            bank, envelope = player._live_src
            player._live_src = (bank.clone() if hasattr(bank, "clone") else copy.deepcopy(bank), envelope)
    if template is not None:
        player._live_player = template.fork()
    with offline_noise():
        return _render_roll(player, notes, behavior)


def _render_roll(player, notes, behavior):
    from neural.loudness import level

    factory = getattr(player.engine, "roll_mixer", None)
    eng = factory() if factory else DesktopEngine(player.engine.instrument, eval_mode=True)
    # The private export cursor must see the offline device. Inheriting the
    # live stream defers the sustain past the exporter's completion check.
    player.engine = eng
    events = player._gi.notes_to_events(notes)
    vib = {(t, m) for t, kind, m, _, value, _ in events if kind == "note_vibrato" and value}
    plan = []
    for t, kind, m, v, value, prev in events:
        if kind == "off":
            if player._live_player is not None:
                player._live_player.release(m, t)
            plan.append((t, kind, m, v, value, prev))
        elif kind in ("on", "legato", "slide"):
            art = "pluck" if kind == "on" else kind
            label = 1 if (t, m) in vib else player._live_art_label(art, prev)
            request_plan = None
            if (behavior and getattr(getattr(player, "_key_pipeline", None), "use_recorded_techniques", True)
                    and getattr(player, "_technique_mode", "").startswith("label_")):
                from desktop.labels import choose_label
                # The written score always takes precedence over the live
                # latch and CC1, including the explicit off of straight notes.
                request = ("both" if kind == "legato" else "vibrato") if (t, m) in vib else (
                    "plain" if kind == "on" else kind)
                request_plan = choose_label(player, m, v, prev, art, t, request)
                if request_plan is not None:
                    label = 2 if request_plan[0].slide is not None else 0
                    if art == "slide" and label == 0:
                        art = "legato"
            note = play_key(player, player._trained, m, v, art, prev, label, t, behavior, plan=request_plan)
            note.future.result()
            if not note.complete:
                raise ValueError("Could not generate DDSP sustain")
            plan.append((t, "ctl" if kind == "on" else "ctl_legato", m, v, note, prev))
    from desktop.local_drive import MODES as local_modes
    long_tail = ("label_energy", "label_envelope", "label_drive", "label_shape") + local_modes
    margin = 1.1 if getattr(player, "_technique_mode", "") in long_tail else .5
    end = max((t for t, *_ in events), default=0.) + margin
    audio = eng.render_offline(plan, end)
    if eng.error_flag:
        raise ValueError("Trained key render failed")
    return level(audio, eng.sr), eng.sr
