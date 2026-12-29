"""Bound the private DDSP decoder to its trained register without moving the note.

The player controls the oscillator. Suppression applies only to the existing
noise bands. No EQ on the final mix, recorded sound or new synthesis branch.
"""

from contextlib import contextmanager
from contextvars import ContextVar

from weakref import proxy

import torch

from neural.ddsp import SR, HOP
from neural.neural_take import UI_TIMBRE_F0_FLOOR, ui_harm_max


class Clarity:
    """Installed only on an individual native keyboard voice, never the paper model."""

    def __init__(self, base, model, mode="clean"):
        self.model = proxy(model)
        self.floor = UI_TIMBRE_F0_FLOOR.get(base)
        self.cap = ui_harm_max(base, SR)
        self.harm = torch.arange(1, model.dec.n_harm + 1, dtype=torch.float32)
        self.state = ContextVar("quill_clear_voice", default=None)
        if mode not in ("clean", "balanced"):
            raise ValueError("Unknown keyboard noise setting")
        self.mode = mode
        self.sub_db, self.body_db = (-33.0, -31.0) if mode == "clean" else (-23.0, -25.0)

    @contextmanager
    def key(self, prefix):
        token = self.state.set((prefix, None))
        try:
            yield
        finally:
            self.state.reset(token)

    def register(self, module, args):
        selected = self.state.get()
        if selected is None:
            return
        f = args[0]
        self.state.set((selected[0], f))
        if self.floor:
            # A smooth knee on conditioning only. The parent synth still
            # receives the exact MIDI/vibrato/slide trajectory, even below G3.
            low = 1.035 * self.floor
            width = 0.05 * self.floor
            safe = f.clamp_min(low) + (width - (f - low).abs()).clamp_min(0).square() / (4 * width)
            return (safe, *args[1:])

    def __call__(self, module, args, output):
        selected = self.state.get()
        if selected is None:
            return output
        offset, f = selected
        amp, h, noise = output
        # Avoid abruptly switching a high partial on and off around Nyquist.
        hz = f * self.harm
        taper = ((SR / 2 - hz) / 420.0).clamp(0, 1)
        if self.cap:
            taper[:, :, self.cap :] = 0.0
        adjusted = h * taper
        # Preserve energy of the *supported* partials, never restore power
        # from a discarded untrained high harmonic.
        active = (hz < SR / 2) & (taper > 0)

        def level(v):
            return (v * active).norm(dim=-1, keepdim=True) / (v.sum(-1, keepdim=True) + 1.0e-7)

        norm = level(h)
        amp = amp * (norm + 1.0e-9) / (level(adjusted) + 1.0e-9)

        # Approximate relative RMS of the filtered uniform noise, using
        # the existing 0.6 playback gain. Separate rumble from bow and air.
        rms = (norm * output[0] * 0.7071).clamp_min(1.0e-7)
        high = self.model.noise_lowcut_gain(f, 1.0)
        time = (torch.arange(f.shape[1]) - offset) * (HOP / SR)
        # Leave more room for the instrument's initial excitation.
        onset = torch.where(time >= 0, torch.exp(-time.clamp_min(0) / 0.045), 0.0)[None, :, None]

        def limit(weights, db):
            power = (weights * 0.6).square().mean(-1, keepdim=True) / 3
            return weights * torch.rsqrt(1.0 + power / (rms.square() * 10 ** (db / 10)))

        n = limit(noise * high, self.body_db + 8.0 * onset) + limit(noise * (1 - high), self.sub_db)
        return amp, adjusted, n
