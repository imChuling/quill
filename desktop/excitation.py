"""Optional desktop rendering of relative timbral motion on captured keys.

Only dimensionless, note-relative controls cross from a performance to a
receiver. No waveform, instrument identity, absolute centroid or new DDSP input.
"""

from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d

from neural.ddsp import HOP, SR

FPS = SR / HOP
# Settings evaluated on five private captures. These are acoustic proxy
# controls, not estimates of physical bow force or mouthpiece pressure.
SCALE = 1.24
REJECT = 0.16
FOLLOW = 0.36
FRICTION = 2.2


def curves(trajectories, duration, strength, count):
    """Read the performance on its original clock; discard trailing release."""
    a = np.asarray(trajectories, dtype=float)
    if (
        a.shape != (4, 48)
        or not np.isfinite(a).all()
        or not 0.065 <= duration <= 60
        or not 0 < strength <= 4
    ):
        return None
    t = np.arange(count) / FPS
    phase = np.clip(t / duration, 0, 1)
    # Medians exclude the potentially unvoiced ends of the source note.
    e, c, n = a[1:] - np.median(a[1:, 10:35], axis=1, keepdims=True)
    pos = np.linspace(0, 1, 48)
    energy, colour, air = gaussian_filter1d(
        np.stack([np.interp(phase, pos, z) for z in (e, c, n)]), 0.012 * FPS, axis=1
    )
    # The broadband floor can lift the centroid as the note fades. Reject
    # the part of the apparent brightening accompanied by loss of tonality.
    brightness = colour - REJECT * air
    weight = np.clip((0.90 - phase) / 0.23, 0, 1) * np.clip((energy + 2.5) / 1.8, 0, 1)
    weight *= min(strength, 1.5) * np.clip(t / 0.012, 0, 1)
    return torch.as_tensor(
        np.stack([np.clip(brightness, -0.45, 0.45), np.clip(air, -0.35, 0.35), weight]),
        dtype=torch.float32,
    )


class Excitation:
    """Modulate the receiver's own partials after the clean voice constraints."""

    def __init__(self, n_harm, n_noise):
        self.paired_touch = False
        self.state = ContextVar("excitation", default=None)
        self.local_response = ContextVar("local_response", default=False)
        self.force = ContextVar("drive_force", default=None)
        self.adaptive = ContextVar("adaptive_receiver", default=False)
        self.k = torch.arange(1, n_harm + 1, dtype=torch.float32)
        self.axis = torch.log2(self.k)
        self.bands = torch.linspace(0, SR / 2, n_noise)

    @contextmanager
    def key(self, plan, offset, velocity, *, adaptive=False, force=None, local=False):
        local_token = self.local_response.set(local)
        scope = self.adaptive.set(adaptive)
        force_token = self.force.set(force)
        token = self.state.set((plan, offset, velocity))
        try:
            yield
        finally:
            self.state.reset(token)
            self.local_response.reset(local_token)
            self.force.reset(force_token)
            self.adaptive.reset(scope)

    def __call__(self, module, args, output):
        state = self.state.get()
        if state is None:
            return output
        plan, p, velocity = state
        amp, h, noise = output
        n = h.shape[1] - p
        if n <= 0:
            return output
        c, air, weight = plan[:, :, None].unbind()
        a = h[:, p:]
        # Compare to a fixed early body window shared by the short attack
        # and the asynchronous sustain. Avoid double-counting motion already
        # produced by the receiver. No waiting for a future MIDI event.
        centre = torch.log2(
            (a * self.k).sum(-1, True).clamp_min(1e-8) / a.sum(-1, True).clamp_min(1e-8)
        )
        ref = slice(min(n - 1, 16), min(n, 32))
        predicted = centre - centre[:, ref].mean(1, True)
        desired = c - (weight * c).sum(0, True) / weight.sum().clamp_min(1e-6)
        slope = SCALE * weight[:n] * (desired[:n] - FOLLOW * predicted)
        if self.adaptive.get():
            from desktop.receiver import spectral_slope
            slope = spectral_slope(a, self.k, self.axis, desired[:n], predicted, weight[:n], slope)
        touch = float(np.clip((velocity - 96) / 64.0, -1.0, 0.55))
        # Paired receiver profiles already map velocity to each harmonic.
        # A second, universal brightness offset would duplicate the accent.
        if not self.paired_touch:
            slope = slope + 0.095 * touch
        # Preserve harmonic RMS at each frame after the noise protection,
        # including the later unit-sum normalization used by HarmonicSynth.
        tilt = (slope * self.axis).clamp(-0.85, 0.85)
        changed = a * torch.exp2(tilt)

        def level(x):
            return x.norm(dim=-1, keepdim=True) / (x.sum(-1, keepdim=True) + 1e-7)

        new_amp = amp[:, p:] * (level(a) + 1e-8) / (level(changed) + 1e-8)
        # Release attenuation only when the donor is more diffuse. Never
        # open new bins or amplify the noise left by the clarity limiter.
        band = ((self.bands - 650) / 1400).clamp(0, 1)
        mask = torch.exp2(FRICTION * weight[:n] * air[:n].clamp(max=0) * 3.0 * band)

        force = self.force.get()
        if force is not None:
            # A dying or interrupted gesture must not expose more hiss as
            # the decoder softens. Only attenuate existing noise bands.
            quiet = (-force[:n]).clamp(0, 1).view(1, n, 1)
            mask = mask * torch.exp2(-.62 * quiet * band)

        def join(x, y):
            return torch.cat((x[:, :p], y), dim=1) if p else y

        return join(amp, new_amp), join(h, changed), join(noise, noise[:, p:] * mask)


def dynamics(gesture, fps):
    """Keep intra-note pressure changes separate from phrase accents and MIDI velocity."""
    b = gesture.boundary
    p = gesture.player
    m = p.bank.meta[p.row]
    r = p.bank.reference
    t = np.arange(len(b.goal)) / fps
    # Avoid the inter-note dip, the uncertain tail and the release of a held key.
    dur = m["dur"]
    w = np.clip((t - 0.084) / 0.052, 0, 1) * np.clip((0.88 - t / dur) / 0.20, 0, 1)
    # Protect the predicted transition on a rapid run. Never gate a held key.
    beat = np.clip(b.interval, 0.11, 0.85)
    w *= 1 - 0.85 * np.exp(-0.5 * ((t - beat) / 0.048) ** 2)
    if w.sum() < 3:
        return
    loc = (m["t_on"] + np.minimum(t, 0.90 * dur) - r.level_start) / r.level_hop
    orig = np.interp(loc, np.arange(len(r.levels)), r.levels)
    err = gaussian_filter1d((orig - m["level_db"]) * b.strength - b.goal, 0.010 * fps)
    center = (t > 0.25 * beat) & (t < 0.75 * beat) & (w > 0.05)
    if center.any():
        # Preserve the level of a typical body frame. Median of differences
        # is biased if the new contour reverses the order of loud and soft frames.
        err -= np.median(b.goal[center] + err[center]) - np.median(b.goal[center])
    else:
        err -= np.average(err, weights=w)
    reliability = np.clip((beat - 0.13) / 0.18, 0.3, 1.0) * np.clip(
        (dur - 0.13) / 0.14, 0.0, 1.0
    )
    delta = w * reliability * np.clip(0.78 * err, -3.2, 3.2)
    if hasattr(gesture, "flow_weight"):
        # The earlier label lookup can choose a different row for pitch.
        # Do not pull the new amplitude path toward that unrelated row.
        delta *= 1.0 - gesture.flow_weight
    b.goal = np.clip(b.goal + delta, -48.0, 11.0)
