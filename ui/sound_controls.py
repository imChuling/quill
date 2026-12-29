"""Optional desktop output processing. The model, trajectories and stored takes stay untouched."""
from dataclasses import dataclass
from math import exp, pi

import numpy as np
from scipy.signal import lfilter


@dataclass(frozen=True)
class KeyShape:
    tilt: float = .5
    soften: float = 0.
    settle: float = 0.
    body: float = 1.
    trim: float = 0.
    depth: float = .5
    rate: float = .5
    slide: float = .5
    pick: float = .5
    air: float = .5
    touch: float = .5
    spread: float = 0.

    @property
    def decoder_active(self):
        return not (self.depth == self.rate == self.slide == self.air == self.touch == .5)

    @property
    def mix_active(self):
        return not (self.tilt == self.pick == .5 and self.soften == self.settle == self.trim == 0. and self.body == 1.)

    @property
    def bypass(self):
        return self == NEUTRAL


NEUTRAL = KeyShape()


def settings(values):
    # All fields are normalized UI coordinates. Snapshot a complete note at once.
    return KeyShape(*(float(values.get(k, v)) for k, v in vars(NEUTRAL).items()))


class KeyOutput:
    """A per-key insert around the existing desktop player's mix operation."""

    def __init__(self, player, sr, scratch, shape):
        self.player = player
        self.sr = sr
        self.scratch = scratch
        self.shape = shape
        self.soft = round(.16 * sr * shape.soften)
        self.settle = round((.025 + shape.settle * .95) * sr)
        self.body = 10. ** (-.6 * (1 - shape.body))
        self.tilt = Shelf(shape.tilt, sr) if shape.tilt != .5 else None
        self.pick = 10. ** (.6 * (shape.pick - .5)) - 1.
        self.attack_length = round(.065 * sr)
        self.released = False

    def __getattr__(self, name):
        return getattr(self.player, name)

    @property
    def pedal(self):
        return self.player.pedal

    @pedal.setter
    def pedal(self, value):
        self.player.pedal = value

    def release_key(self, sr):
        if self.player.remaining is None:
            self.released = True
        self.player.release_key(sr)

    def mix(self, buf, ticks, rate):
        # Render just this voice. A new onset must never duck another held note.
        x = self.scratch[:len(buf)]
        x.fill(0)
        v = self.player
        age = v.age
        remaining = v.remaining
        active = v.mix(x, ticks, rate)
        # After the receiver has restored its target level, before bus limiting.
        # Use absolute key age so block boundaries and pedal do not retrigger it.
        if self.pick and age < self.attack_length:
            n = min(len(x), self.attack_length - age)
            phase = (age + ticks[:n]) * (np.pi / (2 * self.attack_length))
            x[:n] *= 1. + self.pick * np.cos(phase) ** 2
        if self.tilt:
            self.tilt.apply(x)
        if age < self.soft:
            x *= np.minimum((age + ticks) / self.soft, 1.)
        if self.body != 1.:
            t = np.clip((age + ticks - self.soft) / self.settle, 0., 1.)
            x *= 1. + (self.body - 1.) * t
        if self.released and remaining is not None and self.shape.trim:
            # Keep the engine's natural release and pedal logic. Only shorten it.
            length = max(1, round(v.length * (1. - .9 * self.shape.trim)))
            pos = v.length - remaining
            fade = max(1, min(round(.025 * self.sr), length))
            x *= np.clip((length - pos - ticks) / fade, 0., 1.)
            active = active and pos + len(buf) < length
        buf += x
        return active


class Shelf:
    """High shelf with a 1.6 kHz corner. Neutral settings never create a filter."""
    def __init__(self, value, sr):
        self.filter = lfilter
        pole = exp(-2 * pi * 1600 / sr)
        high = 10 ** ((value - .5) * 12 / 20)
        k = (high - 1.) * (1 + pole) * .5
        self.b = np.array([1. + k, -pole - k])
        self.a = np.array([1., -pole])
        self.z = np.zeros(1)

    def apply(self, x):
        x[:], self.z = self.filter(self.b, self.a, x, zi=self.z)


def tone_output(audio, sr, tilt):
    if tilt == .5:
        return audio
    y = audio.copy()
    Shelf(tilt, sr).apply(y)
    y /= max(1., float(np.max(np.abs(y))))
    return y


class Monitor:
    """An independent, attenuation-only device gain with a short click-free transition."""

    def __init__(self, sr, gain=1.):
        self.current = gain
        self.rate = 1. / max(1, round(.008 * sr))

    def apply(self, audio, gain):
        delta = gain - self.current
        if delta:
            n = min(len(audio), int(np.ceil(abs(delta) / self.rate)))
            step = self.rate if delta > 0 else -self.rate
            if n:
                end = self.current + n * step
                if abs(end - gain) <= self.rate:
                    end = gain
                ramp = np.linspace(self.current, end, n + 1)[1:]
                audio[:n] *= ramp[:, None] if audio.ndim > 1 else ramp
                self.current = end
            audio[n:] *= self.current
        elif gain != 1.:
            audio *= gain
