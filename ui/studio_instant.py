"""Studio-only inserts for the spectral engine. Neutral settings bypass all three."""
import numpy as np

from runtime.engine import Event
from synth.voice import Voice
from ui.sound_controls import KeyShape
from ui.studio_ddsp import pitch_curve

# The spectral panel predates the DDSP panel and has different rest positions.
PICK, DEPTH, RATE, SPREAD = .62, .30, .42, .32


def configure_pick(engine, value=PICK):
    """Build once before playback. The audio thread only reads the shared table."""
    if not hasattr(engine, "studio_attack"):
        engine.studio_attack = [None]
        scratch = np.empty(engine.blocksize, dtype=float)
        engine.pool = [StudioVoice(v.K, engine.sr, engine.studio_attack, scratch) for v in engine.pool]
    if value == PICK:
        engine.studio_attack[0] = None
        return
    offset = (value - PICK) / (1 - PICK if value > PICK else PICK)
    fade = np.cos(np.linspace(0., np.pi / 2, round(.065 * engine.sr))) ** 2
    engine.studio_attack[0] = 1. + (10 ** (.3 * offset) - 1.) * fade


class StrumOn(Event):
    """A delayed spectral attack that can arrive in the same block as its release."""
    __slots__ = ()


class StudioVoice(Voice):
    def __init__(self, harmonics, sr, table, scratch):
        super().__init__(harmonics, sr)
        self.table, self.scratch = table, scratch
        self.attack_gain = None

        self.short_strum = self.release_due = False
        self.attack_floor = round(.045 * sr)

    def note_on(self, *args, **kwargs):
        # Voice reuse, including a same-key re-press, cancels any deferred off.
        self.short_strum = self.release_due = False
        super().note_on(*args, **kwargs)

    def note_off(self):
        if self.short_strum and self.samples_since_on < self.attack_floor:
            self.release_due = True
            return
        super().note_off()

    def render_into(self, block, n):
        # The residual cursor restarts on a glide. Pick belongs to the key attack.
        age = self.samples_since_on
        if self.release_due and age >= self.attack_floor:
            self.release_due = False
            super().note_off()
        if age == 0:
            self.attack_gain = self.table[0]
        gain = self.attack_gain
        if gain is None or age >= len(gain):
            return super().render_into(block, n)
        x = self.scratch[:n]
        x.fill(0.)
        super().render_into(x, n)
        length = min(n, len(gain) - age)
        x[:length] *= gain[age:age + length]
        block[:n] += x


def _relative(value, rest):
    return .5 + .5 * (value - rest) / (1 - rest if value > rest else rest)


def gesture(params):
    depth, rate = params.get("vibdepth", DEPTH), params.get("vibrate", RATE)
    if depth == DEPTH and rate == RATE:
        return None
    return KeyShape(depth=_relative(depth, DEPTH), rate=_relative(rate, RATE))


def live_curve(ctl, midi, params):
    """Adjust the retrieved contour before queueing it, never in the callback."""
    shape = gesture(params)
    if shape is None:
        return ctl
    hz, amp, fps, *tail = ctl
    tuned = pitch_curve(hz, midi, fps, shape)
    if len(tail) >= 3 and tail[2] is not None:
        cycle = np.asarray(tail[2])
        if len(cycle) > 1:
            count = max(2, round(len(cycle) / 2 ** (shape.rate - .5)))
            tail[2] = 2 * shape.depth * np.interp(
                np.arange(count) * len(cycle) / count, np.arange(len(cycle)), cycle, period=len(cycle)
            )
    return (tuned, amp, fps, *tail)


class GestureRender:
    """Apply the same note controls to a private copy of the offline F0 frames."""
    def __init__(self, engine, shape):
        self.engine, self.sr, self.shape = engine, engine.sr, shape

    def render_control(self, f0, loud, **kwargs):
        fps = kwargs.get("fps", 250.)
        hz = np.array(f0, copy=True)
        edges = sorted({0, len(hz), *(round(t * fps) for t in kwargs.get("onsets_s", ())
                                     if 0 < t * fps < len(hz))})
        for a, b in zip(edges, edges[1:]):
            if b > a and hz[a] > 0:
                midi = round(69 + 12 * np.log2(hz[a] / 440))
                hz[a:b] = pitch_curve(hz[a:b], midi, fps, self.shape)
        return self.engine.render_control(hz, loud, **kwargs)
