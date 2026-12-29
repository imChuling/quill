"""Adapt captured gestures to the response of a trained instrument.

No recorded waveform or source melody is mixed in. The player owns the cursor
and history. All shaping is completed before buffers reach the audio callback.
"""
from dataclasses import dataclass

import numpy as np

from analysis.connection import level_db
from scipy.signal import lfilter


def response(reference, probe):
    """Measure dB per decoder unit across the keyboard, outside key handling."""
    def levels(y):
        blocks = y[:len(y)//10*10].reshape(10, -1)
        return 10 * np.log10(np.mean(blocks[:, blocks.shape[1]//2:]**2, axis=1) + 1e-12)

    baseline = levels(reference)
    slope = np.clip((levels(probe) - baseline) / .45, 6., 70.)
    # Keep dynamics within the model's useful range. On very steep models
    # the same loudness swing can change output by over 30 dB.
    bias = np.clip((-17 - baseline) / slope, .10, .42)
    return bias, slope


def warm_prefix(history, previous, now, key, pitch, hz, loud, fps):
    """Read the preceding key without changing the phrase cursor."""
    if history is None or history[0] != key or history[1] != previous:
        return hz, loud, 0
    _, _, start, f, l = history
    stop = min(len(f), round((now-start)*fps))
    count = min(stop, round(.08*fps))
    if count <= 0:
        return hz, loud, 0
    return np.r_[f[stop-count:stop], hz], np.r_[l[stop-count:stop], loud], count


@dataclass
class Gesture:
    db: np.ndarray
    colour: np.ndarray
    player: object
    previous: int
    now: float
    release: np.ndarray

    def tail(self, sr, duration):
        # The outgoing contour starts only on MIDI key-up (or pedal-up).
        u = np.linspace(0., 1., round(.14 * duration * sr))
        falling = np.interp(u, np.linspace(0., 1., len(self.release)), self.release)
        return (1-u)**1.6 * np.power(10., falling/20)

    def drive(self, pitch, response):
        bias, slope = (np.interp(pitch, np.arange(48, 85, 4), values) for values in response)
        return np.clip(bias + .52 * self.db / slope, -1.4, .95)

    def prefix(self, key, pitch, hz, loud, fps):
        """Warm the original recurrent decoder with up to 80 ms already played."""
        history = self.player.key_history
        self.player.key_history = key, pitch, self.now, hz, loud
        return warm_prefix(history, self.previous, self.now, key, pitch, hz, loud, fps)

    def shape(self, y, sr, fps):
        """A slight onset tilt, then bounded envelope correction on model output."""
        samples = np.arange(len(y)) / sr
        # Gentle first-order shelf around 2 kHz, limited to the onset.
        # Derive the bright part from this instrument, never from donor PCM.
        end = min(len(y), round(.14*sr))
        tilt = np.interp(samples[:end]*fps, np.arange(len(self.colour)), self.colour)
        pole = np.exp(-2*np.pi*2000/sr)
        high = lfilter([1., -1.], [1., -pole], y[:end]) * (.5 + .5*pole)
        y[:end] += (10**(tilt/20)-1) * high
        measured, t = level_db(y, sr)
        target = np.interp(t*fps, np.arange(len(self.db)), self.db) - 20
        # Keep some of the model's own motion, including resonances and
        # vibrato AM. Never blow up a near-silent buffer or its noise floor.
        correction = np.clip(.94 * (target - measured), -32, 15)
        correction = np.convolve(np.pad(correction, 1, mode="edge"), [.2,.6,.2], "valid")
        y *= 10**(np.interp(samples, t, correction)/20)
        return y


def capture_gesture(player, strength, previous, now, ctl):
    """Use the source clock at attack, approaching the note body on short keys."""
    row = player.row
    ref = player.bank.reference
    meta = player.bank.meta[row]
    phrase = player.phrase
    fps = ctl[2]
    t = np.arange(len(ctl[0])) / fps
    dur = meta["dur"]
    # Preserve short pickups without borrowing the next attack. For long
    # donors, blend the early dynamics into a representative held level.
    stop = min(.78*dur, max(.5*dur, dur-.1))
    clock = np.minimum(t, stop)
    index = (meta["t_on"] + clock - ref.level_start) / ref.level_hop
    local = np.interp(index, np.arange(len(ref.levels)), ref.levels) - meta["level_db"]
    # The preceding inter-onset interval is known, the next one is not.
    # Compress recovery on quick runs, but leave pitch modulation in real time.
    history = player.key_history
    interval = np.clip(now-history[2], .10, .65) if history else .36
    scale = np.clip(interval/.45, .52, 1.)
    # Retain within-note swells independently from between-note accents.
    # Centre the expected body, not the peak or the first transient.
    middle = (t >= interval*.25) & (t <= interval*.75) & (t < stop)
    offset = np.clip(np.median(local[middle]), -6, 6) if middle.any() else 0.
    weight = np.clip((stop + .045 - t)/.085, 0, 1)
    body = np.clip(local-offset, -14, 8) * weight * .76
    accent = phrase.accents[row]
    if previous >= 0 and row in phrase.edges:
        depth, rise, before = phrase.edges[row]
        # Previous voice fades at key-down. Place the low point just after
        # it has gone, without waiting to find out when this key will end.
        dip = np.clip(depth + .5*(accent-before), 0, 28)
        rise = np.clip(rise*scale, .012, .046)
        u = np.clip((t-.023) / (2*rise), 0., 1.)
        body = body*u - dip*(.5 + .5*np.cos(np.pi*u))
    elif previous < 0:
        body -= 12 * np.maximum(0., 1-t/.022)**2
    db = np.clip((body + accent)*strength, -34, 7)
    # Quill already supplies relative brightness (dB) and flatness (ratio).
    # No target-independent noise injection, even for a noisy donor.
    colour = np.clip(ctl[3] + 3*np.log10(ctl[4]), -4, 4) * np.clip((.135-t)/.065, 0, 1)
    end = meta["t_on"] + dur
    times = np.linspace(end-min(.12, dur*.32), end, 25)
    tail = np.interp((times-ref.level_start)/ref.level_hop, np.arange(len(ref.levels)), ref.levels)
    release = np.clip(np.minimum.accumulate(tail-tail[0]) * .45 * strength, -12, 0)
    return Gesture(db, colour, player, previous, now, release)


def recorded_art(bridge, art, key=None, prev=-1, now=None):
    """A large MIDI interval alone should not erase a captured articulation."""
    if key is not None and getattr(bridge, "_technique_mode", "off") != "off":
        from desktop.techniques import automatic
        chosen = automatic(bridge, art, key, prev, now)
        if chosen is not None:
            return chosen
    player = bridge._live_player
    if (art == "slide" and bridge._expressive_keys and bridge._follow_take
            and player is not None and player.phrase is not None
            and getattr(bridge, "_live_ready", False)
            and getattr(bridge, "_voice_mode", "solo") != "poly"):
        row = player.phrase.order[player.position]
        # For matched voices keep MIDI intervals in tune even if a detector
        # tagged a pickup as a slide. Explicit slide commands bypass this rule.
        trained = getattr(bridge, "_trained", None)
        if getattr(trained, "native", "") or getattr(trained, "match", "") or player.bank.meta[row]["art"] != 2:
            return "legato"
    return art


def play_key(bridge, trained, pitch, velocity, art, prev, label, now, behavior, plan=None):
    """Compatibility entry for live and offline trained keys."""
    from desktop.key_adapter import dispatch
    from desktop.key_pipeline import KeyEvent

    return dispatch(bridge, trained, KeyEvent(pitch, velocity, art, prev, label, now, behavior, plan))


def matched_vibrato(offset, pitch, strength, ctl):
    """Centre the unwarped gesture locally. Limit excursion, not vibrato rate."""
    from neural.vibrato_retime import prepare_live_loop
    from scipy.ndimage import gaussian_filter1d

    fps = ctl[2]
    n = len(ctl[0])
    # Reject slow drift and adjacent-note tracking errors before transferring
    # a singer's often very wide vibrato to a tuned keyboard.
    cents = np.clip(offset[:n] * 1200, -125, 125)
    motion = gaussian_filter1d(cents, .006*fps) - gaussian_filter1d(cents, .075*fps)
    motion *= min(1., 55. / max(1., np.percentile(abs(motion), 95)))
    motion *= np.minimum(1., np.arange(n)/(.025*fps))
    nominal = 440 * 2**((pitch-69)/12)
    hz, loop = prepare_live_loop(nominal * np.exp2(np.clip(motion*strength, -75, 75)/1200), nominal, fps)
    if loop is None:
        tail = min(n//4, round(.045*fps))
        hz[-tail:] = np.linspace(hz[-tail], nominal, tail)
        loop = np.zeros(1)
    return (hz, *ctl[1:5], loop, *ctl[6:])


class NativeGesture(Gesture):
    """Use the original DDSP waveform. Only the key overlap follows detachment."""

    join = .020

    def set_entry(self, player, strength):
        edge = player.phrase.edges.get(player.row)
        self.break_db = 0.
        if self.previous >= 0 and edge is not None:
            # The original decoders compress the deepest re-attacks.
            # In a detached pair overlap the two keys less than in a slur.
            depth, rise, _ = edge
            self.break_db = np.clip((depth - 7.) * .65 * strength, 0., 11.)
            self.rise = np.clip(rise, .012, .035)

    def entry(self, attack, sr):
        if self.break_db:
            count = int(sr*(self.join+self.rise))
            t = np.arange(count)/sr
            u = np.clip((t-self.join)/self.rise, 0., 1.)
            attack[:count] *= 10**(-self.break_db*(.5+.5*np.cos(np.pi*u))/20.)

    def shape(self, y, sr, fps):
        return y

    def drive(self, pitch, response):
        slope = np.interp(pitch, np.arange(48,85,4), response[1])
        return np.clip(.16 + self.db / max(8., slope), -2.6, .95)


class MatchedGesture(Gesture):
    """Keep the server voice's own transients and AM instead of leveling its waveform."""

    def drive(self, pitch, response):
        # Let the decoder produce most of the variation. Account for voices
        # with steep loudness response, without pushing quiet keys into noise.
        slope = np.interp(pitch, np.arange(48, 85, 4), response[1])
        return np.clip(.12 + self.db / max(9., 1.45*slope), -2., .95)

    def shape(self, y, sr, fps):
        # Open-loop residual gain. Never boost the noise floor on a soft attack.
        frames = np.arange(len(y)) * (fps / sr)
        rest = np.clip(.36*self.db, -10., 2.)
        return y * np.power(10., np.interp(frames, np.arange(len(rest)), rest) / 20.).astype(y.dtype)


def matched_gesture(player, strength, previous, now, ctl):
    """A causal reading of one recorded note. Use the source clock for the attack
    and continue into a steady body when the MIDI key outlasts the donor.
    """
    from scipy.ndimage import gaussian_filter1d

    row, ref = player.row, player.bank.reference
    m = player.bank.meta[row]
    start, dur = m["t_on"], m["dur"]
    fps = ctl[2]
    t = np.arange(len(ctl[0])) / fps

    def relative(offset):
        pos = (start + offset - ref.level_start) / ref.level_hop
        return np.interp(pos, np.arange(len(ref.levels)), ref.levels) - m["level_db"]

    # Adjacent bows can join without dipping. For real re-attacks use the
    # measured valley and recovery, once, at the overlap with the outgoing key.
    # A fast run needs to reach the donor's body while this key is audible.
    # Use only elapsed key intervals. Keep pitch, vibrato and note-off clocks
    # independent and merge back into the recorded clock on a long hold.
    history = player.key_history
    interval = now - history[2] if history is not None else .42
    scale = float(np.clip(interval / .42, .50, 1.))
    clock = np.interp(t, [0, .14*scale, .32], [0, .14, .32]) + np.maximum(0, t-.32)
    local = relative(np.minimum(clock, .8*dur))
    body = np.clip((.84*dur - clock) / min(.12, .32*dur), 0, 1)
    # Let the accent survive even when a singer's vowel opens slowly.
    local *= 1 - (1-scale)*np.clip((t-.03)/.04, 0, 1)*np.clip((.28-t)/.08, 0, 1)
    local = np.clip(local, -18, 6) * body
    if previous >= 0 and row in player.phrase.edges:
        depth, rise, prior = player.phrase.edges[row]
        depth += .5*(player.phrase.accents[row] - prior)
        u = np.clip((t-.018) / (2*max(.012, rise*scale)), 0., 1.)
        wet = .5 + .5*np.cos(np.pi*u)
        local = local*(1-wet) - np.clip(depth, 0, 19)*wet
    if previous < 0:
        local -= 10 * np.maximum(0., 1-t/.028)**2
    db = gaussian_filter1d(local, sigma=.007*fps) + player.phrase.accents[row]
    tail = relative(np.linspace(dur - min(.12, .32*dur), dur, 25))
    release = np.clip(np.minimum.accumulate(tail-tail[0])*.45*strength, -12, 0)
    return MatchedGesture(np.clip(db*strength, -28, 8), None, player, previous, now, release)
