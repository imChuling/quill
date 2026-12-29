"""Causal boundary control for the private native DDSP keyboard.

Only level observations from the donor enter this module. No captured audio,
spectral data or future MIDI. The ordinary DDSP model still supplies the sound.
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d

from analysis.connection import level_db


def ramp(z):
    u = np.clip(z, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


class Boundary:
    """Take a snapshot on key down. Both buffers must see the same boundary."""

    def __init__(self, g, strength, fps):
        p = g.player
        row = p.row
        ref = p.bank.reference
        notes = p.bank.meta
        m = notes[row]
        phrase = p.phrase
        start, dur = m["t_on"], m["dur"]
        t = np.arange(len(g.db)) / fps
        levels = np.asarray(ref.levels)

        def db(u):
            idx = (start + u - ref.level_start) / ref.level_hop
            return np.interp(idx, np.arange(len(levels)), levels)

        # Estimate the most recent tempo only for attack compression. Sustain,
        # key-up, intonation and vibrato keep their own clocks.
        interval = g.now - p.key_history[2] if p.key_history else 0.42
        speed = np.clip(interval / 0.35, 0.60, 1.0)
        # The legacy cap can flatten a loud bow by more than four dB.
        # Give the entire phrase headroom relative to its upper decile.
        centre = phrase.centre_db
        accent = np.clip(m["level_db"] - centre, -15.0, 10.0)
        scale_db = (accent - phrase.accents[row]) * strength
        local = db(np.minimum(t, 0.8 * dur)) - m["level_db"]
        target = g.db + scale_db
        joined = g.previous >= 0 and row in phrase.edges
        depth = 0.0
        if joined:
            # Keep deeper troughs than the old 22 dB prior, but never insert
            # a rest or wait for the next event.
            bottom, times, obs = phrase.recoveries[row]
            prev = np.clip(phrase.prior_level[row] - centre, -15.0, 10.0)
            delta = obs[np.argmin(abs(times - bottom))]
            depth = np.clip(0.5 * (prev - accent) - delta, 0, 42)
            g.join = float(0.022 - 0.015 * ramp((depth - 2) / 14))
            valley = 0.5 * (prev - accent) - depth
            # The minimum of a 20 ms RMS window is only reproducible after
            # the old voice fades. Allocate room for its last samples.
            hold = g.join + 0.014 + 0.007 * ramp((depth - 14) / 18.0)
            q = np.maximum(0.0, t - hold)
            # Troughs before note-on can be dead air. Skip that silence,
            # keeping the measured attack and bends on their original clock.
            offset = np.clip(bottom, -0.014, 0.03)
            curve = (
                db(np.minimum(0.74 * dur, offset + q / speed + (hold - offset) * ramp(q / 0.024)))
                - m["level_db"]
            )
            u = ramp(q / 0.014)
            attack = (1 - u) * valley + u * curve
            wet = ramp((depth - 1.0) / 5.0)
            local = local + wet * (attack - local)
        # Stop copying the attack before the middle of a short MIDI key.
        fade = min(0.132 * speed**1.8, 0.62 * dur)
        alpha = 1.0 - ramp((t - max(0.04, fade - 0.065)) / 0.065)
        peak = np.clip(local, -44.0, 5.0)
        goal = (accent + peak) * strength
        target += alpha * (goal - target)
        # A long donor can momentarily die away where the musician is
        # playing a faster line. Centre the current note near the estimated
        # sounding midpoint. Retain fast expressive energy changes.
        middle = (t > max(0.075, 0.24 * interval)) & (t < 0.76 * interval)
        if middle.any():
            deviation = np.median(target[middle]) - accent * strength
            target -= np.clip(deviation, -4.0, 4.0) * 0.85 * ramp((t - 0.049) / 0.049)
        hold = ramp((t - 0.20) / 0.10) * ramp((dur - interval) / 0.22)
        target += 0.60 * hold * (accent * strength - gaussian_filter1d(target, 0.050 * fps))
        self.goal = np.clip(target, -48.0, 11.0)
        # Limit the GRU drive excursion. Recover the remaining amplitude
        # change after synthesis, including contrasts beyond the DDSP floor.
        g.db = np.maximum(target, (accent - 12.0) * strength)
        g.break_db = 0.0
        self.joined = joined
        self.strength = strength
        self.interval = interval

    def shape(self, y, sr, fps):
        actual, t = level_db(y, sr)
        goal = np.interp(t * fps, np.arange(len(self.goal)), self.goal) - 20.0
        delta = goal - actual
        fast = gaussian_filter1d(delta, 1.0)
        slow = gaussian_filter1d(delta, 2.0)
        amount = ramp((t - 0.075) / 0.060)
        gain = 0.97 * fast + amount * (0.90 * slow - 0.97 * fast)
        if getattr(self, "native_attack", False):
            # Keep a bounded part of the receiver's natural attack, without
            # raising the noise floor or reducing the requested silence.
            gain -= (1.0 - ramp((t - 0.055) / 0.085)) * np.clip(0.20 * gain, 0.0, 1.8)
        # Do not lift the broadband floor in an unpitched initial window.
        gain = np.clip(gain, -47.0, np.minimum(10.0, t * 240.0))
        return y * np.power(10.0, np.interp(np.arange(len(y)) / sr, t, gain) / 20.0).astype(y.dtype)
