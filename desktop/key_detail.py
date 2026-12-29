"""Native DDSP v2. Donor motion follows its own clock. No waveform or future MIDI."""

import numpy as np
from scipy.ndimage import gaussian_filter1d

from analysis.connection import level_db
from desktop.performance import NativeGesture, matched_gesture


def pitch_contour(player, pitch, label, strength, ctl):
    """Transfer local inflections in cents. Do not copy source note intervals."""
    from neural.vibrato_retime import prepare_live_loop

    if label == 2:
        return ctl
    row = player.row
    vibrato = label == 1 and row in player.motion
    raw = player.fine_pitch.get(row)
    if raw is None:
        if not vibrato:
            return ctl
        raw = player.motion[row][0] * 1200
    n, fps = len(ctl[0]), ctl[2]
    u = np.arange(n) / fps
    centre = 440 * 2 ** ((pitch - 69) / 12)
    # Suppress note-detector spill at boundaries, retaining the local settling
    # motion and real vibrato period. Never oscillate on an unmarked straight note.
    smooth = gaussian_filter1d(raw, 0.050 * fps)
    drift = np.clip(smooth, -18, 18)
    dur = len(raw) / fps
    t = np.arange(len(raw)) / fps
    drift *= np.clip((0.85 * dur - t) / min(0.12, 0.3 * dur), 0, 1)
    if vibrato:
        wave = raw - gaussian_filter1d(raw, 0.080 * fps)
        drift = 0.22 * drift + wave
    cents = np.interp(u, t, drift) * strength * np.minimum(1, u / 0.018)
    hz = centre * np.exp2(np.clip(cents, -35, 35) / 1200)
    loop = None
    if vibrato:
        hz, loop = prepare_live_loop(hz, centre, fps)
    if loop is None:
        hz = centre + (hz - centre) * np.clip((u[-1] - u) / 0.045, 0, 1)
        loop = np.zeros(1)
    # Recentring the final pitch cycle may move an extremum past the
    # bound. The sustain renderer anchors loop[0] at the last played frame.
    hz = np.clip(hz, centre * 2 ** (-35 / 1200), centre * 2 ** (35 / 1200))
    end = 1200 * np.log2(hz[-1] / centre)
    loop = np.clip(end + (loop - loop[0]), -35, 35)
    return (hz, *ctl[1:5], loop, *ctl[6:])


class DetailGesture(NativeGesture):
    """Correct the part of the recorded envelope missed by the receiving decoder."""

    neutral = 0.16

    def drive(self, pitch, response):
        slope = np.interp(pitch, np.arange(48, 85, 4), response[1])
        # Use only relative changes of brightness, never donor spectral peaks.
        drive = self.neutral + self.db / max(8.0, slope)
        if self.colour is not None:
            drive = drive + self.colour
        return np.clip(drive, -2.6, 0.95)

    def shape(self, y, sr, fps):
        actual, t = level_db(y, sr)
        goal = np.interp(t * fps, np.arange(len(self.db)), self.db) - 20
        # Velocity is applied afterwards. Filter the residual only, leaving
        # the decoder's high-rate fluctuations and pitch-dependent colour.
        residual = gaussian_filter1d(goal - actual, 2.0)
        gain = np.clip(0.90 * residual, -12, np.minimum(t * 140, 8))
        return y * np.power(10.0, np.interp(np.arange(len(y)) / sr, t, gain) / 20).astype(y.dtype)


def detailed_controls(player, pitch, label, strength, previous, now, ctl):
    ctl = pitch_contour(player, pitch, label, strength, ctl)
    g = DetailGesture(**vars(matched_gesture(player, strength, previous, now, ctl)))
    g.set_entry(player, strength)
    g.break_db *= 0.46
    phrase, row = player.phrase, player.row
    meta = player.bank.meta[row]
    t = np.arange(len(g.db)) / ctl[2]
    # The analysis boundary can include a long lead-in. Preserve the onset
    # without allowing a short key to disappear before reaching its accent.
    accent = phrase.accents[row] * strength
    scale = np.clip((now - player.key_history[2]) / 0.42, 0.50, 1.0) if player.key_history else 1.0
    joined = previous >= 0 and row in phrase.edges
    if joined:
        depth, rise, prior = phrase.edges[row]
        settle = np.clip(2 * rise * scale, 0.035, 0.10)
        valley = (0.5 * (phrase.accents[row] + prior) - depth) * strength
        u = np.clip((t - g.join - 0.006) / settle, 0, 1)
        contour = valley + (accent - valley) * (0.5 - 0.5 * np.cos(np.pi * u))
        weight = np.clip((g.join + settle + 0.036 - t) / 0.036, 0, 1)
        g.db += weight * (contour - g.db)
        start = g.join + settle
    else:
        start = 0.075
    # Preserve the intra-note shape but anchor the core to the donor accent.
    core = np.clip((t - start + 0.022) / 0.035, 0, 1) * np.clip((0.32 - t) / 0.14, 0, 1)
    g.db += core * 0.72 * (accent - g.db)
    # A keyboard can sustain a short pickup indefinitely. Carry its decay,
    # never the following note, and leave the final release to key-up.
    dur = meta["dur"]
    ref = player.bank.reference
    tail = meta["t_on"] + np.linspace(0.78, 0.93, 12) * dur
    decay = np.interp(
        (tail - ref.level_start) / ref.level_hop, np.arange(len(ref.levels)), ref.levels
    )
    drop = np.clip(meta["level_db"] - np.median(decay), 0, 12)
    u = np.clip((t - 0.65 * dur) / max(0.070, 0.4 * dur), 0, 1)
    g.db = np.clip(g.db - 0.19 * strength * drop * u * u * (3 - 2 * u), -32, 9)
    # The recipient's own network controls changes in spectrum. Limit the
    # excursion of its operating point when the donor's attack is brighter.
    bright = gaussian_filter1d(ctl[3], 0.012 * ctl[2])
    g.colour = np.clip((bright - np.median(bright[len(t) // 3 :])) * 0.042, -0.12, 0.12)
    g.colour *= np.clip((0.88 * dur - t) / min(0.12, 0.34 * dur), 0, 1)
    if label == 1 and row in player.motion and ctl[5] is not None and len(ctl[5]) > 1:
        sustain(g, player.motion[row][1], len(ctl[5]), ctl[2], strength)
    return ctl, g


def sustain(g, energy, period, fps, strength):
    """Carry the donor's measured level ripple in phase with a valid pitch loop."""
    n = len(g.db)
    if n < 2 * period or len(energy) < n or period < 3:
        return
    # Use complete periods, removing slow movement and any release slope.
    src = energy[:n] * (20 / np.log(10))
    tail = src - gaussian_filter1d(src, 0.052 * fps)
    recent = tail[n - 2 * period : n].reshape(2, period)
    if np.std(recent, axis=1).min() < 0.14 or np.corrcoef(recent)[0, 1] < 0.4:
        return
    cycle = recent.mean(0)
    cycle -= np.linspace(cycle[0], cycle[-1], period)
    cycle = np.clip((cycle - cycle.mean()) * strength, -2.5, 2.5)
    phase = np.arange(max(0, round(1.8 * fps) - n)) % period
    smooth = gaussian_filter1d(g.db, 0.045 * fps)
    blend = np.linspace(0, 1, period)
    g.db[-period:] += blend * (smooth[-period:] + cycle - g.db[-period:])
    g.db = np.r_[g.db, smooth[-1] + cycle[phase]]
    g.colour = np.pad(g.colour, (0, len(phase)))
