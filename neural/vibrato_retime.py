"""Cycle-synchronous duration changes for sampled pitch contours (cents)."""

import numpy as np
from scipy.signal import detrend, find_peaks


def retime_cycles(pitch, source_seconds, frame_rate, linear):
    """Return a retimed contour, or the original linear interpolation for uncertain notes.

    Keep the normalized-time attack and release. Inside a run of complete cycles,
    add or remove whole cycles, interpolating between neighboring recorded shapes.
    Endpoints match the linear contour at both joins. No new oscillator is fitted.
    """
    if not np.isfinite(source_seconds) or source_seconds <= 0:
        return linear
    ratio = (len(linear) - 1) / (frame_rate * source_seconds)
    if 0.9 <= ratio <= 1.1 or len(linear) < 4 or not np.isfinite(pitch).all():
        return linear

    src = np.arange(len(pitch))
    src_hz = (len(src) - 1) / source_seconds
    # Require two complete 3.5 to 9 Hz cycles, at least four samples per cycle,
    # and 8 cents of prominence. Drift and isolated bends keep their original shape.
    peaks, _ = find_peaks(detrend(pitch), prominence=8.0)
    periods = np.diff(peaks)
    valid = (periods >= max(4, src_hz / 9.0 - 0.5)) & (periods <= src_hz / 3.5 + 0.5)
    edges = np.flatnonzero(np.diff(np.r_[False, valid, False]))
    if not len(edges):
        return linear
    positions = np.linspace(0, src[-1], len(linear))
    out = linear.copy()
    for first, last in edges.reshape(-1, 2):
        cycles = last - first
        new_cycles = int(np.rint(cycles * ratio))
        if cycles >= 2 and new_cycles >= 1 and new_cycles != cycles:
            _replace_run(out, positions, src, pitch, peaks[first : last + 1], new_cycles)
    return out


def _replace_run(out, positions, src, pitch, marks, new_cycles):
    cycles = len(marks) - 1
    inside = (positions >= marks[0]) & (positions <= marks[-1])
    phase = np.interp(positions[inside], marks, np.arange(cycles + 1))
    new_phase = phase * new_cycles / cycles
    fraction = new_phase - np.floor(new_phase)

    # Remove the line between each pair of peaks so every cycle shape starts
    # and ends at zero, even when the recorded vibrato grows in depth.
    residual = pitch - np.interp(src, marks, pitch[marks])
    center = np.clip(phase - 0.5, 0, cycles - 1)
    left = center.astype(int)
    right = np.minimum(left + 1, cycles - 1)
    widths = np.diff(marks)

    def sample_cycle(index):
        return np.interp(marks[index] + fraction * widths[index], src, residual)

    weight = center - left
    out[inside] = (
        np.interp(positions[inside], marks, pitch[marks])
        + (1 - weight) * sample_cycle(left)
        + weight * sample_cycle(right)
    )


def prepare_live_loop(f0, nominal_hz, fps):
    """Blend into the last measured pitch cycle, returning a phase-aligned cycle in cents.

    Require two similar periods near key sustain and continuing modulation at the
    end. Fading, irregular and flat contours use the ordinary engine handoff.
    """
    cents = 1200 * np.log2(f0 / nominal_hz)
    peaks, _ = find_peaks(cents, prominence=8.0)
    if len(peaks) < 3:
        return f0, None
    prev, start, end = peaks[-3:]
    period = int(end - start)
    if not (fps / 9 <= period <= fps / 3.5 and abs((start - prev) / period - 1) <= 0.20):
        return f0, None
    # A final peak near the cut can lack a full 8-cent descent for find_peaks.
    if len(f0) - 1 - end > 1.25 * period or np.ptp(cents[-period:]) < 8:
        return f0, None
    # Flatten the small difference between bounding peaks so the loop closes at
    # the seam, and keep pitch centered on the MIDI note when CC1 reduces depth.
    cycle = cents[start:end] - np.linspace(cents[start], cents[end], period, endpoint=False)
    cycle -= cycle.mean()
    indices = np.arange(start, len(f0))
    blend = np.clip((indices - start) / max(1, end - start), 0, 1)
    projected = cycle[(indices - start) % period]
    # Decline a tail that no longer resembles the measured cycle (e.g. stopped vibrato).
    mismatch = cents[-period:] - projected[-period:]
    if np.sqrt(np.mean(mismatch**2)) > 0.7 * np.std(cycle):
        return f0, None
    final = cents.copy()
    final[start:] = cents[start:] + blend * (projected - cents[start:])
    # The Voice wraps from the last frame into this exact, phase-aligned cycle.
    loop = np.roll(cycle, -(len(f0) - 1 - start) % period)
    return nominal_hz * np.exp2(final / 1200), loop
