"""Monophonic desktop capture. Use pitch centres for boundaries, raw pitch for motion."""

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import find_peaks

from analysis.connection import level_db
from analysis.timbre import detect_vibrato


def note_motion(hz, times, start, end):
    """Reuse the whole-take pitch estimate, excluding bleed from adjacent notes."""
    lo, hi = np.searchsorted(times, [start, end])
    t, f = times[lo:hi], hz[lo:hi]
    valid = np.isfinite(f) & (f > 0)
    if valid.sum() < 3:
        return None, None
    cents = 1200 * np.log2(f[valid] / np.median(f[valid]))
    # Only trim outlying edges. Keep attack bends and the full depth of
    # established cycles. The continuous Reference track remains untouched.
    inside = (t[valid] >= start + 0.06) & (t[valid] <= end - 0.06)
    if inside.sum() >= 6:
        low, high = np.percentile(cents[inside], [5, 95])
        valid[valid] = inside | ((cents > low - 90) & (cents < high + 90))
    track = np.column_stack((t[valid], f[valid]))
    vib = None
    if end - start >= 0.5 and valid.mean() >= 0.75:
        vib = detect_vibrato(np.where(valid, f, np.nan), t, min_depth_cents=12)
    return track, vib


def segment(y, sr, hz, times):
    """Split at breaths, sustained pitch changes and distinct re-attacks.

    A spectral onset can occur on every vibrato cycle. Measure pitch change
    across the cycle and require a local level dip for same-pitch attacks.
    Times are seconds, and all frame counts follow the track's actual hop.
    """
    if len(times) < 3 or len(y) < round(sr * 0.02):
        return []
    import librosa

    hop = float(times[1] - times[0])
    attacks = librosa.onset.onset_detect(y=y, sr=sr, backtrack=True, units="time")
    levels, centers = level_db(y, sr)
    db = np.interp(times, centers, levels)
    voiced = np.flatnonzero(np.isfinite(hz) & (hz > 0) & (db > levels.max() - 42))
    notes = []
    for frames in np.split(voiced, np.flatnonzero(np.diff(voiced) * hop > 0.03) + 1):
        if len(frames) < 3:
            continue
        start, stop = frames[0], frames[-1] + 1
        x = np.arange(start, stop)
        midi = 69 + 12 * np.log2(hz[frames] / 440)
        pitch = np.interp(x, frames, midi)
        center = gaussian_filter1d(median_filter(pitch, 3), 0.056 / hop)
        # Compare the centres on either side of a transition. Padding by
        # reflection keeps a partial first/last cycle from adding a boundary.
        span = max(1, round(0.09 / hop))
        padded = np.pad(center, span, mode="reflect")
        step = np.abs(padded[2 * span:] - padded[:-2 * span])
        gap = max(1, round(0.085 / hop))
        changes, _ = find_peaks(step, height=0.72, distance=gap, prominence=0.24)
        dips, _ = find_peaks(-db[x], prominence=9, distance=gap, wlen=3 * gap)
        # Prefer the attack time when both detectors see one note change.
        cuts = [
            i for i in dips if gap <= i <= len(x) - gap
            and np.any(np.abs(attacks - times[start + i]) < 0.045)
        ]
        # Short legato runs can change pitch faster than the centre filter.
        # Trust abrupt jumps between two plateaus before smoothed evidence.
        width = max(2, round(0.045 / hop))
        jumps = np.flatnonzero(np.abs(np.diff(pitch)) >= 0.5) + 1
        for i in jumps:
            if i < gap or i > len(x) - gap or any(abs(i - j) < gap for j in cuts):
                continue
            a, b = pitch[i-width:i], pitch[i:i+width]
            if (step[i] > 0.50 and abs(np.median(a) - np.median(b)) >= 0.7
                    and max(np.ptp(a), np.ptp(b)) < 0.65):
                cuts.append(i)
        # Ignore a brief excursion back to the same centre (one wide
        # vibrato cycle). Keep adjacent rapid notes on distinct plateaus.
        for i in changes:
            if i < gap or i > len(x) - gap or any(abs(i - j) < gap for j in cuts):
                continue
            before = pitch[max(0, i - 2 * span):i]
            after = pitch[i:i + 2 * span]
            if abs(np.median(after) - np.median(before)) >= 0.65:
                cuts.append(i)
        bounds = [0, *sorted(cuts), len(x)]
        for lo, hi in zip(bounds, bounds[1:]):
            if (hi - lo) * hop < 0.08:
                continue
            a = float(times[start + lo])
            b = min(float(times[start + hi - 1] + hop), len(y) / sr)
            trim = (hi - lo) // 6
            notes.append((a, b, float(np.median(pitch[lo + trim:hi - trim]))))
    return notes
