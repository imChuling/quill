"""Refine one timbre window of a moving solo without cropping its B source."""

import numpy as np


def stable_span(hz, clock, seconds, width=0.48):
    """Short pitched span with low dispersion. Never supply a pitch hint."""
    starts = np.arange(0.0, seconds - width, 0.04)
    if not len(starts) or len(hz) != len(clock) or len(hz) < 4:
        return
    left = np.searchsorted(clock, starts)
    right = np.searchsorted(clock, starts + width)
    good = np.isfinite(hz) & (hz > 40.0)
    # Prefix moments make this search linear in the source length.
    pitch = 12 * np.log2(np.where(good, hz, 440.0).astype(float) / 440.0)

    def total(x):
        cs = np.r_[0.0, np.cumsum(x, dtype=float)]
        return cs[right] - cs[left]

    n = total(good)
    count = n.clip(1)
    coverage = n / (right - left).clip(1)
    sd = np.sqrt(np.maximum(0.0, total(pitch * pitch) / count - (total(pitch) / count) ** 2))
    score = np.where((coverage >= 0.65) & (n >= 8), sd + 0.6 * (1 - coverage), np.inf)
    i = int(np.argmin(score))
    if score[i] < 0.45:
        return float(starts[i]), float(starts[i] + width)


def retry(bridge, original, sr, name, preview):
    from analysis.harmonic import track_f0
    from analysis.io import trim_silence

    y = trim_silence(original, sr)
    if len(y) < sr:
        return
    hz, _, clock = track_f0(y, sr=sr, cross_check=False)
    span = stable_span(hz, clock, len(y) / sr)
    if span is None:
        return
    a, b = span
    # Use in-memory raw audio, never a previous capture's temp file.
    result = bridge._capture_audio(
        y[int(a * sr) : int(b * sr)], sr, name=name, keep_raw=False,
        behavior_audio=original, preview_audio=preview,
    )
    if result.get("ok"):
        result["win_used"] = True
        note = f"Timbre from {a:.2f}–{b:.2f}s. Full take for behavior. Check the solo source."
        result["warn"] = " ".join(filter(None, (note, result.get("warn"))))
        result["timbre_span_s"] = [a, b]
        return result
