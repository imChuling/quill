"""Connection articulation: whether two adjacent notes are joined or separated by a new attack.

Measure: the level dip at the note change, in dB. It is the mean of the two notes' mid-note levels
minus the lowest level near the boundary. Legato (same bow or breath) dips shallowly; detached
playing (bow change, tonguing) dips deeply. A pure signal measure that needs no pitch tracking.
"""

from __future__ import annotations

import numpy as np

HOP_S = 0.005  # level hop
WIN_S = 0.020  # level window
EDGE_S = 0.060  # search width on each side of the boundary for the minimum


def level_db(y, sr):
    """Short-time level in dB, hop HOP_S, window WIN_S. Returns (level[T], frame center times[T])."""
    y = np.asarray(y, np.float64)
    hop, win = int(round(HOP_S * sr)), int(round(WIN_S * sr))
    c = np.concatenate([[0.0], np.cumsum(y * y)])
    starts = np.arange(0, max(1, len(y) - win + 1), hop)
    e = (c[starts + win] - c[starts]) / win
    return 10.0 * np.log10(e + 1e-10), (starts + win / 2) / sr


def boundary_dips(y, sr, spans):
    """spans: [(onset_s, offset_s)] per-note intervals, sorted by time.

    Returns dips[N-1]: the dip depth in dB between note k and note k+1. NaN when a note is too
    short or falls outside the audio. This only measures. It does not decide whether two notes
    belong to one phrase (a boundary with a large gap dips deeply anyway; the caller filters).
    """
    L, t = level_db(y, sr)

    def mid(a, b):
        q = (b - a) / 4.0
        m = (t >= a + q) & (t <= b - q)
        return float(np.median(L[m])) if m.any() else np.nan

    mids = [mid(a, b) for a, b in spans]
    out = np.full(max(0, len(spans) - 1), np.nan)
    for k in range(len(spans) - 1):
        on = spans[k + 1][0]
        m = (t >= on - EDGE_S) & (t <= on + EDGE_S)
        if m.any():
            out[k] = 0.5 * (mids[k] + mids[k + 1]) - float(L[m].min())
    return out
