"""Decoder calibration for note connections.

The behavior library stores connection depth in dB, measured from the recording and
independent of the decoder. At render time it becomes a notch depth in the loudness
control stream (z units). How many dB of dip one z unit produces depends on the decoder.
This module measures that curve: it places notches of several depths between two
sustained notes, synthesizes them and measures the dip with analysis.connection.boundary_dips.
"""

from __future__ import annotations

import numpy as np
import torch

from analysis.connection import boundary_dips
from neural.ddsp import HOP, SR
from neural.perform import apply_connection

FPS = SR // HOP
_DEPTHS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)


@torch.no_grad()
def calibrate(model, midis=(62, 69, 76), base=0.3, note_s=0.6, **synth_kw):
    """Return (z[K], dB[K]): notch depth against measured dip, with dB non-decreasing.

    For each pitch, render two sustained notes a whole tone apart (loudness fixed at
    base), then average over pitches. synth_kw is passed to DDSP.forward
    (noise_gain / noise_gate_db) and should match the settings of the real render.
    """
    dev = next(model.parameters()).device
    n = int(note_s * FPS)
    out = np.zeros((len(midis), len(_DEPTHS)))
    for i, m in enumerate(midis):
        hz = 440.0 * 2.0 ** ((np.array([m, m + 2]) - 69) / 12.0)
        f0 = torch.tensor(np.repeat(hz, n), dtype=torch.float32)[None, :, None].to(dev)
        for j, z in enumerate(_DEPTHS):
            loud = apply_connection(np.full(2 * n, base), [n], [z])
            torch.manual_seed(0)
            y = model(f0, torch.tensor(loud, dtype=torch.float32)[None, :, None].to(dev), **synth_kw)
            out[i, j] = boundary_dips(y.cpu().numpy()[0], SR, [(0.0, note_s), (note_s, 2 * note_s)])[0]
    return np.array(_DEPTHS), np.maximum.accumulate(out.mean(0))


def z_for_db(calib, db):
    """Map a target dip (dB) to a notch depth (z). Values outside the calibrated range clamp to the ends."""
    z, d = calib
    return np.interp(np.asarray(db, dtype=float), d, z)
