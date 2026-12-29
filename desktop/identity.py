"""Performance-to-receiver boundary for automatic, sustained Solo notes.

The final phrase envelope is an observation in relative dB. It represents
effort only approximately. Do not infer brightness or breath from another
note in the bank. Decoder calibration and partial responses belong to T.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d

from desktop.boundary import ramp


def action(goal, fps, joined):
    """Split an anchored note into accent, local effort and change of effort.

    The envelope is already available at key down. None of these times are
    the duration or key-up of the incoming note. The key velocity goes to
    the existing receiver separately, so do not apply it twice.
    """
    db = np.asarray(goal, dtype=float)
    age = np.arange(len(db)) / fps
    region = (age >= 0.14) & (age < 0.25)
    if not region.any() or not np.all(np.isfinite(db)):
        return None
    level = gaussian_filter1d(db, max(0.5, 0.024 * fps), mode="nearest")
    anchor = float(np.median(level[region]))
    lag = max(1, round(0.06 * fps))
    change = level - np.pad(level, (lag, 0), mode="edge")[:-lag]
    # A deep inter-note valley is an articulation, not a sudden change of
    # resonator. Let the envelope handle the valley and the actual handoff.
    start = ramp((age - (0.052 if joined else 0.0)) / 0.075)
    motion = np.tanh((level - anchor) / 8.0 + 0.26 * np.tanh(change / 4.0))
    effort = start * motion
    return anchor, effort


def prepare(g, pitch, calibration, fps):
    """Snapshot a single action for both the attack and async DDSP tail."""
    if not getattr(g, "linked", None):
        return
    if getattr(g, "local_kind", None) != "sustain" and not (
        getattr(g, "local_kind", None) == "pulsed" and ("unified_at" in g.linked or "clock_db" in g.linked)
    ):
        return
    result = action(g.boundary.goal, fps, g.previous >= 0)
    if result is None:
        return
    anchor, effort = result
    # Convert relative level to this decoder's input units. Use a bounded
    # range around the calibrated operating point. Actual level and rapid
    # amplitude modulation are still rendered by the recorded envelope.
    slope = float(np.interp(pitch, np.arange(48, 85, 4), calibration[1]))
    if not np.isfinite(slope):
        return
    scale = max(10.0, slope)
    bias = 0.14 * np.tanh(anchor / (0.28 * scale))
    gain = min(0.31, 4.5 / scale)
    g.identity_drive = np.clip(g.neutral + bias + gain * effort, -2.6, 0.95)
    g.force_curve = effort
    g.boundary.native_attack = True
    g.linked["identity"] = True


def plan(length):
    """No donor spectral channels. Keep receiver touch and negative-force masking.

    The existing decoder hooks consume the pressure trajectory separately.
    A zero support channel disables the generic centroid correction, including
    its predicted-centroid subtraction. Zeroing brightness alone would not.
    """
    import torch

    return torch.zeros((3, length), dtype=torch.float32)

