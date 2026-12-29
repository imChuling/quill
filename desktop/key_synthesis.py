"""Convert a trained key's live controls to the DDSP time and loudness scales."""

from typing import NamedTuple

import numpy as np

from runtime.engine import LOUD_GAIN


class DecoderControls(NamedTuple):
    hz: np.ndarray
    loud: np.ndarray
    clean: object
    envelope: object
    release: float
    flow: object


def prepare_controls(voice, pitch, ctl, gesture, excitation) -> DecoderControls:
    from neural.perform import control_from_score

    clean = getattr(voice, "clarity", None)
    envelope = None
    release = 1.0
    if ctl is None:
        hz, loud, _ = control_from_score([dict(midi=pitch, dur=1.8)])
        hz, loud = hz.numpy().ravel(), loud.numpy().ravel()
    else:
        f0, amp, fps = ctl[:3]
        loop = ctl[5] if len(ctl) > 5 else None
        if len(ctl) > 6:
            release = ctl[6][1]
        # Convert Quill's own linear live controls back to the decoder's
        # loudness units. Keep the phrase's relative gain across keys.
        index = (
            np.arange(max(round(1.8 * voice.fps), int(len(f0) * voice.fps / fps))) * fps / voice.fps
        )
        hz = np.interp(index, np.arange(len(f0)), f0)
        if loop is not None and len(loop):
            tail = index >= len(f0)
            phase = (index[tail] - len(f0)) % len(loop)
            cents = np.interp(phase, np.arange(len(loop) + 1), np.r_[loop, loop[0]])
            hz[tail] = f0[-1] * np.exp2((cents - loop[0]) / 1200.0)
        if gesture is None:
            if excitation in ("sustain", "pluck"):
                from desktop.effort import prepare

                envelope = prepare(
                    amp, fps, pitch, voice.response, excitation == "pluck", voice.losses
                )
            if envelope is not None:
                loud = np.interp(index, np.arange(len(amp)), envelope.drive)
            else:
                env = np.interp(index, np.arange(len(amp)), amp)
                loud = np.clip(0.25 + np.log(np.maximum(env, 0.001)) / (2 * LOUD_GAIN), -4.0, 1.0)
        else:
            separate = hasattr(gesture, "identity_drive")
            drive = gesture.identity_drive if separate else gesture.drive(pitch, voice.response)
            if not separate and hasattr(gesture, "force_curve"):
                from desktop.drive import decoder_input

                drive = decoder_input(drive, gesture, len(f0))
            if hasattr(gesture, "boundary") and voice.drive_span:
                # Keep the timbre near its stable calibrated region. The
                # boundary envelope restores the full gesture after DDSP.
                drive = gesture.neutral + voice.drive_span * np.tanh(
                    (drive - gesture.neutral) / voice.drive_span
                )
            if excitation and hasattr(gesture, "boundary"):
                from desktop.effort import bounded, sensitivity

                drive = bounded(drive, gesture.neutral, sensitivity(voice.response, pitch))
            loud = np.interp(index, np.arange(len(drive)), drive)
    flow = getattr(gesture, "flow75", None)
    if flow is not None:
        from desktop.flow75 import tune

        hz = tune(hz, flow)
    return DecoderControls(hz, loud, clean, envelope, release, flow)
