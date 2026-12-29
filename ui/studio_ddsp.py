"""Non-destructive Studio inserts. Each note owns its controls, including worker passes."""

from copy import copy

import numpy as np
from scipy.signal import find_peaks


def stagger(notes, interpreter, spread):
    """Keep the written roll intact and consume each explicit strum exactly once."""
    cursor = copy(interpreter)
    cursor.strum_spread = 0.078 * spread
    seq = sorted(notes, key=lambda n: n["start"])
    return [
        dict(n, start=n["start"] + offset, art="pluck") if n.get("art") == "strum" else n
        for n, offset in zip(seq, cursor.strum_offsets(seq))
    ]


def _vibrato(cents, fps, depth, rate):
    """Scale complete cycles, keeping drift, local amplitude and the two joins."""
    if len(cents) < 0.25 * fps or (depth == 0.5 and rate == 0.5):
        return
    peaks = find_peaks(cents, prominence=6.0, distance=max(1, int(fps / 10)))[0]
    widths = np.diff(peaks)
    valid = (widths >= fps / 9 - 1) & (widths <= fps / 3.5 + 1)
    edges = np.flatnonzero(np.diff(np.r_[False, valid, False]))
    speed = 2 ** (rate - 0.5)
    found = False
    for a, b in edges.reshape(-1, 2):
        if b - a < 2:
            continue
        marks = peaks[a : b + 1]
        start, end = marks[0], marks[-1]
        troughs = np.array([i + np.argmin(cents[i:j]) for i, j in zip(marks, marks[1:])])
        # Ignore repeated wide note changes, including ornaments.
        if np.median(cents[marks[:-1]] - cents[troughs]) > 160:
            continue
        found = True
        i = np.arange(start, end + 1)
        upper = np.interp(i, marks, cents[marks])
        lower = np.interp(i, troughs, cents[troughs])
        center = 0.5 * (upper + lower)
        span = np.maximum(3.0, 0.5 * (upper - lower))
        wave = cents[i] - center
        if rate != 0.5:
            # Follow the source cycle clock. Reuse nearby cycles at higher rates.
            phase = np.interp(i, marks, np.arange(len(marks)))
            warped = speed * phase
            cycle = np.minimum(np.floor(phase).astype(int), len(marks) - 2)
            # Crossfade adjacent source cycles instead of jumping at the
            # original boundaries when the output clock is faster or slower.
            right = np.minimum(cycle + 1, len(marks) - 2)
            index = np.stack([cycle, right])
            pos = marks[index] + (warped % 1.0) * np.diff(marks)[index]
            left_wave, right_wave = np.interp(pos, i, wave / span)
            blend = phase - cycle
            wave = span * ((1 - blend) * left_wave + blend * right_wave)
        fade = np.clip(np.minimum(i - start, end - i) / (0.045 * fps), 0.0, 1.0)
        cents[i] += fade * (center + 2 * depth * wave - cents[i])
    # An explicit increase on a straight note is a manual request, never
    # evidence of vibrato in the recording. Leave bends and short notes alone.
    if not found and depth > 0.5 and np.ptp(cents) < 12.0:
        t = np.arange(len(cents)) / fps
        ramp = np.clip((t - 0.12) / 0.18, 0.0, 1.0)
        cents += (depth - 0.5) * 64 * ramp * np.sin(2 * np.pi * 5.5 * speed * t)


def pitch_curve(hz, midi, fps, shape, previous=-1, slide=False):
    """Operate in cents on a private note. Never resample the key's time grid."""
    if shape.depth == shape.rate == shape.slide == 0.5 or len(hz) < 4 or not np.all(hz > 0):
        return hz
    base = 440 * 2 ** ((midi - 69) / 12.0)
    cents = 1200 * np.log2(hz.astype(float) / base)
    original = cents.copy()
    first = 0
    if previous >= 0 and previous != midi:
        # Only stretch the entry. The held part and the next note stay in time.
        limit = min(len(cents) - 1, round(0.36 * fps))
        arrival = np.flatnonzero(np.abs(cents[: limit + 1]) < 35.0)
        if abs(cents[0]) > 50 and len(arrival) and arrival[0] >= 2:
            end = int(arrival[0])
            first = end
            if shape.slide != 0.5:
                target = min(max(1, round(end * 2 ** (2 * shape.slide - 1))), len(hz) - 2)
                join = min(len(hz) - 1, max(end, target) + round(0.06 * fps))
                i = np.arange(join + 1)
                cents[i] = np.interp(
                    np.interp(i, [0, target, join], [0, end, join]), i, original[i]
                )
                first = join
        elif shape.slide > 0.5 and (slide or abs(cents[0]) < 50):
            # On an unbent connected key the upper half requests portamento.
            first = min(len(hz) - 1, round((shape.slide - 0.5) * 0.36 * fps))
            t = np.linspace(0.0, 1.0, first + 1)
            cents[: first + 1] += (
                (np.clip(previous - midi, -12, 12) * 100 - cents[0]) * (1 - t) ** 2 * (1 + 2 * t)
            )
    _vibrato(cents[first:], fps, shape.depth, shape.rate)
    if np.array_equal(original, cents):
        return hz
    return (hz * np.exp2((cents - original) / 1200)).astype(hz.dtype)


class VoiceInsert:
    """Keep the original DDSP model and hooks. No shared gain or mutable hook."""

    def __init__(self, model, shape, onsets):
        self.model, self.shape, self.onsets = model, shape, onsets

    def __getattr__(self, name):
        return getattr(self.model, name)

    def __call__(self, f0, loud, **kwargs):
        if self.shape.air != 0.5:
            kwargs["noise_gain"] = kwargs.get("noise_gain", 1.0) * 10 ** (
                (self.shape.air - 0.5) * 0.9
            )
        y = self.model(f0, loud, **kwargs)
        if self.onsets is not None and len(self.onsets) and self.shape.pick != 0.5:
            sr = self.model.harm.sr
            n = round(0.065 * sr)
            gain = 10 ** ((self.shape.pick - 0.5) * 0.6)
            fade = y.new_tensor(1.0 + (gain - 1.0) * np.cos(np.linspace(0.0, np.pi / 2, n)) ** 2)
            y = y.clone()
            for onset in self.onsets:
                i = round(onset * sr)
                segment = y[..., i : i + n]
                segment.mul_(fade[: segment.shape[-1]])
        return y


class CenteredPickup(tuple):
    """A private copy of the Studio control tuple with a corrected first note."""
    __slots__ = ()


def center_pickup(ctl, midi, *, reference=None):
    """Remove a sustained pitch offset between two in-tune anchors.

    Only used for an unjoined vibrato pickup in Follow take. Leave brief
    ornaments, moving bends and the donor's subsequent cycles untouched.
    """
    hz, _, fps = ctl[:3]
    n = round(.65 * fps)
    if fps < 50 or len(hz) < n or not np.all(hz[:n] > 0):
        return ctl
    measured = 1200 * np.log2(hz[:n] / (440 * 2 ** ((midi - 69) / 12)))
    # Classify on the donor's original log2 offsets. The live curve may
    # already be clipped to a semitone, so dividing by gain loses information.
    if reference is None:
        cents = measured
    else:
        if len(reference) < n or not np.isfinite(reference[:n]).all():
            return ctl
        cents = 1200 * np.asarray(reference[:n], dtype=float)
    far = np.flatnonzero(np.abs(cents) >= 40)
    if not far.size or far[0] > .12 * fps or abs(cents[0]) > 15:
        return ctl
    start = far[0]
    near = np.flatnonzero(np.abs(cents[start:]) < 18)
    if not near.size or near[0] < .15 * fps:
        return ctl
    end = start + near[0]
    if end > .55 * fps or abs(np.median(cents[end:])) > 15:
        return ctl
    body = cents[start:end]
    bias = np.median(body)
    if not 45 <= abs(bias) <= 95 or np.ptp(np.percentile(body, [10, 90])) > 25:
        return ctl
    # Apply only the offset actually present after intensity and limiting.
    applied = np.median(measured[start:end])
    if not np.isfinite(applied) or applied * bias <= 0:
        return ctl
    left = np.flatnonzero(np.abs(cents[:start]) <= 15)[-1]
    weight = np.ones(end - left)
    ramp = min(round(.024 * fps), len(weight) // 2)
    weight[:ramp] = np.clip(measured[left:left + ramp] / applied, 0., 1.)
    weight[-ramp:] = np.clip(measured[end - ramp:end] / applied, 0., 1.)
    out = hz.copy()
    out[left:end] *= np.exp2(-applied * weight / 1200)
    return CenteredPickup((out, *ctl[1:]))


def sustain_window(hz, fps, *, pickup=False):
    """Find complete, stable cycles in the last second before the exit fade.

    Return the safe end and desired span in seconds. The player still chooses
    the closest correlated waveform seam. Do not loop an isolated pitch bend.
    """
    if len(hz) < fps or not np.all(hz > 0):
        return None
    end = len(hz) - round(.08 * fps)
    start = max(round(.25 * fps), end - round(1.35 * fps))
    if pickup:
        # A corrected pickup contains an extra motion before the first cycle.
        # Exclude that motion and the blend into the unwarped note ending.
        start = max(start, round(.5 * fps))
        end -= round(.20 * fps)
    cents = 1200 * np.log2(hz[start:end] / np.median(hz[start:end]))
    peaks = find_peaks(cents, prominence=5., distance=max(1, int(fps / 14)))[0]
    if len(peaks) < 3:
        return None
    periods = np.diff(peaks)
    period = np.median(periods)
    if not fps / 13 <= period <= fps / 2.3:
        return None
    # The blend back to the original release may add a partial cycle.
    # Use the most recent coherent run, never a span across two gestures.
    # At the faster pickup rates, rounding both peak indices to frames
    # contributes up to one frame of error to a measured interval.
    stable = np.abs(periods - period) <= .15 * period + (1 if pickup else 0)
    edges = np.flatnonzero(np.diff(np.r_[False, stable, False]))
    for left, right in edges.reshape(-1, 2)[::-1]:
        if len(cents) - peaks[right] > 2.15 * period:
            break
        if right - left >= 2 and peaks[right] - peaks[left] >= .35 * fps:
            return float(start + peaks[right]) / fps, float(peaks[right] - peaks[left]) / fps
    return None


def key_insert(shape, voice, event, acoustic, options):
    """Bind one control snapshot before attack and asynchronous sustain diverge."""
    from desktop.key_synthesis import prepare_controls

    if "prepared" in options:
        controls, prefix = options["prepared"]
    else:
        controls = prepare_controls(
            voice, event.pitch, acoustic.controls, acoustic.gesture, options.get("excitation")
        )
        prefix = 0
    hz = controls.hz[prefix:]
    previous = event.previous if event.art in ("slide", "legato") else -1
    tuned = pitch_curve(hz, event.pitch, voice.fps, shape, previous, event.art == "slide")
    if tuned is not hz:
        controls = controls._replace(hz=np.concatenate((controls.hz[:prefix], tuned)))
    if not event.behavior and shape.touch != 0.5:
        # Your keys has no donor. Adjust velocity contrast around mezzo-forte.
        delta = (event.velocity - 80) / 80 * (shape.touch - 0.5) * 0.24
        controls = controls._replace(loud=controls.loud + delta)
    options["prepared"] = controls, prefix
    window = None
    retimed = shape.rate != .5 and tuned is not hz
    if (retimed or isinstance(acoustic.controls, CenteredPickup)) and len(tuned) <= 2 * voice.fps:
        window = sustain_window(tuned, voice.fps, pickup=isinstance(acoustic.controls, CenteredPickup))
    if window or shape.air != .5:
        voice = copy(voice)
        voice.sustain_window = window
    if shape.air != .5:
        # Keyboard Pick is applied in the per-key mixer, not in the decoder.
        voice.model = VoiceInsert(voice.model, shape, ())
    return voice


def phrase_render(take, instrument, shape):
    """Private phrase cursor for Classic, Phrase and Reference. Keep the shared take intact."""
    from neural.ddsp import HOP

    local = copy(take)
    local._voices = take._voices.copy()
    voice = copy(take.voice(instrument))
    local._voices[instrument] = voice
    fps = take.sr / HOP

    class PhraseInsert(VoiceInsert):
        def __call__(self, f0, loud, **kwargs):
            hz = f0[0, :, 0].cpu().numpy().copy()
            for i, note in enumerate(self.notes):
                start, end = self.edges[i : i + 2]
                previous = self.notes[i - 1]["midi"] if i else -1
                hz[start:end] = pitch_curve(
                    hz[start:end], note["midi"], fps, shape, previous, note["art"] == 2
                )
            return super().__call__(f0.new_tensor(hz).view_as(f0), loud, **kwargs)

    insert = voice.model = PhraseInsert(voice.model, shape, ())

    def phrases(*args, **kwargs):
        for notes in take._phrases(*args, **kwargs):
            durations = np.array([n["dur"] for n in notes])
            if kwargs.get("expressive"):
                edges = np.rint(np.r_[0.0, durations.cumsum()] * fps).astype(int)
            else:
                # Classic overlaps neighboring control segments by up to 20 ms.
                lengths = np.maximum(4, (durations * fps).astype(int))
                overlap = np.minimum(int(0.020 * fps), np.minimum(lengths[:-1], lengths[1:]) // 2)
                edges = np.r_[0, (lengths - np.r_[overlap, 0]).cumsum()]
            insert.notes, insert.edges = notes, edges
            insert.onsets = edges[:-1] / fps
            yield notes

    local._phrases = phrases
    return local.render
