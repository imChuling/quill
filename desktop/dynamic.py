"""Learn residual changes in the receiver's spectrum after its existing DDSP path.

One capture, no stored per-note waveforms or donor spectrum. This private hook
runs on the note worker, never on the audio callback or the paper renderer.
"""

from contextlib import ExitStack
from copy import deepcopy
from types import SimpleNamespace
import json

import numpy as np
from scipy.ndimage import gaussian_filter1d
import torch

from desktop.voicing import PARTS
import soxr
from neural.ddsp import HOP, SR

FPS = SR / HOP


def sample(audio, rate, style, neutral):
    with np.load(style, allow_pickle=False) as z:
        notes = json.loads(str(z["meta"]))
        hz = z["reference_hz"]
        pitch_hop = float(z["reference_hop"])
        db = z["reference_db"]
        level_hop = float(z["reference_level_hop"])
        start = float(z["reference_level_start"])
    if len(notes) < 5:
        return None
    centre = np.median([n["level_db"] for n in notes])
    clock = np.arange(48) / FPS
    if audio.ndim == 2:
        audio = audio.mean(1)
    audio = soxr.resample(audio.astype(np.float32), rate, SR)
    controls = []
    for m in notes[:: max(1, (len(notes) + 79) // 80)]:
        if m["dur"] < 0.19 or m["level_db"] < centre - 16:
            continue
        when = m["t_on"] + clock
        ref = 440 * 2 ** ((round(m["midi"]) - 69) / 12)
        pitch = np.interp(when / pitch_hop, np.arange(len(hz)), hz)
        valid = (
            (abs(pitch / ref - 1) < 0.047)
            & (clock < 0.84 * m["dur"])
            & (clock >= 0.012)
        )
        if valid.sum() < 16:
            continue
        pitch = np.interp(clock, clock[valid], pitch[valid])
        level = np.interp((when - start) / level_hop, np.arange(len(db)), db)
        level = gaussian_filter1d(level - centre, 2)
        # Same bounded drive as the keyboard. The voice's learned dB per
        # unit varies with register, so keep the fit near its neutral drive.
        drive = neutral + 0.55 * np.tanh(level / 18 / 0.55)
        a = round(m["t_on"] * SR)
        raw = audio[a : a + len(clock) * HOP]
        if (
            a < 0
            or len(raw) != len(clock) * HOP
            or not np.isfinite(raw).all()
            or np.std(raw) < 1e-5
        ):
            continue
        controls.append((pitch, drive, raw))
    if len(controls) < 5:
        return None
    return tuple(torch.tensor(np.array(x), dtype=torch.float32) for x in zip(*controls))


class Dynamics:
    def __init__(self, profile, clarity, neutral):
        self.beta = torch.tensor(profile["beta"], dtype=torch.float32)
        lo, hi = map(float, profile["support"])
        if (
            profile["version"] != 1
            or self.beta.shape != (6, PARTS)
            or not torch.isfinite(self.beta).all()
            or self.beta.abs().max() > 8
            or not 0 <= lo < hi <= 127
            or not -0.04 <= neutral <= 0.56
        ):
            raise ValueError("Invalid dynamic timbre data")
        self.mid, self.span = (lo + hi) / 2, max(4.0, (hi - lo) / 2)
        self.neutral = neutral
        self.state = clarity.state
        self.actions = None
        # Conservative interpolation in dB. Avoid applying a full correction
        # inferred from the recording's first few voiced frames at sustain.
        self.amount = 0.55
        self.damping = torch.tensor(profile["damping"], dtype=torch.float32)
        if (
            self.damping.shape != (2, 8)
            or not torch.isfinite(self.damping).all()
            or self.damping.min() < -5
            or self.damping.max() > 0
        ):
            raise ValueError("Invalid receiver noise response")

    def __call__(self, module, args, output):
        ctx = self.state.get()
        if ctx is None or ctx[1] is None:
            return output
        p, f = ctx
        amp, h, noise = output
        pitch = 69 + 12 * torch.log2(f.clamp_min(1.0) / 440.0)
        pos = pitch - self.mid
        z = (pos / self.span).clamp(-1.0, 1.0)
        trust = torch.exp(-0.5 * ((pos.abs() - self.span).clamp_min(0) / 6.0) ** 2)
        force = (args[1] - self.neutral) / 0.38
        t = (torch.arange(h.shape[1], dtype=h.dtype) - p) / FPS
        onset = torch.exp(-t.clamp_min(0.0) / 0.060)[None, :, None]
        action = self.actions.get() if self.actions is not None else None
        if action is not None and h.shape[1] > p:
            plan, offset, vel = action
            if offset == p:
                # Small relative cue for the receiver. No donor partials or
                # absolute energy, and no changes to MIDI pitch or note length.
                c, _, weight = plan[:, : h.shape[1] - p]
                touch = np.clip((vel - 94.0) / 60.0, -1, 0.55)
                force = force.clone()
                force[:, p:, 0] += 0.42 * touch + 0.55 * weight * c
        force = force.clamp(-1, 1)
        level, slope, drive, interaction, early, curve = self.beta
        db = (
            level
            + z * slope
            + force * (drive + interaction * z + curve * force)
            + early * onset
        )
        gain = torch.exp2(db.clamp(-6, 6) * trust * (self.amount / 6.0206))
        changed = h.clone()
        changed[:, :, :PARTS] *= gain

        def rms(x):
            return x.norm(dim=-1, keepdim=True) / (x.sum(-1, keepdim=True) + 1.0e-7)

        # Only lower existing masked noise bands, never open new ones.
        pads = torch.nn.functional.interpolate(
            self.damping[None], size=noise.shape[-1], mode="linear", align_corners=True
        )[0]
        damping = pads[0] + (pads[1] - pads[0]) * onset
        quiet = noise * torch.exp2(damping * trust * (self.amount / 6.0206))
        return amp * (rms(h) + 1.0e-8) / (rms(changed) + 1.0e-8), changed, quiet


def _error(rendered, recorded):
    """Equal-energy comparisons. Preserve transient detail and broad-band colour."""
    from neural.ddsp import multiscale_spectral_loss

    def normalize(z):
        return z * 0.08 / z.square().mean(1, keepdim=True).clamp_min(1e-9).sqrt()

    x, y = normalize(rendered), normalize(recorded)
    scales = (1024, 512, 256, 128, 64)
    mss = multiscale_spectral_loss(x, y, scales)

    def bands(z):
        spec = torch.stft(
            z, 512, 128, window=torch.hann_window(512), return_complex=True
        ).abs()
        grid = torch.log1p(0.00437 * torch.linspace(0, SR / 2, 257))
        w = (
            1.0 - (31 * grid[None, :] / grid[-1] - torch.arange(32)[:, None]).abs()
        ).clamp_min(0)
        p = w @ spec.square()
        return (p / p.sum(1, keepdim=True).clamp_min(1e-8) + 1e-6).pow(0.25)

    difference = bands(x) - bands(y)
    colour = difference.abs().mean() + difference.mean(2).abs().mean()
    return torch.stack((mss, colour))


def learn(model, base, info, audio, rate, style):
    if not info.get("register") or model.dec.n_harm < PARTS:
        return None
    from desktop.trained_keys import TrainedKeys

    data = sample(audio, rate, style, info["drive"])
    if data is None:
        return None
    f, l, y = data
    key = (69 + 12 * torch.log2(f.median(1).values / 440)).round()
    pitches, group = torch.unique(key, return_inverse=True)
    if len(pitches) < 3:
        return None
    # Deterministic interleaved split by pitch. Every repetition of the same
    # pitch stays on one side. The upstream DDSP asset saw the entire take.
    voice = SimpleNamespace(
        native=base,
        detail=True,
        expressive_detail=True,
        model=deepcopy(model).eval().requires_grad_(False),
    )
    TrainedKeys._configure_tone(voice, info, True, "balanced", True)
    result = dict(
        version=1,
        notes=len(f),
        support=[float(pitches.min()), float(pitches.max())],
        beta=np.zeros((6, PARTS)).tolist(),
        damping=np.zeros((2, 8)).tolist(),
    )
    response = Dynamics(result, voice.clarity, info["drive"])
    response.amount = 1.0
    voice.model.dec.register_forward_hook(response)

    def compare(rows):
        with ExitStack() as stack:
            stack.enter_context(voice.clarity.key(0))
            if voice.adaptation:
                stack.enter_context(voice.adaptation.key(0, 1.0))
            pred = voice.model(
                f[rows, :, None], l[rows, :, None], noise_gain=0.6, noise_gate_db=-1.0
            )
        return _error(pred, y[rows])

    @torch.no_grad()
    def score(valid):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(4407)
            return compare(valid)

    folds = []
    with torch.random.fork_rng(devices=[]):
        for j in range(3):
            valid = group % 3 == j
            train = torch.where(~valid)[0]
            if len(train) < 3:
                return None
            torch.manual_seed(207 + j)
            response.beta = b = torch.zeros_like(response.beta, requires_grad=True)
            response.damping = d = torch.zeros_like(
                response.damping, requires_grad=True
            )
            opt = torch.optim.Adam(
                [{"params": [b], "lr": 0.235}, {"params": [d], "lr": 0.14}]
            )
            initial = score(valid)
            fold = []
            for step in range(1, 25):
                rows = train[torch.randperm(len(train))[:5]]
                opt.zero_grad(set_to_none=True)
                spectral, colour = compare(rows)
                loss = (
                    spectral
                    + 16.0 * colour
                    + 0.003 * b.square().mean()
                    + 0.003 * d.square().mean()
                )
                if not torch.isfinite(loss):
                    return None
                loss.backward()
                opt.step()
                with torch.no_grad():
                    b.clamp_(-5, 5)
                    d.clamp_(-4, 0)
                    if step % 6 == 0:
                        ratios = score(valid) / initial.clamp_min(1e-6)
                        fold.append((ratios, b.detach().clone(), d.detach().clone()))
            folds.append(fold)
    # Share a single complexity decision across folds, and retain only one
    # averaged table. Large residuals from a single pitch must not win.
    best = 0.997
    chosen = None
    for index, checkpoint in enumerate(zip(*folds)):
        ratio, b, d = (torch.stack(part) for part in zip(*checkpoint))
        average = ratio.mean(0)
        cost = float(average.mean())
        if cost < best and average.max() <= 1.002 and (ratio.mean(1) < 1).sum() >= 2:
            best = cost
            chosen = dict(
                result,
                beta=b.mean(0).numpy().round(5).tolist(),
                damping=d.mean(0).numpy().round(5).tolist(),
                ratio=average.tolist(),
                step=(index + 1) * 6,
            )
    return chosen
