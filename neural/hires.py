"""High-band extension for DDSP timbres: resynthesize at 48 kHz from the decoder's own outputs.

The models are trained and synthesized at 16 kHz, so nothing above 8 kHz is ever produced and the result sounds dull.
The decoder still gives, every frame, the amplitude of each harmonic below 8 kHz and a 65-band noise envelope. Here
the harmonic synthesizer and the noise filter run at 48 kHz instead. Below 8 kHz the harmonic amplitudes and noise
bands are the model's, unchanged up to 6 kHz. Above 8 kHz each frame's harmonics continue the log-amplitude slope
fitted between 2 and 6 kHz, with an extra roll-off and a ceiling, and the noise continues from its top bands the same way.
Harmonics between 6 and 8 kHz are lifted to the same line where the resampling filter of the training audio pulled
them below it.

This is a heuristic, not learned: the model knows nothing above 8 kHz. It is off by default (NeuralTake.render
hires=False) and nothing in the paper uses it.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from neural.ddsp import HarmonicSynth

SR_HI = 48000
EXTRA_DB_PER_OCT = -6.0  # roll-off added to the fitted slope above the trained band
F_MAX = 16000.0  # nothing is synthesized above this
K_OUT = 128  # partials available to the extension; 60 trained harmonics stop at 11.8 kHz on G3
EQ_TABLE = Path(__file__).with_name(
    "hires_eq.json"
)  # per-instrument high-band match to real recordings


def _extend_harmonics(f0, amp, dist, sr_tr, harm_max, extra_db=EXTRA_DB_PER_OCT):
    """[B,T,K_OUT] harmonic amplitudes: the model's below sr_tr/2, extrapolated above it (up to K_OUT partials)."""
    K = dist.shape[-1]
    if K < K_OUT:
        dist = F.pad(dist, (0, K_OUT - K))
    Kp = dist.shape[-1]
    k = torch.arange(1, Kp + 1, device=f0.device, dtype=f0.dtype).view(1, 1, Kp)
    freqs = f0 * k
    ny = sr_tr / 2.0
    trained = (freqs < ny) & (k <= K)
    if harm_max:
        trained = trained & (k <= float(harm_max))
    # same order as HarmonicSynth: normalize over the model's own K harmonics, then mask; the masked share is dropped
    d = dist[..., :K] / (dist[..., :K].sum(-1, keepdim=True) + 1e-7)
    d = F.pad(d, (0, Kp - K)) * trained.float()
    A = amp * d  # identical to the 16 kHz synthesis below ny

    # per-frame fit of log amplitude against log2 frequency from ny/4 to 0.75 ny. The band just under Nyquist is left
    # out: the training audio was resampled to 16 kHz, and the anti-alias filter already pulls it down.
    fit = trained & (freqs >= ny / 4.0) & (freqs <= 0.75 * ny)
    x = torch.log2(freqs.clamp(min=1.0))
    y = torch.log(A.clamp(min=1e-9))
    w = fit.float() * A  # weight by amplitude so near-silent harmonics do not steer the slope
    sw = w.sum(-1, keepdim=True) + 1e-12
    mx = (w * x).sum(-1, keepdim=True) / sw
    my = (w * y).sum(-1, keepdim=True) / sw
    slope = (w * (x - mx) * (y - my)).sum(-1, keepdim=True) / (
        (w * (x - mx) ** 2).sum(-1, keepdim=True) + 1e-9
    )
    slope = slope.clamp(max=0.0)  # never rising
    # only extend frames whose trained band reaches near Nyquist (a harm_max cut far below it would leave a gap) and
    # that have at least three harmonics in the fit band
    top_f = torch.where(trained, freqs, torch.zeros_like(freqs)).amax(-1, keepdim=True)
    ok = ((top_f >= 0.8 * ny) & (fit.sum(-1, keepdim=True) >= 3)).float()
    extra = extra_db / 20.0 * np.log(10.0)  # natural-log amplitude per octave
    over = (x - np.log2(ny)).clamp(min=0.0)  # octaves above the trained band
    ext = torch.exp(my + slope * (x - mx) + extra * over)  # the fitted line, continued
    above = (~trained) & (freqs >= ny) & (freqs < F_MAX)
    # the anti-alias droop just under Nyquist: lift those harmonics to the fitted line where they fall below it
    droop = trained & (freqs > 0.75 * ny)
    A = torch.where(droop & (ok > 0), torch.maximum(A, ext), A)
    return torch.where(above, ext * ok, A)


def _extend_noise(nmag, n_out, extra_db=EXTRA_DB_PER_OCT):
    """[B,T,N] bands of 125 Hz up to sr_tr/2 -> [B,T,n_out] bands of 125 Hz up to SR_HI/2."""
    B, T, N = nmag.shape
    out = nmag.new_zeros(B, T, n_out)
    out[..., :N] = nmag
    ref = nmag[..., N - 8 :].mean(-1, keepdim=True)  # top 1 kHz of the trained band
    top_hz = (N - 1) * 125.0
    hz = torch.arange(N, n_out, device=nmag.device, dtype=nmag.dtype) * 125.0
    g = torch.exp(extra_db / 20.0 * np.log(10.0) * torch.log2(hz / top_hz))
    g = torch.where(hz < F_MAX, g, torch.zeros_like(g))
    out[..., N:] = ref * g.view(1, 1, -1)
    return out


@torch.no_grad()
def synth_hires(
    model,
    f0,
    loud,
    noise_gain=1.0,
    noise_gate_db=-1.5,
    noise_lowcut=None,
    harm_max=None,
    sr=SR_HI,
    extra_db=EXTRA_DB_PER_OCT,
):
    """Same inputs as DDSP.forward; returns audio at sr (48 kHz) as a [B, T*hop_hi] tensor."""
    sr_tr, hop_tr = model.harm.sr, model.harm.hop
    ratio = sr / sr_tr
    hop = int(round(hop_tr * ratio))
    assert abs(hop - hop_tr * ratio) < 1e-6, "sr must be an integer multiple of the model rate"
    amp, dist, nmag = model.dec(f0, loud)
    if noise_lowcut:
        nmag = nmag * model.noise_lowcut_gain(f0, noise_lowcut)
    A = _extend_harmonics(f0, amp, dist, sr_tr, harm_max, extra_db)
    total = A.sum(-1, keepdim=True)
    syn = HarmonicSynth(A.shape[-1], sr, hop).to(f0.device)
    harm = syn(f0, total, A / (total + 1e-9))

    n_fft = int(round((nmag.shape[-1] - 1) * 2 * ratio))  # keeps the 125 Hz band spacing
    bands = n_fft // 2 + 1
    nm = _extend_noise(nmag, bands, extra_db)
    n = f0.shape[1] * hop
    noise = torch.rand(f0.shape[0], n, device=f0.device) * 2 - 1
    win = torch.hann_window(n_fft, device=f0.device)
    spec = torch.stft(noise, n_fft, n_fft // 2, window=win, return_complex=True, center=True)
    fr = spec.shape[2]
    mags = F.interpolate(
        nm.transpose(1, 2), size=fr, mode="linear", align_corners=False
    )  # [B,bands,fr]
    noise = torch.istft(spec * mags, n_fft, n_fft // 2, window=win, length=n, center=True)
    noise = (
        noise * ratio**0.5
    )  # white noise spreads over ratio times the bandwidth; keep its density per hertz
    if noise_gate_db is not None:
        gate = torch.sigmoid((loud.squeeze(-1) - noise_gate_db) * 10.0)
        gate = F.interpolate(gate.unsqueeze(1), size=n, mode="linear", align_corners=False).squeeze(
            1
        )
        noise = noise * gate
    return harm + noise_gain * noise


def hf_match(y: np.ndarray, sr: int, instrument: str) -> np.ndarray:
    """Static high-band EQ that moves a 48 kHz render toward the long-term spectrum of the instrument's real recordings.

    The table (hires_eq.json, written by tools/measure_hf_envelope.py) holds a gain per third-octave band from about
    7 kHz up: the median band-energy share of the real recordings minus that of extended renders. Below 7 kHz the gain
    is 0, so the model's own band is untouched. Instruments without wideband recordings have no entry and pass through.
    """
    if not EQ_TABLE.exists():
        return y
    entry = json.loads(EQ_TABLE.read_text()).get(str(instrument))
    if not entry:
        return y
    from scipy.signal import fftconvolve, firwin2

    hz = np.asarray(entry["band_hz"], float)
    g = np.asarray(entry["gain_db"], float)
    grid = np.linspace(0.0, sr / 2.0, 2049)
    gain_db = np.interp(np.log2(np.maximum(grid, 1.0)), np.log2(hz), g, left=0.0, right=g[-1])
    taps = firwin2(
        2047, grid / (sr / 2.0), 10 ** (gain_db / 20.0)
    )  # linear phase, delay 1023 samples
    out = fftconvolve(y, taps, mode="full")[1023 : 1023 + len(y)]
    return out.astype(y.dtype, copy=False)
