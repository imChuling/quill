"""High-band extension (neural/hires.py): the model's own band is untouched, the noise bands keep their mapping, and
low notes get partials past the 60 trained harmonics."""

import numpy as np
import torch

from neural.ddsp import DDSP, HOP, SR
from neural.hires import K_OUT, SR_HI, _extend_noise, hf_match, synth_hires


def _model():
    torch.manual_seed(0)
    m = DDSP(dropout=0.0)
    m.eval()
    return m


def _controls(f0_hz, n=200):
    f0 = torch.full((1, n, 1), float(f0_hz))
    loud = torch.zeros((1, n, 1))
    return f0, loud


def _band_db(y, sr, lo, hi):
    S = np.abs(np.fft.rfft(y * np.hanning(len(y)))) ** 2
    f = np.fft.rfftfreq(len(y), 1 / sr)
    return 10 * np.log10(
        S[(f >= lo) & (f < hi)].sum() / len(y) ** 2 + 1e-20
    )  # mean power, independent of length


def test_harmonics_below_6k_match_the_16k_model():
    m = _model()
    f0, loud = _controls(220.0)
    with torch.no_grad():
        y16 = m(f0, loud, noise_gain=0.0, noise_gate_db=None)[0].numpy()
    y48 = synth_hires(m, f0, loud, noise_gain=0.0, noise_gate_db=None)[0].numpy()
    assert len(y48) == len(y16) * (SR_HI // SR)
    for lo, hi in ((100, 1000), (1000, 3000), (3000, 6000)):
        assert abs(_band_db(y48, SR_HI, lo, hi) - _band_db(y16, SR, lo, hi)) < 0.5


def test_low_notes_get_partials_above_the_60th_harmonic():
    m = _model()
    f0, loud = _controls(150.0)  # 60 x 150 Hz = 9 kHz
    y48 = synth_hires(m, f0, loud, noise_gain=0.0, noise_gate_db=None)[0].numpy()
    assert K_OUT > 60
    assert _band_db(y48, SR_HI, 10000, 14000) > _band_db(y48, SR_HI, 17000, 23000) + 20


def test_noise_bands_keep_their_mapping():
    nmag = torch.rand(1, 5, 65)
    out = _extend_noise(nmag, 193)
    assert out.shape == (1, 5, 193)
    assert torch.equal(out[..., :65], nmag)  # 125 Hz bands from 0 to 8 kHz are unchanged
    assert torch.all(out[..., -40:] == 0)  # nothing above F_MAX (16 kHz = band 128)


def test_hf_match_passes_through_without_a_table_entry():
    y = np.random.default_rng(0).standard_normal(4800).astype(np.float32)
    assert np.array_equal(hf_match(y, SR_HI, "no-such-instrument"), y)


def test_hop_scales_with_rate():
    assert (HOP * SR_HI) % SR == 0


def test_noise_density_below_6k_matches_the_16k_model():
    m = _model()
    f0, loud = _controls(220.0, n=2000)
    with torch.no_grad():
        n16 = (m(f0, loud, noise_gate_db=None) - m(f0, loud, noise_gain=0.0, noise_gate_db=None))[
            0
        ].numpy()
    n48 = (
        synth_hires(m, f0, loud, noise_gate_db=None)
        - synth_hires(m, f0, loud, noise_gain=0.0, noise_gate_db=None)
    )[0].numpy()
    for lo, hi in ((500, 2000), (2000, 6000)):
        assert abs(_band_db(n48, SR_HI, lo, hi) - _band_db(n16, SR, lo, hi)) < 1.0
