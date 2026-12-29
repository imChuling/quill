"""Calibration invariants, including a smooth bend and simultaneous voices."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from desktop import resonance as r
from neural.ddsp import DDSP, SR


def profile():
    db = np.zeros((len(r._GRID), r._COUNT))
    db[:, 1] = 8 * np.cos(r._GRID * 0.8)
    return r.encode(
        dict(
            notes=12, choice=(1.0, 0.0), cv_ratio=0.8, body=db, field=np.zeros_like(db)
        )
    )


def test_private_voice_preserves_energy_and_noise():
    m = DDSP().eval()
    other = DDSP().eval()
    other.load_state_dict(m.state_dict())
    f = torch.linspace(110.0, 1760.0, 140).view(2, 70, 1)
    loud = torch.zeros_like(f)
    with torch.inference_mode():
        a, h, n = m.dec(f, loud)
        m.dec.register_forward_hook(r.Response(profile(), m.dec.n_harm))
        b, g, v = m.dec(f, loud)
        assert not torch.equal(h, g) and torch.equal(n, v)
        assert torch.equal(h, other.dec(f, loud)[1])

        def energy(amp, dist):
            audible = f * m.harm.k < SR / 2
            return (amp * dist * audible / (dist.sum(-1, keepdim=True) + 1e-7)).norm(
                dim=-1
            )

        torch.testing.assert_close(energy(a, h), energy(b, g), atol=1e-7, rtol=1e-5)
        first = m.dec(f[:, :40], loud[:, :40])
        for x, y in zip(first, (b, g, v)):
            torch.testing.assert_close(x, y[:, :40], atol=2e-6, rtol=1e-4)


def test_bend_interpolates():
    response = r.Response(profile(), 60)
    f = torch.tensor([439.999, 440.0, 440.001]).reshape(1, -1, 1)
    amp = torch.ones_like(f)
    h = torch.ones(1, 3, 60)
    g = response(None, (f,), (amp, h, None))[1]
    assert (g[:, 1:] - g[:, :-1]).abs().max() < 0.0002


@pytest.mark.parametrize("bad", [81, float("nan"), float("inf")])
def test_invalid_table(bad):
    p = profile()
    p["tenths_db"][20][2] = bad
    with pytest.raises(ValueError):
        r.Response(p, 60)


def test_narrow_recording_is_not_extrapolated(tmp_path, monkeypatch):
    p = tmp_path / "style.npz"
    np.savez(p, reference_hz=[440], reference_hop=0.01, meta="[]")
    monkeypatch.setattr(r, "partials", lambda *args: [(440.0, np.ones(3))] * 8)
    assert r.learn(DDSP().dec, [], 44100, p, 0.16) is None
    assert r.encode(None) is None


def test_weak_support_fades():
    f = np.array([392.0, 440.0, 494.0, 523.0, 587.0])
    residual = np.ones((5, 12)) * 5
    body, field = r.estimate(f, residual, np.ones_like(residual))
    assert np.max(np.abs((body + field)[r._GRID < 40])) < 0.001
    assert np.max((body + field)[r._GRID == 69]) > 1
