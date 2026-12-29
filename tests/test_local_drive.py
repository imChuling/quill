from types import SimpleNamespace as S
import numpy as np
import pytest
import torch
from desktop.drive import Drive
from desktop.energy import Energy
from desktop.local_drive import LocalDrive, respond


def mixed(kinds, offset=0):
    blocks = []
    labels = []
    meta = []
    t = 0.0
    for kind in kinds:
        duration = {"sustain": 1.25, "impact": 1.8, "pulsed": 0.32}[kind]
        count = 8 if kind == "pulsed" else 4
        x = np.arange(int(duration * 100)) * 0.01
        for j in range(count):
            if kind == "impact":
                y = -14 - 17 * x + np.sin(x * 31)
                if not j:
                    meta.append(dict(t_on=t, dur=count * duration))
            else:
                y = (
                    -12 - 23 * np.minimum(x / 0.18, 1)
                    if kind == "pulsed"
                    else -17 + 3 * np.sin(x * 6)
                )
                meta.append(dict(t_on=t, dur=duration))
            blocks.append(y)
            labels.append((t, t + duration, kind))
            t += duration
        blocks.append(np.full(40, -75.0))
        t += 0.4
    b = S(
        meta=meta,
        reference=S(levels=np.concatenate(blocks) + offset, level_start=0.0, level_hop=0.01),
    )
    return LocalDrive.fit(b, Drive.fit(b, Energy.fit(b))), labels


@pytest.mark.parametrize(
    "order",
    [
        ("impact", "pulsed", "sustain"),
        ("pulsed", "sustain", "impact"),
        ("sustain", "impact", "pulsed"),
    ],
)
def test_mixed_capture_with_merged_impacts(order):
    d, segments = mixed(order)
    assert set(d.profiles) == set(order)
    assert d.summary() == mixed(order, -9.0)[0].summary()
    assert len({e.row for e in d.events if e.kind == "impact"}) == 1
    assert d.summary()["impact"] >= 2
    for e in d.events:
        assert any(a <= e.time < b and k == e.kind for a, b, k in segments)
    assert d.profiles["impact"].energy.fall == pytest.approx(17, abs=1)
    assert d.profiles["sustain"].energy.fall == 0


def test_keyboard_uses_history_and_supported_actions():
    d, _ = mixed(("impact", "pulsed", "sustain"))
    assert d.select("mixed", 115, True, 0.25, None) == "sustain"
    assert d.select("mixed", 115, False, 0.3, 0.06) == "pulsed"
    assert d.select("mixed", 115, False, None, None) == "impact"
    assert d.select("mixed", 80, False, None, None) == "sustain"
    assert d.select("impact", 75, False, 0.32, 0.02) == "impact"
    s, _ = mixed(("sustain",))
    assert s.select("impact", 120, False, None, None) == "sustain"


def test_receiver_bounded_causal_and_partial_specific():
    x = torch.linspace(-1, 1, 170).view(1, -1, 1)
    hold = torch.tensor([[[3.0, -3.0, 0.0]]])
    trust = torch.tensor([[[0.8, 0.8, 0.0]]])
    p = x * 0.1
    y = respond(x, p, trust, -hold, hold)
    assert y.shape == (1, 170, 3)
    assert torch.isfinite(y).all() and y.abs().max() <= 1
    assert torch.allclose(y[:, :, 2], p[:, :, 0])
    assert not torch.allclose(y[:, :, 0], y[:, :, 1])
    assert torch.allclose(y[:, :40], respond(x[:, :40], p[:, :40], trust, -hold, hold))
