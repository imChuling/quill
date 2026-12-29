"""Native DDSP capture and controller invariants. No private weights required."""

import hashlib
from types import SimpleNamespace

import numpy as np
import pytest

from desktop import native_capture as nc
from desktop.performance import NativeGesture


def test_separate_training_and_selection():
    torch = pytest.importorskip("torch")
    freq = torch.full((1, 80 * 12, 1), 440.0)
    freq[:, :80] = 0
    level = torch.arange(freq.numel()).reshape_as(freq)
    audio = torch.arange(2 * freq.numel())[None]
    train, valid = nc.windows(freq, level, audio, 2)
    assert len(train[0]) == 9 and len(valid[0]) == 2
    assert train[2].min() == 160 and train[2].max() < valid[2].min()
    assert valid[2][0, 0] == 2 * valid[1][0, 0, 0]
    with pytest.raises(ValueError, match="pitched"):
        nc.windows(freq * 0, level, audio, 2)


def test_no_selection_no_publication():
    torch = pytest.importorskip("torch")
    from neural.ddsp import DDSP, HOP

    model = DDSP(dropout=0.0)
    batch = (torch.full((1, 80, 1), 440.0), torch.zeros(1, 80, 1), torch.zeros(1, 80 * HOP))
    with pytest.raises(ValueError, match="improvement"):
        nc.fit(model, batch, batch, steps=0)


def test_native_rejects_altered_weights(tmp_path, monkeypatch):
    from desktop import match
    from neural import neural_take

    monkeypatch.setattr(neural_take, "USER_DDSP_DIR", tmp_path)
    model = tmp_path / "solo.pt"
    model.write_bytes(b"original")
    meta = dict(
        method=nc.METHOD, base="glass", model_sha256=hashlib.sha256(model.read_bytes()).hexdigest()
    )
    monkeypatch.setattr(match, "model_info", lambda k: meta)
    assert nc.native_base("ddsp:solo") == "glass"
    model.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        nc.native_base("ddsp:solo")
    meta["method"] = "old"
    assert not nc.native_base("ddsp:solo")


@pytest.mark.parametrize("previous,depth,dipped", [(-1, 20, False), (0, 5, False), (0, 23, True)])
def test_native_only_shortens_detached_overlap(previous, depth, dipped):
    g = NativeGesture(np.zeros(12), None, None, previous, 0.0, np.zeros(4))
    player = SimpleNamespace(row=1, phrase=SimpleNamespace(edges={1: (depth, 0.03, 0.0)}))
    g.set_entry(player, 1.0)
    a = np.ones(round(0.16 * 44100))
    assert g.shape(a, 44100, 250) is a
    g.entry(a, 44100)
    assert bool(a[0] < 0.5) == dipped and np.all(a > 0)
    long = np.ones(44100)
    g.entry(long, 44100)
    assert np.all(long[2500:] == 1.0)
