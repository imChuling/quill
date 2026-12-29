import numpy as np
import pytest

from tests.sound_regression import compare


@pytest.mark.parametrize("channel", ["audio", "hz", "level", "tilt", "noise", "events"])
def test_detects_change(tmp_path, channel):
    original = tmp_path / "reference"
    current = tmp_path / "candidate"
    arrays = {k: np.ones(20) for k in ("audio", "hz", "level", "tilt", "noise", "events")}
    for root in (original, current):
        root.mkdir()
        (root / "inputs.json").write_text("{}")
        np.savez(root / "case.npz", **arrays)
    compare(original, current)
    arrays[channel][8] += 0.000001
    np.savez(current / "case.npz", **arrays)
    with pytest.raises(ValueError, match=channel):
        compare(original, current)


def test_missing_reference_fails(tmp_path):
    (tmp_path / "inputs.json").write_text("{}")
    with pytest.raises(ValueError, match="empty"):
        compare(tmp_path, tmp_path)
