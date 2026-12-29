"""Shared fixtures for the test suite."""

import numpy as np
import pytest

from tests.helpers import rng as rng
from tests.helpers import sr as sr


@pytest.fixture
def phrase_weights(tmp_path, monkeypatch):
    """Keep phrase memory and player response on the same temporary library."""
    from desktop.phrase_memory import SHAPES
    from neural import neural_take

    monkeypatch.setattr(neural_take, "USER_STYLES_DIR", tmp_path / "user_styles")
    generator = np.random.default_rng(21)
    weights = {
        name: generator.normal(0, 0.16, shape).astype("f")
        for name, shape in SHAPES.items()
    }
    np.savez(tmp_path / "phrase_gru.npz", **weights)
    return weights
