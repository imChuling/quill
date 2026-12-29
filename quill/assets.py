"""Typed references to a desktop library. Trajectories remain in the v1 format."""

import hashlib
import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Timbre:
    library: Path
    name: str
    sha256: str
    trained: str | None = None


@dataclass(frozen=True)
class Gestures:
    """Rows follow the stored note order, before retrieval or rendering."""

    features: np.ndarray
    trajectories: np.ndarray
    confidence: np.ndarray
    channels: tuple[str, ...]


@dataclass(frozen=True)
class Behavior:
    library: Path
    name: str
    sha256: str

    def read(self) -> Gestures:
        """Read a detached copy. Editing the arrays cannot change the recording."""
        if Path(self.name).name != self.name:
            raise ValueError("Expected a library name")
        data = (self.library / "user_styles" / (self.name + ".npz")).read_bytes()
        if hashlib.sha256(data).hexdigest() != self.sha256:
            raise ValueError("Behavior changed since selection")
        with np.load(io.BytesIO(data), allow_pickle=False) as bank:
            return Gestures(
                bank["features"],
                bank["trajectories"],
                bank["confidence"],
                tuple(str(k) for k in bank["traj_keys"]),
            )


@dataclass(frozen=True)
class Capture:
    timbre: Timbre
    behavior: Behavior
