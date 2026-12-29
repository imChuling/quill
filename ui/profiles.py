"""Small, read-only previews of saved captures for the main page."""

from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np


def preview(folder, name, kind):
    if not name or not isinstance(name, str) or Path(name).name != name or kind not in ("tone", "hand"):
        return []
    try:
        root = Path(folder).resolve()
        file = (root / (name + ".npz")).resolve()
        if file.parent != root or file.stat().st_size > 32 * 1024 * 1024:
            return []
        with np.load(file, allow_pickle=False) as data:
            if kind == "tone":
                # Harmonic amplitudes in successive frames, indexed by harmonic.
                env = data["H_env"][:32].T
            else:
                # Stored note energy curves, in library order, before retrieval.
                env = data["trajectories"][:, list(data["traj_keys"]).index("energy"), :]
            if env.ndim != 2 or min(env.shape) == 0:
                return []
            rows = env[np.linspace(0, len(env)-1, min(18, len(env)), dtype=int)].astype(float)
            if not np.isfinite(rows).all():
                return []
            if kind == "tone":
                rows = np.sqrt(np.maximum(0, rows))
            span = np.ptp(rows)
            return ((rows-rows.min()) / span).round(4).tolist() if span else []
    except (OSError, KeyError, TypeError, IndexError, ValueError):
        return []


def behavior_preview(name):
    """Read paired note traces in stored units. Never load a decoder or run retrieval."""
    from neural import neural_take as bank

    if not isinstance(name, str) or not name or Path(name).name != name or name in bank.DISTILLED_BEHAVIORS:
        return []
    spec = bank.INSTRUMENTS.get(name) or bank.BEHAVIOR_ONLY.get(name)
    file = Path(spec["traj"]) if spec else Path(bank.USER_STYLES_DIR) / (name + ".npz")
    try:
        if file.is_symlink() or file.stat().st_size > 32 * 1024 * 1024:
            return []
        with ZipFile(file) as archive:
            if sum(i.file_size for i in archive.infolist()) > 128 * 1024 * 1024:
                return []
        with np.load(file, allow_pickle=False) as data:
            keys = list(data["traj_keys"].astype(str))
            curves = data["trajectories"]
            if curves.ndim != 3 or curves.shape[1] != len(keys) or curves.shape[2] < 2:
                return []
            confidence = data.get("confidence")
            if confidence is not None and confidence.shape != curves.shape[:2]:
                return []

            def valid(channel):
                if channel not in keys:
                    return np.zeros(len(curves), dtype=bool)
                j = keys.index(channel)
                ok = np.isfinite(curves[:, j]).all(axis=1)
                if confidence is not None:
                    ok &= np.isfinite(confidence[:, j]) & (confidence[:, j] > 0)
                return ok

            # Missing f0 is stored as a zero line with zero confidence.
            pitch, energy = valid("pitch"), valid("energy")
            indices = np.flatnonzero(pitch & energy)
            if not len(indices):
                indices = np.flatnonzero(pitch | energy)
            chosen = indices[np.linspace(0, len(indices) - 1, min(18, len(indices)), dtype=int)]
            frames = np.linspace(0, curves.shape[2] - 1, min(256, curves.shape[2]), dtype=int)
            rows = []
            for i in chosen:
                row = {"note": int(i) + 1}
                for key, mask in (("pitch", pitch), ("energy", energy)):
                    if mask[i]:
                        row[key] = curves[i, keys.index(key), frames].astype(float).tolist()
                rows.append(row)
            return rows
    except (OSError, BadZipFile, EOFError, KeyError, TypeError, IndexError, ValueError, OverflowError):
        return []
