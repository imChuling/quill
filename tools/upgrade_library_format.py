"""Upgrade behaviour library npz files to the v1.0 format.

Adds the format_version / source / license / fps metadata fields. Files that
already have format_version are skipped, so running it twice is safe.

Run: python tools/upgrade_library_format.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np

CKPT = Path(__file__).resolve().parent.parent / "checkpoints"

SPECS = {
    "urmp_vn_trajectories.npz": {
        "source": "URMP violin (University of Rochester Multi-Modal Music Performance dataset)",
        "license": "Derived trajectories (no audio); source dataset license unconfirmed — requires registration and citation",
    },
    "urmp_tpt_trajectories.npz": {
        "source": "URMP trumpet (University of Rochester Multi-Modal Music Performance dataset)",
        "license": "Derived trajectories (no audio); source dataset license unconfirmed — requires registration and citation",
    },
    "guitarset_trajectories.npz": {
        "source": "GuitarSet acoustic guitar (Xi et al., ISMIR 2018)",
        "license": "Derived trajectories (no audio); source CC BY 4.0",
    },
    "glass_style.npz": {
        "source": "decent|SAMPLES Wine Glasses (twelve takes, three glasses + one fishbowl)",
        "license": "Derived trajectories (no audio); not published, see checkpoints/MODEL_CARDS.md",
    },
}

FORMAT_VERSION = "1.0"
FPS = 250


def upgrade(fname, spec):
    path = CKPT / fname
    if not path.exists():
        print(f"  SKIP  {fname} (not found)")
        return
    d = dict(np.load(str(path), allow_pickle=False))
    if "format_version" in d:
        print(f"  SKIP  {fname} (already v{d['format_version']})")
        return
    d["format_version"] = np.array(FORMAT_VERSION)
    d["source"] = np.array(spec["source"])
    d["license"] = np.array(spec["license"])
    d["fps"] = np.array(FPS, dtype=np.int32)
    d["traj_units"] = np.array(["cents_from_median", "z_score", "log2_residual", "log10_residual"])
    np.savez_compressed(str(path), **d)
    print(f"  OK    {fname} -> v{FORMAT_VERSION}")


def main():
    print("Upgrading behavior libraries to v1.0 format...\n")
    for fname, spec in SPECS.items():
        upgrade(fname, spec)
    print("\nDone.")


if __name__ == "__main__":
    main()
