"""Installed application bootstrap. Child workers use the same embedded Python."""

import os
import sys
from pathlib import Path


def run():
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root))
    data = Path.home() / "Library/Application Support/Quill"
    cache = Path.home() / "Library/Caches/Quill"
    os.environ["PYTHONNOUSERSITE"] = "1"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ.pop("PYTHONPATH", None)
    os.environ.pop("PYTHONHOME", None)
    os.environ["NUMBA_CACHE_DIR"] = str(cache / "numba")
    os.environ["MPLCONFIGDIR"] = str(cache / "matplotlib")
    os.environ["XDG_CACHE_HOME"] = str(cache)

    import torch

    # Same inference budget as the standalone preview on Apple Silicon.
    torch.set_num_threads(1)
    from desktop.paths import configure
    from ui.app_web import main

    configure(data)
    return main([arg for arg in sys.argv[1:] if not arg.startswith("-psn_")])


if __name__ == "__main__":
    raise SystemExit(run())
