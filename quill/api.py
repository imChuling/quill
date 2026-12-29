"""File-based access to the local instrument. Importing this module opens no devices."""

import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Literal

from .assets import Behavior, Capture, Timbre


class ResearchSession:
    """One local library per worker. Use as a context manager in a guarded script.

    The child owns Quill's process-wide model caches and desktop paths. No
    performance state or open audio stream is shared with the calling process.
    """

    def __init__(self, library):
        self.library = Path(library).expanduser().resolve()
        self._pool = None

    def __enter__(self):
        from ._engine import initialize

        if self._pool is not None:
            raise RuntimeError("Session already open")
        self._pool = ProcessPoolExecutor(
            max_workers=1,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=initialize,
            initargs=(self.library,),
        )
        return self

    def __exit__(self, *exc):
        self._pool.shutdown(wait=True)
        self._pool = None

    def _call(self, operation, *args):
        if self._pool is None:
            raise RuntimeError("Use 'with ResearchSession(library) as session:'")
        return self._pool.submit(operation, self.library, *args).result()

    def capture(self, recording, *, name=None) -> Capture:
        """Save a spectral snapshot and behavior library from one solo take."""
        from ._engine import capture

        path = Path(recording).expanduser().resolve(strict=True)
        return self._call(capture, path, name or path.stem)

    def pairs(self) -> dict[str, Capture]:
        """List complete desktop pairs, indexed by their saved timbre name."""
        from ._engine import pairs

        return self._call(pairs)

    def render(
        self,
        midi,
        output,
        *,
        timbre: Timbre,
        behavior: Behavior,
        engine: Literal["spectral", "keys"] = "spectral",
        seed: int = 17,
    ) -> Path:
        """Render a MIDI file to a new WAV. Keys requires a paired local DDSP model."""
        from ._engine import render

        if not isinstance(timbre, Timbre) or not isinstance(behavior, Behavior):
            raise TypeError("Expected a Timbre and a Behavior")
        if timbre.library != self.library or behavior.library != self.library:
            raise ValueError("Both assets must belong to this library")
        if engine not in ("spectral", "keys"):
            raise ValueError("Unknown renderer")
        if engine == "keys" and not timbre.trained:
            raise ValueError("Keys requires a paired DDSP model")
        source = Path(midi).expanduser().resolve(strict=True)
        dest = Path(output).expanduser().absolute()
        if dest.suffix.lower() != ".wav":
            raise ValueError("Output must end in .wav")
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        return self._call(render, source, dest, timbre, behavior, engine, seed)
