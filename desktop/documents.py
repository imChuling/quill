"""Serialize file-open requests after the main page and its saved session are ready."""

import json
import queue
import threading
from pathlib import Path

from desktop.exchange import read_midi


class Documents:
    def __init__(self, api):
        self.api = api
        self.ready = threading.Event()
        self.queue = queue.Queue()
        self.lock = threading.Lock()
        self.pending = set()
        threading.Thread(target=self._run, daemon=True, name="document-open").start()

    def add(self, path):
        path = Path(path).expanduser().resolve()
        with self.lock:
            if path not in self.pending:
                self.pending.add(path)
                self.queue.put(path)

    def _call(self, fn, *args):
        params = ", ".join(json.dumps(a, allow_nan=False) for a in args)
        return self.api.main_window.evaluate_js(f"window.{fn}({params})")

    def _run(self):
        self.ready.wait()
        while True:
            path = self.queue.get()
            try:
                if not path.is_file():
                    raise ValueError(f"File not found: {path.name}")
                if path.suffix.lower() in {".mid", ".midi"}:
                    self._call("quillApplyMidi", read_midi(path), path.name)
                else:
                    self._call("quillToast", f"Capturing timbre from {path.name}…")
                    result = self.api.capture_path(str(path))
                    if not result.get("ok"):
                        raise ValueError(result.get("msg", "Capture failed"))
                    self._call("quillToast", f"Captured {path.name}")
            except Exception as exc:
                try:
                    self._call("quillToast", str(exc), "err")
                except Exception:
                    pass  # window closed
            finally:
                with self.lock:
                    self.pending.discard(path)
