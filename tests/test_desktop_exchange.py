import hashlib
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mido

from desktop.documents import Documents
from desktop.exchange import export_new, read_midi


def test_import_preserves_leading_rest_and_tempo_changes(tmp_path):
    path = tmp_path / "带空格 melody.mid"
    midi = mido.MidiFile(ticks_per_beat=480)
    track = midi.add_track()
    track.extend(
        [
            mido.Message("note_on", note=60, velocity=70, time=480),
            mido.Message("note_off", note=60, time=480),
            mido.MetaMessage("set_tempo", tempo=1000000),
            mido.Message("note_on", note=64, velocity=80, time=480),
            mido.Message("note_off", note=64, time=480),
        ]
    )
    midi.save(path)
    before = hashlib.sha256(path.read_bytes()).digest()
    notes = read_midi(path)["notes"]
    assert [n["vel"] for n in notes] == [70, 80]
    assert [(n["start"], n["len"]) for n in notes] == [(0.5, 0.5), (2.0, 1.0)]
    assert hashlib.sha256(path.read_bytes()).digest() == before


class Renderer:
    def export_take(self, notes, bpm, fmt, path, options):
        Path(path).write_bytes(b"completed")
        return {"ok": True}


def test_concurrent_exports_create_only_one_take(tmp_path):
    path = tmp_path / "clip.wav"
    with ThreadPoolExecutor(2) as pool:
        results = list(
            pool.map(lambda _: export_new(Renderer(), [], 100, "wav", path, None), range(2))
        )
    assert sorted(r["ok"] for r in results) == [False, True]
    assert path.read_bytes() == b"completed"
    alias = tmp_path / "linked.wav"
    alias.symlink_to(path)
    assert not export_new(Renderer(), [], 100, "wav", alias, None)["ok"]
    assert alias.is_symlink()


def test_failed_render_does_not_publish(tmp_path):
    class Failed(Renderer):
        def export_take(self, *args):
            super().export_take(*args)
            return {"ok": False, "msg": "interrupted"}

    assert not export_new(Failed(), [], 100, "wav", tmp_path / "clip", None)["ok"]
    assert not list(tmp_path.iterdir())


def test_cold_and_running_document_delivery(tmp_path):
    paths = [tmp_path / name for name in ("录音 1.wav", "录音 2.wav")]
    for p in paths:
        p.touch()
    writes = []
    done = threading.Event()

    class Api:
        def capture_path(self, path):
            writes.append(path)
            done.set()
            return {"ok": True}

    documents = Documents(Api())
    documents._call = lambda *args: None
    documents.add(paths[0])
    documents.add(paths[0])
    assert not writes
    documents.ready.set()
    assert done.wait(2)
    done.clear()
    documents.add(paths[1])
    assert done.wait(2)
    assert writes == list(map(str, paths))
