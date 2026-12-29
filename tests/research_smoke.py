"""Exercise the research API in the locked macOS desktop environment."""

import argparse
import shutil
import tempfile
from pathlib import Path

import mido
import numpy as np
import soundfile as sf

from quill import ResearchSession


def make_midi(path):
    song = mido.MidiFile()
    track = song.add_track()
    for key in (67, 63, 65, 69):
        track.append(mido.Message("note_on", note=key, velocity=96, time=48))
        track.append(mido.Message("note_off", note=key, time=350))
    song.save(path)


def main(root):
    midi = root / "phrase.mid"
    make_midi(midi)
    original = midi.read_bytes()
    t = np.arange(22050) / 44100
    with ResearchSession(root / "library") as session:
        saved = []
        for name, depth in (("Solo", 0), ("Motion", 0.018)):
            phase = 2 * np.pi * (t + depth * np.sin(10 * np.pi * t) / (10 * np.pi))
            notes = [np.sin(key * phase) * np.hanning(len(t)) for key in (220, 330, 294, 262)]
            source = root / f"{name}.wav"
            sf.write(source, np.concatenate(notes) * 0.4, 44100)
            before = source.read_bytes()
            saved.append(session.capture(source))
            assert before == source.read_bytes()
        a, b = saved
        gestures = a.behavior.read()
        assert gestures.channels == ("pitch", "energy", "brightness", "noise")
        assert gestures.trajectories.shape == (len(gestures.features), 4, 48)
        assert gestures.confidence.shape == (len(gestures.features), 4)
        assert session.pairs() == {"Solo": a, "Motion": b}
        for i, (tone, motion) in enumerate(((a, b), (b, a))):
            output = session.render(
                midi, root / f"{i}.wav", timbre=tone.timbre, behavior=motion.behavior
            )
            audio, sr = sf.read(output)
            assert sr == 44100 and np.isfinite(audio).all() and np.std(audio) > 0.0001
            print(tone.timbre.name, motion.behavior.name, sr, len(audio))
            before = output.read_bytes()
            try:
                session.render(midi, output, timbre=tone.timbre, behavior=motion.behavior)
            except FileExistsError:
                pass
            else:
                raise AssertionError("existing destination accepted")
            assert output.read_bytes() == before
        assert original == midi.read_bytes()
    with ResearchSession(root / "library") as reopened:
        assert reopened.pairs() == {"Solo": a, "Motion": b}
        (root / "library/user_styles/Motion.npz").unlink()
        try:
            reopened.render(midi, root / "missing.wav", timbre=a.timbre, behavior=b.behavior)
        except ValueError as exc:
            assert "missing" in str(exc)
        else:
            raise AssertionError("stale behavior accepted")
        assert not (root / "missing.wav").exists()


def compare_keys(root, portfolio, reference):
    """Compare the desktop WAV export at its stored PCM precision."""
    folder = root / "library"
    shutil.copytree(portfolio / "Studio/library", folder)
    names = ("Bow92", "Wind92", "Glass92")
    with ResearchSession(folder) as session:
        pairs = session.pairs()
        for target in names:
            for source in names:
                case = f"Cove-{target}-{source}"
                output = session.render(
                    portfolio / "Website/audio/Cove.mid",
                    root / f"{case}.wav",
                    timbre=pairs[target].timbre,
                    behavior=pairs[source].behavior,
                    engine="keys",
                )
                with np.load(reference / f"{case}.npz", allow_pickle=False) as old:
                    expected = root / "expected.wav"
                    sf.write(expected, old["audio"], int(old["sample_rate"]))
                    assert output.read_bytes() == expected.read_bytes(), case
                print(case, "matches original WAV")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--portfolio", type=Path)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Assertions required")
    if bool(args.portfolio) != bool(args.reference):
        parser.error("Supply both --portfolio and --reference")
    with tempfile.TemporaryDirectory() as directory:
        if args.portfolio:
            compare_keys(Path(directory), args.portfolio, args.reference)
        else:
            main(Path(directory))
