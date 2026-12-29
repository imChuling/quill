# Quill

Quill is a real-time synthesizer that turns a solo recording into two reusable assets. **Timbre** captures the sound of the instrument. **Behavior** captures how the notes are played. Combine the timbre of one recording with the gestures of another, then play a new melody over MIDI.

[Listen to examples](https://imchuling.github.io/project-quill.html) · [Desktop guide](desktop/README.md) · [Research and reproduction](docs/research.md) · [ISMIR paper](https://ismir2026program.ismir.net/lbd_613.html#details)

![Quill Studio with trumpet timbre, violin behavior and a nine-note phrase in the piano roll](docs/images/quill-studio.jpg)

*Studio 1.1.5 with a local DDSP model and gesture library. The public version starts with Synth Pad and Your keys.*

## Run on macOS

Use an Apple silicon Mac with macOS 15 or later and Python 3.10. Open Terminal in the cloned repository or the extracted source folder.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r desktop/packaging/runtime-lock.txt
python -m desktop
```

Click the on-screen keyboard or play a MIDI controller. The **Instant** engine can capture and play your own instruments without training. The source package omits the [trained DDSP models](checkpoints/MODEL_CARDS.md) and study recordings.

## Try a swap

1. **Capture two takes.** Record a few clear solo notes with the Capture button or import a WAV through **Open Capture**. Choose **Save both** and wait for the name to appear under both **Timbre** and **Behavior**. Repeat with a second recording.
2. **Listen to one change.** Choose the first recording in both columns. Open a melody with **Open MIDI** and play it. Change only **Behavior** to the second recording. Listen for changes in the attack, the pitch of a held note and the way notes join.
3. **Reverse the pairing.** Click **Swap** to hear the second instrument play with the first recording’s gestures. Choose **WAV** to export the result for [Logic Pro or Ableton Live](desktop/README.md#logic-pro-and-ableton-live).

## How it works

The spectral snapshot stores the attack, harmonics and residual noise. In parallel, [pYIN pitch tracking](tools/extract_style.py) and [note segmentation](desktop/capture_behavior.py) recover the timing and relative pitch, energy, brightness and noise of each note.

Quill adapts these [trajectories](docs/behavior_library_format.md) to the new notes. A pitch bend stored in cents can follow a different melody. The [live player](desktop/live_behavior.py) estimates note duration as you play. The [piano roll](desktop/README.md#recording-and-playback) can use the written duration.

[Signal path](desktop/README.md#signal-path) · [Tests](docs/research.md#software-tests)

<details>
<summary>Python example</summary>

Save this script in the repository root. Put two monophonic WAVs and a MIDI file in `quill-work/` and run the script in the desktop environment. Use a fresh output path for each render.

```python
from quill import ResearchSession


def main():
    with ResearchSession("quill-work/library") as session:
        violin = session.capture("quill-work/violin.wav")
        trumpet = session.capture("quill-work/trumpet.wav")
        notes = trumpet.behavior.read()
        print(notes.channels, notes.trajectories.shape)
        session.render(
            "quill-work/melody.mid", "quill-work/swap.wav",
            timbre=violin.timbre, behavior=trumpet.behavior,
        )


if __name__ == "__main__":
    main()
```

The [Python API](quill/api.py) starts a local worker, so keep the main guard. Use `session.pairs()` to reopen saved pairs by name.

</details>

## Citation

Chuling Li. *[Quill: Learning Timbre and Performance Behavior as Separate, Swappable Assets](https://ismir2026program.ismir.net/lbd_613.html#details).* ISMIR 2026 Late-Breaking Demo.

[Citation file](CITATION.cff) · [Study source](https://github.com/imChuling/quill/tree/f865b7ecc5f220fb2b1d7fb78c35bb790e6e0c3c) · [CC BY-NC 4.0](LICENSE)
