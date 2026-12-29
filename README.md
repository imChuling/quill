# Quill

Quill is a real-time synthesizer that turns a solo recording into two reusable assets. **Timbre** captures the sound of the instrument. **Behavior** captures how the notes are played. Combine the timbre of one recording with the gestures of another, then play a new melody over MIDI.

[Listen to examples](https://imchuling.github.io/project-quill.html) · [Desktop guide](desktop/README.md) · [Research and reproduction](docs/research.md) · [ISMIR paper](https://ismir2026program.ismir.net/lbd_613.html#details)

In the listening grid, stay on the **Glass** row. Compare the **Glass** and **Violin** columns. Listen for vibrato on the long note and follow the pitch curve.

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

Click the on-screen keyboard or play a MIDI controller. **Instant** lets you capture and play your own sounds without training. The source package omits the [trained DDSP models](checkpoints/MODEL_CARDS.md) and study recordings.

## Try a swap

1. **Capture two takes.** Press the **Capture** seal to start and stop recording a short solo phrase, or import a WAV via **Open Capture** → **Open a file**. Name the take and click **Save both**. Wait for it to appear under both **Timbre** and **Behavior**. Repeat with a second recording.
2. **Change only the behavior.** Select the first take in both columns. Draw a few notes in the piano roll or choose **Open MIDI**. If the roll shows **Written gestures**, click **Use behavior**. Press **Play**. Switch **Behavior** to the second take and play again. Listen to the attacks and the way notes join.
3. **Reverse the pairing.** Click **Swap**, then **Play** to hear the second instrument with the first take’s gestures. Choose **WAV** to export the result for [Logic Pro or Ableton Live](desktop/README.md#logic-pro-and-ableton-live).

## How it works

**Capture.** A spectral snapshot stores the attack, harmonics and residual noise. In parallel, [pYIN](tools/extract_style.py) tracks fundamental frequency and Quill [divides the recording into notes](desktop/capture_behavior.py).

**Behavior.** Quill samples [four curves](docs/behavior_library_format.md) at 48 points per note. They describe pitch, energy, brightness and noisiness relative to each note’s median. Storing pitch deviations in cents lets the same vibrato follow a new melody.

**Retrieval.** The [live player](desktop/live_behavior.py) can match a new MIDI note to a recorded gesture. It considers articulation, pitch, estimated duration and how the note connects to the previous one.

**Performance.** You decide when to release a key. The [piano roll](desktop/README.md#recording-and-playback) can use the written duration. Instant plays the spectral snapshot. The [DDSP models used in the study](docs/research.md) share a pitch and loudness interface.

[Signal path](desktop/README.md#signal-path) · [Tests](docs/research.md#software-tests)

## Compare two performances in Python

Keep the glass timbre and MIDI fixed. In `A.wav`, the glass keeps its own gestures. In `B.wav`, it takes on the violin’s gestures.

Put two solo recordings (`glass.wav` and `violin.wav`) and `melody.mid` in `quill-work/`. Save the script in the repository root and run it in the desktop environment.

```python
from quill import ResearchSession

if __name__ == "__main__":
    with ResearchSession("quill-work/library") as session:
        glass = session.capture("quill-work/glass.wav")
        violin = session.capture("quill-work/violin.wav")

        for name, behavior in [("A", glass.behavior), ("B", violin.behavior)]:
            session.render(
                "quill-work/melody.mid", f"quill-work/{name}.wav",
                timbre=glass.timbre, behavior=behavior,
            )
```

The [Python API](quill/api.py) starts a local worker, so keep the `__main__` guard. To render again, reopen saved pairs with `session.pairs()` and choose new output paths.

## Citation

Chuling Li. *[Quill: Learning Timbre and Performance Behavior as Separate, Swappable Assets](https://ismir2026program.ismir.net/lbd_613.html#details).* ISMIR 2026 Late-Breaking Demo.

[Citation file](CITATION.cff) · [Study source](https://github.com/imChuling/quill/tree/f865b7ecc5f220fb2b1d7fb78c35bb790e6e0c3c) · [CC BY-NC 4.0](LICENSE)
