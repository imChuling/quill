# Quill

Quill is a real-time MIDI instrument. It lets you play a new melody with the timbre of one recording and the phrasing of another.

[Listen](https://imchuling.github.io/project-quill.html) · [Watch the demo](https://youtu.be/AvYoA9-lOm8) · [Desktop guide](desktop/README.md) · [Research](docs/research.md)

## Run on macOS

Use an Apple silicon Mac with macOS 15 or later and Python 3.10. Run these commands from the repository root.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r desktop/packaging/runtime-lock.txt
python -m desktop
```

Start with **Synth Pad** and **Your keys**. Click the on-screen keyboard or play a MIDI controller. The public checkout includes the Instant spectral engine. The [DDSP instruments used in the study](docs/research.md) require separate models and gesture libraries.

## Try a swap

1. Record a few solo notes with the **Capture** seal or load a WAV through **Open Capture**. Choose **Save both**. Wait for the recording to appear under both **Timbre** and **Behavior**.
2. Repeat with a second solo recording. Choose the first timbre on the left and the second behavior on the right.
3. Play a phrase or choose **Open MIDI**. Switch only **Behavior** to compare gestures on the same instrument. Click **Swap** to reverse the two recordings’ roles.

Use **WAV** to save a new file for [Logic Pro or Ableton Live](desktop/README.md#logic-pro-and-ableton-live).

## How it works

Quill analyzes a single pitched melody to build two reusable assets without training.

- **Timbre** captures the attack, harmonic spectrum and residual noise.
- **Behavior** stores each note’s duration, surrounding gaps and relative changes in pitch, energy, brightness and noise.

The [live player](desktop/live_behavior.py) estimates duration from recent notes and extends the gesture as you hold a key. The [piano roll](desktop/README.md#recording-and-playback) can use written durations. Relative pitch curves let a gesture follow a new melody.

[Signal path](desktop/README.md#signal-path) · [Gesture format](docs/behavior_library_format.md) · [Tests](docs/research.md#software-tests)

<details>
<summary>Capture, inspect and swap in Python</summary>

Save the script in the repository root and run it in the desktop environment. Put the three input files in `quill-work/`, which Git ignores. Each render needs a new output filename.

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

Use `session.pairs()` to reopen saved pairs by name. Keep the main guard because the [Python API](quill/api.py) starts a local worker for the library and model cache.

</details>

## Citation

Chuling Li. *[Quill: Learning Timbre and Performance Behavior as Separate, Swappable Assets](https://ismir2026program.ismir.net/lbd_613.html#details).* ISMIR 2026 Late-Breaking Demo.

[Citation file](CITATION.cff) · [v1.0 source](https://github.com/imChuling/quill/tree/v1.0) · [CC BY-NC 4.0](LICENSE)
