# Quill for macOS

[Run from source](../README.md#run-on-macos) · [Recording](#recording-and-playback) · [Sound controls](#sound-controls) · [DAWs](#logic-pro-and-ableton-live) · [Build](#building-from-source)

## Playing a phrase

Use `python -m desktop "solo.mid"` to open a melody at launch. You can also start with the on-screen keyboard.

| Area | What to do |
|---|---|
| Left | Record a take, inspect the waveform and select a timbre |
| Center | Play or edit notes, adjust sound controls and switch between Solo and Poly |
| Right | Choose a behavior and adjust articulation, intensity, strum and slide |
| Status bar | Check MIDI input, Expressive keys, timbre readiness, output device and latency |
| Advanced | Choose a phrase renderer, compare four pairings or inspect model settings |

### Capture and swap

Press the seal to start recording and press again to stop. Allow microphone access when prompted. Each take can last up to 60 seconds. **Open Capture** lets you load a file, trim the recording and adjust octave, filtering and noise. **From a song** needs Demucs and its separation model, which the desktop environment omits.

Choose **Save both**. The timbre appears first. Wait for behavior extraction before closing Quill. If only the timbre remains, try several clear notes on one instrument. Rapid slides and repeated pulses can merge or split during analysis.

Choose **Timbre** and **Behavior** independently. **Match timbre** recalls the gestures from the same recording. **Swap** reverses two complete pairs and preserves the envelope. Hover over a saved timbre to rename or delete it. The × in the behavior list deletes a library.

Click the **Behavior** curves to cycle through up to 18 recorded notes. Pitch deviation in cents and relative energy share a time axis. Hover for the source note and scale. A dim label marks unreliable data. **Your keys** and models without recorded trajectories show a description.

### Choosing a sound

- **Instant** plays a spectral snapshot. **Your keys** uses key gestures for live playing, roll playback and WAV export.
- **DDSP** requires a trained timbre. With the optional violin, trumpet or glass model, **Amp envelope** offers a suggested release time.
- **Save both with DDSP** fine-tunes a local model copy. It needs a checkpoint, the corresponding gesture library and at least eight seconds of usable audio.

In the roll, click to add a note, drag to move it and right-click to set an articulation. Space starts or stops playback. During MIDI recording, Space ends the take.

## Recording and playback

**Snap recordings to 1/16** is off for new sessions. Existing sessions keep their recorded preference. Turn it on in Advanced to put the next take on the grid and play the quantized notes.

| To keep | Select | WAV | Save MIDI |
|---|---|---|---|
| The performance you played | **Original take** | Recorded sound, including live gestures and output level, without the metronome | Key timing, velocity, pitch wheel, CC1 and sustain on one channel |
| An edited score | **Play notes** | A new render with the current timbre and behavior | Written notes and velocities. Manual articulation labels stay in the session |

Recording starts with the first sounding note. Let the last note decay before stopping. **Volume** sets the level for new performances. **Monitor** changes only what you hear.

Click the take button to switch between the recording and the score. Editing notes, changing tempo or swapping sounds selects **Play notes**. You can return to the recording without losing edits. A new render can change phrasing and noise.

### Exporting audio

Check the mode above the roll after changing the pair. **Original take** keeps the recorded output level. **Play notes** renders the score independently of Monitor. With a loaded DDSP voice in Classic mode, changing a Legato label alone may have no audible effect.

Export between takes to leave more CPU time for playing. Wait for **Saved** before exporting again or closing the window. Quill rejects overlapping requests. Instant keeps the envelope and vibrato settings from the start of the render. Changes to shared brightness and articulation controls take effect after the render finishes.

### Saving a session

Quill saves the editable score after edits, when recording stops and on close. The session also remembers the Live timbre option, recording grid and model controls. Open a library in one Quill window at a time. Save MIDI and WAV copies before replacing a take. Keep the behavior library separately.

If Quill cannot read the session or encounters an unsupported version, it pauses autosave. Export your work before closing. Reopen a newer session in the version that saved it. If the JSON cannot be parsed, Quill keeps a recovery copy next to the original. A readable file can still contain invalid notes, which Quill skips. Back up an old library before opening it.

The app saves local recordings under `performances/` next to `session.json`. Each uncompressed mono minute takes about 10 MB at 44.1 kHz. The current session can reopen its linked original. Older files remain on disk. Takes longer than five minutes, or without usable audio, fall back to the editable notes.

## Sound controls

Use the same knobs and sliders for both engines. Switching engines keeps their filter and envelope settings separate.

### DDSP

- The center of Brightness, Air / Noise, Pick, Depth, Rate and Slide preserves the source. Double-click a dial or press Enter to reset it. New notes use the new settings. A held note keeps its decoder settings through its sustain.
- **Brightness** applies a 1.6 kHz shelf. **Air / Noise** changes the gain of the model's noise branch by up to 9 dB. **Pick** shapes the first 65 ms of the decoded attack. Clean, Balanced and Original remain in Advanced on compatible models.
- **Depth** scales measured vibrato. Above 1× it can add manual vibrato on straight sustained notes. **Rate** scales the cycle speed (0.71–1.41×). It has no effect on a straight note without vibrato. **Slide** changes glide duration on connected notes. Above 1× it can also introduce a glide between unbent connected pitches. These are playback edits. The captured behavior stays intact.
- **Intensity** controls the selected behavior, or velocity contrast with Your keys. **Strum** preserves existing timing at Source. Turn it up to space later notes in a recognized cluster, or right-click adjacent chord notes and mark each Strum. Use Keys + roll for chords. The live player can only stagger notes after recognizing a cluster.
- **A** softens detached attacks. **D** sets the time to reach the **S** level. Lower S below 0 dB to hear D. **R** retains 10–100% of the natural tail after key or pedal release. Reset restores the DDSP inserts and envelope. It leaves behavior intensity, monitor and master gain alone.
- **Keys + roll** uses the keyboard player for notes and WAV. **Keys only** keeps the separate phrase renderer. Both use the DDSP dials. The keyboard envelope applies only to keys in phrase modes. **Original take** plays and exports the recorded performance. Choose **Play notes** to hear edits. Re-rendering can change articulation choices and noise.

### Instant

| Control | What changes |
|---|---|
| Pick | The first 65 ms, even without a residual. The original gain is at 0.62. Slides and legato keep the current attack |
| Rate and Depth | With **Your keys**, Rate sets the oscillator frequency. With a behavior, both controls scale the recorded movement. Some captures run out of vibrato during a long hold |
| Strum | At the original setting, grouped notes keep their written timing. With **Your keys**, a quick release leaves a delayed note about 45 ms to sound |
| Envelope | Choose **Your keys** for manual ADSR. A selected behavior can supply the attack and sustain |

For a roll marked **Written gestures**, select **Use behavior** to render with the selected library in Classic mode.

### Following a recording

With **Follow take**, Studio checks the first unconnected vibrato note of a captured phrase for a sustained pitch offset between two in-tune points. Studio identifies the offset on the original capture, before Intensity and pitch limiting. It corrects only the offset present on the played key and uses complete vibrato cycles for the DDSP hold when available. Without an aligned source curve, Studio skips this correction. The source recording stays intact. An intentional held inflection can also fit this pattern. Switch off Follow take to use context-based selection.

The built-in DDSP stage applies the Studio controls. A replacement stage must implement its own inserts. If you release a short strummed chord early, pending notes still get 45 ms to sound.

### Reading the meters

Click **Scope** in Master to inspect the spectrum, envelope and pitch. Before playback it shows available reference data from the timbre and behavior. With Your keys, the roll supplies pitch and velocity.

As you play, the plots switch to the measured spectrum, RMS envelope and estimated pitch. Each time trace spans up to two seconds. Pitch gaps indicate uncertain estimates. Chords can give ambiguous readings. The last plots stay visible after release. Change the pair or click another Behavior example to return to the reference.

**Master** shows sample peak and RMS in dBFS after Monitor. Keys and buffered playback run on separate streams. If they overlap, the display follows the stream with the higher peak. The readings use the first channel and exclude the system volume and other apps. Analysis runs outside the sound callback and does not enter recordings or exports.

### Trained key timing

After playing a trained timbre, open the device settings with the button at the top right and read **Engine**, or hover over the latency readout. The last 128 keys supply two 95th percentiles. **Attack** measures processing through queue insertion. **Sustain wait** measures the time from insertion to the first extended buffer, for notes where it arrived. Neither includes the full MIDI and audio device path.

**Sustains ready** shows how many of those keys have received a first extended buffer. A short note may end before it arrives. If the count stays low during held notes, check **Short buffers** even when the margin looks healthy. Wait and margin exclude missing buffers.

**Min. margin** subtracts that wait from the initial buffer duration at normal pitch. A negative value warns of a possible repeat. Unfinished buffers do not enter this calculation. **Short buffers** counts mixer segments at risk over the session, including repeats within a single note.

## Logic Pro and Ableton Live

1. Put the melody on a single MIDI track before exporting. Notes on other tracks may be omitted. Quill shortens overlaps and keeps the highest note at simultaneous starts.
2. Choose **Open MIDI** in Quill, select the timbre and behavior, then **WAV**.
3. Place the WAV on a new track at the MIDI region’s start. Check the opening rest and final release.

**Save MIDI** writes a single tempo. Keep the original MIDI file if your project has tempo changes.

To capture audio, open a solo bounce in Quill. The installed app also accepts files from Finder or an external editor command. Export to a new WAV and import it manually.

## Signal path

Start at [the desktop entry point](__main__.py). The [main page](../ui/web/quill.dc.html) and [Capture window](../ui/web/capture.html) call the [pywebview API](../ui/app_web.py), which coordinates windows and delegates playback to [QuillBridge](../ui/bridge.py).

| Task | Code |
|---|---|
| Save both assets | [Capture](capture_pairs.py) saves the snapshot, extracts gestures in the background and verifies the link to the library |
| Play live | [Behavior selection](live_behavior.py) prepares controls outside the [audio callback](../runtime/engine.py). [Trained keys](trained_keys.py) use a separate [per-note pipeline](key_pipeline.py) |
| Recall a take | [Session storage](../ui/bridge_session.py) preserves the score and settings. [Performance storage](../ui/performance_take.py) keeps recorded audio and MIDI controls |
| Render the score | The [roll](../ui/web/pianoroll.js) selects a route. The [render bridge](../ui/bridge_neural.py) handles trained voices and Instant with a recorded behavior |
| Exchange files | [Document handling](documents.py) queues files until startup completes. [Export](exchange.py) writes to a new path |

The [FastAPI service](../ui/render_service.py) can render takes separately. The desktop app runs locally without starting this service.

The file workflow draws on [HARP’s application entry point](https://github.com/TEAMuP-dev/HARP/blob/483041c1bfc582754767de13a415b7d9978fdf70/src/Main.cpp) and [media handling](https://github.com/TEAMuP-dev/HARP/blob/483041c1bfc582754767de13a415b7d9978fdf70/src/media/MediaDisplayComponent.cpp).

## Installation and files

For a local build, run `shasum -a 256 -c SHA256SUMS` in the build folder. Open the DMG and drag Quill to Applications. Python is bundled. Ad hoc builds lack Apple notarization and macOS may block them.

| Location | Installed app | Source checkout |
|---|---|---|
| Session and captures | `~/Library/Application Support/Quill/` | `assets/` |
| Optional model pairs | `~/Library/Application Support/Quill/research/` | `checkpoints/` |

## Building from source

Install Xcode Command Line Tools and activate the desktop environment. Point `QUILL_CPYTHON` to a relocatable ARM64 build of CPython 3.10.20 (python-build-standalone `20260510`, setuptools 82.0.1).

```bash
export ENGINE_PYTHON="$VIRTUAL_ENV/bin/python"
export QUILL_CPYTHON="$HOME/.local/share/uv/python/cpython-3.10.20-macos-aarch64-none"
bash desktop/packaging/build_macos.sh
```

Builds go to `dist/` unless you set `QUILL_DIST_DIR`. To test the bundled interpreter, set `BUILD` to the printed output directory.

```bash
"$BUILD/Quill.app/Contents/Resources/python/bin/python3.10" -IB tests/desktop_bundle_smoke.py
```
