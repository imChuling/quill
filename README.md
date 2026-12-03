# Quill

Quill learns how an instrument sounds and how it is played as two separate assets, so you
can mix them: play a wine glass with a violinist's vibrato, or a trumpet with a guitarist's
slides.

[![Demo](https://img.shields.io/badge/Demo-YouTube-daa520?style=flat&labelColor=100d08)](https://youtu.be/AvYoA9-lOm8)
[![ISMIR 2026](https://img.shields.io/badge/ISMIR_2026-Late--Breaking_Demo-daa520?style=flat&labelColor=241f14)](https://ismir2026program.ismir.net/lbd_613.html#details)
[![License](https://img.shields.io/badge/License-CC_BY--NC_4.0-c5962b?style=flat&labelColor=100d08)](https://creativecommons.org/licenses/by-nc/4.0/)
[![Platform](https://img.shields.io/badge/Desktop_app-macOS_tested-6fae7a?style=flat&labelColor=100d08)](#platform-support)

> [!IMPORTANT]
> **I build and test the desktop app on macOS, and that is the stable version.**
> **I have never run it on Windows.** I have not run the app on Linux either; only the tests
> for the core algorithms run there (Ubuntu, in CI). More in [Platform support](#platform-support).

## Overview

A recording keeps an instrument's sound and one performance together. A sampler replays
that recording. Timbre transfer follows a live performance, so the expression stays tied to
that take. MIDI-DDSP generates expression inside a model, for the instruments it was trained
on. None of these stores a way of playing as something a new melody can reuse with a
different sound.

Quill does. From a pitched, monophonic recording it builds two things:

- a **timbre** you can play from a MIDI keyboard, and
- a **behavior library** that records how each note in the recording was shaped: its
  vibrato, its slides, its swell.

When you play or write a new melody, each note borrows the pitch and loudness curves of a
similar recorded note, and those curves drive whichever timbre you choose. Changing the
pairing retrains nothing.

This repository holds the code and the listening-study data for the ISMIR 2026
Late-Breaking Demo paper.

## Architecture

Quill has three layers. Live playing and offline rendering share one code path.

```
L2  Neural timbre   DDSP harmonic-plus-noise models, one per instrument (offline rendering)
L1  Behavior        note segmentation, articulation labels, behavior libraries, retrieval,
                    MIDI gesture interpreter
L0  Spectral core   harmonic + noise analysis, additive resynthesis, real-time MIDI engine
```

Both timbre backends take the same two control signals: **f0 and loudness**. The behavior
library supplies exactly these. That shared interface is why a library can drive any of the
timbres without a learned adapter. The audio callback depends only on `numpy` and `numba`;
`torch` and `librosa` stay outside it.

```
analysis/   capture: f0, harmonics, residual, snapshot, segmentation, articulation
synth/      numpy/numba engine: oscillator, voice, instrument, noise, render
runtime/    block engine, gesture interpreter, MIDI input
neural/     DDSP timbre model and training, behavior retrieval, rendering
ui/         desktop app (pywebview), HTTP render service
eval/       evaluation helpers and the listening-study data
tools/      extraction, evaluation and reproduction scripts
tests/      pytest suite
docs/       behavior library and .tplib format specs, third-party licenses
```

## Pipeline

**1. Capture a timbre.** PESTO estimates f0, with pYIN as a fallback. On a short-time
Fourier transform, parabolic interpolation of the log-magnitude peaks measures up to 60
harmonics per frame. The harmonics are subtracted from the magnitude spectrum, keeping the
original phase, and what remains is stored as a 40-band noise envelope and a short attack.
To play a new pitch, the synthesizer resamples the spectral envelope at the new harmonic
frequencies, so the formants stay in place.

**2. Describe how each note was played.** For a multi-note recording, pYIN gives an f0
curve. Note boundaries are the union of detected onsets and steps in the median-filtered
f0; the steps catch legato notes that have no new attack. Rules on each note's pitch contour
assign one of three labels: under 30 cents of range is *plain*, a mostly one-way drift of
more than 60 cents is a *slide*, and four or more direction changes make a *vibrato*. Each
note is stored as four 48-point curves (pitch deviation, energy, brightness, noisiness) and
six context features (pitch, duration, gap before, gap after, phrase start, phrase end).
See [`docs/behavior_library_format.md`](docs/behavior_library_format.md).

**3. Retrieve behavior for a new score.** For each note, candidates are limited to the same
label, then ranked by Euclidean distance over the standardized context features. The app
can also add a small cost for pitch and energy jumps at note boundaries, and a bonus for
taking the note that followed the previous choice in its source phrase.

**4. Adapt and render.** The chosen curves are interpolated to the note's length at 250
frames per second. A few rules keep the result usable: plain notes get a 3 Hz low-pass to
remove leftover vibrato, vibrato notes lose drift below 2 Hz, and slides take their interval
from the score. When a note is much longer or shorter than its source, whole vibrato cycles
are added or removed so the recorded rate is kept. Pitch deviation becomes f0, and energy
shapes a phrase-level loudness envelope. Notes join with a 20 ms loudness crossfade.

**5. Make sound.** For live playing, the spectral engine renders a 256-sample block for 16
voices in a median of 2.65 ms (p95 3.1 ms) against a 5.8 ms budget on an Apple M2. For
rendered audio, a DDSP model (an MLP and GRU decoder, 494,718 parameters) turns f0 and
loudness into 60 harmonic and 65 noise-band amplitudes at 16 kHz, trained with a
multi-scale spectral loss.

When you play live, a gesture interpreter turns overlapping keys into legato or slides,
fast note clusters into strums, and the mod wheel into vibrato depth. In behavior mode,
each key press retrieves a trajectory using a running estimate of how long you hold notes.

## Results

All from the paper. Listening data and analysis are in [`eval/listening/`](eval/listening/).

| Question | Result |
|---|---|
| Does behavior follow its source and timbre its own? | 12/12 source-attribution checks across violin, trumpet and guitar |
| Do listeners hear retrieved behavior as human-like? | 19/19 preferred it over a flat control |
| Do articulation labels add expression? | 18/19 preferred labeled over all-plain renders |
| Can listeners tell whose playing it is on another instrument? | 109/114 cross-instrument ABX responses correct |
| Does the label alone change the vibrato? | Paired median vibrato-band ratio 7.0 in the control signal, 4.7 after synthesis (n=29) |
| Can both assets come from a small recording? | Glass: held-out spectral loss 7.1, against 12.1 to 13.2 through the violin and trumpet models |

## Quickstart

```bash
conda create -n quill python=3.10 && conda activate quill
pip install -r requirements.txt
python ui/app_web.py
```

In the app, **PRESS TO CAPTURE** a sound, play the keyboard and record into the piano roll.
**SAVE** stores the tone and, if the take has at least two notes, a behavior library that
any other sound can then play with. Capture, live
playing and behavior extraction need no checkpoints. The neural timbres and **BAKE DDSP**
(which fine-tunes a neural timbre from a take of 8 s or more) need trained DDSP models in
`checkpoints/`, which you have to train yourself (see [Reproduce the paper](#reproduce-the-paper)). Class-compliant MIDI keyboards work out of
the box.

### Platform support

| | Desktop app | Core tests |
|---|---|---|
| **macOS** (M2, macOS 15) | **tested, stable** | pass |
| **Windows** | **never run** | never run |
| **Linux** | never run | run on Ubuntu in CI |

Nothing in the code is tied to macOS except the Dock icon, which other systems skip, so it may
well work elsewhere. I just have not tried. The CI has no sound card and no window, so it tests
capture, the synthesis engine, retrieval and DDSP rendering, and not the app.

If you try it on Windows or Linux, these are the things I would check first:

- **Window.** pywebview needs Edge WebView2 on Windows and a GTK or Qt web view on Linux. The
  page was only ever laid out in WebKit on macOS.
- **Audio latency.** The engine renders 256-sample blocks. On Windows the default audio driver
  adds far more delay than that; pick a WASAPI or ASIO device in the settings panel.
- **MIDI.** python-rtmidi needs ALSA or JACK on Linux.
- **Training speed.** DDSP training and BAKE DDSP use the Apple GPU when there is one and the
  CPU otherwise. There is no CUDA branch for training yet, so baking is slow on other machines.
- **Note transcription.** basic-pitch uses its Core ML backend on macOS and needs one of its
  other backends elsewhere.

The HTTP render service (`ui/render_service.py`) opens no window and plays no real-time audio,
so it is the part most likely to run unchanged on another system.

### What the desktop app does differently from the paper

The evaluation scripts and the HTTP render service render as the paper describes. The desktop
app adds the rules below. Each is a named constant or method in the code, and none of them
changes a number in the paper.

| In the app | Why | Where |
|---|---|---|
| An unmarked note may be played with vibrato when the library's nearest note has clear vibrato; a note marked *Straight* never is | the paper low-passes every plain note at 3 Hz, so a violin library and a trumpet library play unmarked notes almost alike | `ConditionedNN.enable_auto_vibrato` |
| Vibrato-labeled library notes that do not vibrate are left out of vibrato retrieval | 13% of the URMP violin's labeled notes of 0.5 s or more barely oscillate | `ConditionedNN.drop_weak_vibrato` |
| Where real vibrato is rare in a library, a vibrato label is decided like an unmarked note | 4% of the URMP trumpet's labeled notes vibrate; the rest wobble without a rate | `ConditionedNN.vibrato_rare` |
| The glass library never plays vibrato, and its phrases start over about 100 ms | its labeled notes are the beating of two vibration modes 2 to 7 Hz apart; recorded glass notes rise in 45 to 200 ms | `UI_FIXED_PITCH_BEHAVIORS`, `UI_BEHAVIOR_ATTACK_S` |
| The DDSP noise branch is removed below the played pitch | every trained noise branch puts most of its energy at 0 to 120 Hz, a rumble under the note | `UI_NOISE_LOWCUT` |
| Only harmonics the model was trained on are sounded | a harmonic number that was above Nyquist for every training note is untrained; below the trained range it is heard, e.g. the glass model under C4 has as much energy at 6 to 7 kHz as in its fundamental | `UI_TIMBRE_F0_FLOOR` |
| A note is centered on the score pitch by its held part, not its mean | with the mean, a source note with an attack scoop or a tracking jump sits up to 50 cents off for its whole length (7 of 216 test notes with the guitar library) | `sustain_anchor` |
| A phrase ends with a 0.15 s release | the control stream otherwise stops while the note is still at about -16 dB | `UI_RELEASE_S` |
| The keys play a neural timbre through a stand-in sampled from its model at every whole tone from C2 to C7 | a DDSP model has no real-time voice; one analyzed note does not hold the spectrum of the other pitches | `load_timbre_proxy` |
| Violin and trumpet use app-only checkpoints when the files exist | brighter timbres distilled from MIDI-DDSP; see the model cards | `UI_TIMBRE_CKPT` |

## Checkpoints

No trained models or behavior libraries are published, and no audio from the source
datasets is included in this repository:

| Assets | Source | Why not published |
|---|---|---|
| violin and trumpet models and libraries | URMP | URMP has no redistribution terms |
| glass model and library | decent\|SAMPLES Wine Glasses, a free sample library | its license does not clearly allow training on the samples or sharing what is trained on them |
| guitar model and library | GuitarSet (CC BY 4.0) | the guitar model does not sound good enough to release |

[`checkpoints/MODEL_CARDS.md`](checkpoints/MODEL_CARDS.md) describes every file the paper
used, with its hash. [`docs/third_party_licenses.md`](docs/third_party_licenses.md) lists
the license of every dependency, pretrained model and dataset. To rebuild the files, follow
the next section.

## Reproduce the paper

The paper reports three groups of numbers. Each has one script.

| Paper result | Script | Needs |
|---|---|---|
| Listening study: M1 to M6 and the ABX trials | `eval/listening/analyze_study_v2.py` | nothing; the anonymous responses are in the repository |
| 12/12 source attribution, paired counterfactual, glass 2×2 | `tools/reproduce_lbd.py` | all four timbre models and four behavior libraries |
| Glass reconstruction: 7.1 against 12.1 to 13.2, and 8.9 | `tools/eval_timbre_cv.py` | the glass recordings, and the violin and trumpet models |

### Without any data

```bash
python eval/listening/analyze_study_v2.py     # recomputes every listening-study number
python tools/reproduce_lbd.py --check-only    # checks the stored results; hashes any checkpoint present
```

### Full rebuild

**1. Environment.**

```bash
conda create -n quill python=3.10 && conda activate quill
pip install -r requirements.txt               # requirements-lock.txt pins a full development environment
export QUILL_DATASETS=/path/to/datasets
```

**2. Source data.** Download each set yourself and accept its terms.

| Data | Where to get it | Where Quill looks |
|---|---|---|
| URMP | register on the URMP dataset page (Li et al., 2019) | `$QUILL_DATASETS/URMP/`, with the separated stems `AuSep_*.wav` and their `Notes_*.txt` |
| GuitarSet | annotations through `mirdata`; mono microphone audio from the GuitarSet Zenodo record | `$QUILL_DATASETS/mirdata_guitarset/` and `$QUILL_DATASETS/GuitarSet_mic/<track>_mic.wav` |
| Wine glasses | decent\|SAMPLES Wine Glasses, a free download from decent\|SAMPLES | `assets/glass/timbre_train/`, the 13 files below |

The glass set uses these files from the sample library: `Amaltheus Cellars Glass Note 1-4.wav`,
`Auburn Road Wine Glass Note 1-4.wav`, `C#6-073-01` to `-04.wav`, and `Fishbowl-1.wav`.

**3. Behavior libraries.**

```bash
python tools/extract_trajectories_urmp.py --inst vn  --urmp $QUILL_DATASETS/URMP -o checkpoints/urmp_vn_trajectories.npz
python tools/extract_trajectories_urmp.py --inst tpt --urmp $QUILL_DATASETS/URMP -o checkpoints/urmp_tpt_trajectories.npz
python tools/extract_guitarset_trajectories.py   # writes $QUILL_DATASETS/guitarset_trajectories.npz
cp $QUILL_DATASETS/guitarset_trajectories.npz checkpoints/
python tools/build_glass_assets.py               # writes checkpoints/glass_style.npz
python tools/upgrade_library_format.py           # adds the format metadata; skips files that have it
```

Library extraction is deterministic. `tests/test_urmp_extraction_rules.py` checks that the
extraction rules reproduce every label and context feature of the paper's URMP libraries.

**4. Timbre models.** Each command writes `<out>/ddsp_<name>.pt` and keeps the weights
with the best validation loss.

```bash
python -W ignore -m neural.train_ddsp --glob "<violin clips>/*.wav"  --name urmp_vn_12k  --steps 12000 --out checkpoints
python -W ignore -m neural.train_ddsp --glob "<trumpet clips>/*.wav" --name urmp_tpt_12k --steps 12000 --out checkpoints
python -W ignore -m neural.train_ddsp --glob "<guitar clips>/*.wav"  --name guitarset    --steps 12000 --out checkpoints
python -W ignore -m neural.train_ddsp --glob "assets/glass/timbre_train/*.wav" --name glass --steps 6000 --out checkpoints
```

The paper's models used about 45 s of URMP violin, 40 s of URMP trumpet and 60 s of
GuitarSet audio. The exact clips were not saved as a script, so a rebuilt violin, trumpet
or guitar model will not be identical to the paper's.

**5. Evaluations.**

```bash
python tools/reproduce_lbd.py     # re-runs the rendering evaluations, compares with the stored numbers
python tools/eval_timbre_cv.py    # glass cross-validation, writes checkpoints/eval/timbre_fidelity_cv.json
```

`reproduce_lbd.py` reports a hash mismatch for any rebuilt checkpoint and still runs. It
reads the stored numbers in `checkpoints/eval/eval_results.json`, re-runs the evaluations,
and prints pass or fail for each number within a stated tolerance. Models trained on other
clips can land outside it. The run overwrites that file with the new numbers;
`git diff checkpoints/eval/eval_results.json` shows the change and `git checkout` restores
the stored version.

```bash
ruff check . && python -m pytest -q    # tests that need missing checkpoints or a GPU skip
```

## Limitations

- **Naturalness.** In the listening study, MIDI-DDSP was rated more natural than Quill
  (median 5 against 4, on different melodies). On one melody, 16 of 19 listeners found an
  earlier parametric behavior model more natural than retrieval (exploratory item,
  p = 0.004).
- **How notes connect.** Retrieval is conditioned on pitch, duration, phrase position and
  three labels. Whether a note is joined to the next is not among them, so renders tend to
  join notes that the player detached. Staccato and short detached notes are the weakest case.
- **Scope.** Sources must be pitched and monophonic, and score rendering reduces chords to
  one line. Neural output is 16 kHz, and each DDSP model was trained on about 40 to 80 seconds
  of audio.
- **Labels.** The three articulation labels come from rules on the pitch contour and are
  not human-verified. Thresholds suit bowed vibrato; mild vibrato can be labeled plain.
- **Latency.** Block render time is measured. End-to-end latency from key press to sound
  has not been measured.

## Reflection

**Lower error is not a better performance.** Against held-out playing, the average curve
for a label has a lower error than retrieval does, and it has no vibrato. The evaluation
therefore pairs pointwise error with listening tests and the distribution of note
boundaries.

**What retrieval earns.** The listening study supports one specific claim: listeners can
tell whose playing a render carries, even on another instrument. It does not show that
retrieval sounds more natural. A test that isolates what retrieval keeps would fix the
melody and timbre and compare a parametric vibrato with two different players.

**What transfers.** In a follow-up analysis (`tools/eval_connection.py`), where a violinist
detaches notes predicted where a trumpeter does (AUC 0.86, against 0.84 for a predictor
trained on trumpet). How deeply each instrument detaches did not transfer. The next
step is to add note connection as a fourth retrieval condition, with its depth calibrated
to the receiving timbre.

## Citation

```bibtex
@inproceedings{li2026quill,
  title={Quill: Learning Timbre and Performance Behavior as Separate, Swappable Assets},
  author={Li, Chuling},
  booktitle={Extended Abstracts for the Late-Breaking Demo Session of the 27th Int. Society for Music Information Retrieval Conf.},
  year={2026}
}
```

License: CC BY-NC 4.0 (`LICENSE`).
