# Quill

Quill separates **how an instrument sounds** from **how it is played**, so you can mix the
two. Play a wine glass with a violinist's vibrato, or a trumpet with a guitarist's slides.

[![Demo](https://img.shields.io/badge/Demo-YouTube-daa520?style=flat&labelColor=100d08)](https://youtu.be/AvYoA9-lOm8)
[![ISMIR 2026](https://img.shields.io/badge/ISMIR_2026-Late--Breaking_Demo-daa520?style=flat&labelColor=241f14)](https://ismir2026program.ismir.net/lbd_613.html#details)
[![License](https://img.shields.io/badge/License-CC_BY--NC_4.0-c5962b?style=flat&labelColor=100d08)](https://creativecommons.org/licenses/by-nc/4.0/)
[![Platform](https://img.shields.io/badge/Desktop_app-macOS_tested-6fae7a?style=flat&labelColor=100d08)](#platform-support)

> [!IMPORTANT]
> **I build and test the desktop app on macOS, and that is the stable version.**
> **I have never run it on Windows.** I have not run the app on Linux either; only the tests
> for the core algorithms run there (Ubuntu, in CI). More in [Platform support](#platform-support).

**Contents:** [What Quill does](#what-quill-does) ·
[Try the app](#try-the-app) ·
[How it works](#how-it-works) ·
[Results](#results) ·
[Reproduce the paper](#reproduce-the-paper) ·
[Limitations](#limitations)

## What Quill does

A recording holds two things at once: the sound of the instrument and the way the player
shaped each note. A sampler replays both together. If you want a violinist's vibrato on a
trumpet, you usually draw the pitch curves by hand.

Quill keeps the two apart. From a recording of one instrument playing one note at a time,
it builds two separate pieces:

| Piece | What it holds | Example |
|---|---|---|
| **Timbre** | what the instrument sounds like | the tone of a rubbed wine glass |
| **Behavior library** | how each recorded note moved: its vibrato, slides and swells | 7,582 violin notes from a public dataset |

When you play or load a new melody, Quill looks up a similar recorded note for each new
note and copies its movement. That movement then drives whichever timbre you picked. You
can swap either piece at any time, and nothing has to be retrained.

This repository holds the code and the listening-study data for the ISMIR 2026
Late-Breaking Demo paper.

## Try the app

You need Python 3.10. Conda is the easiest way to get it.

```bash
git clone https://github.com/imChuling/quill.git && cd quill
conda create -n quill python=3.10 && conda activate quill
pip install -r requirements.txt
python ui/app_web.py
```

What you can do right away, with no downloads and no trained models:

1. Click **PRESS TO CAPTURE** and record or load a short pitched sound.
2. Play it from the on-screen keyboard or any class-compliant MIDI keyboard.
3. Record into the piano roll.
4. Click **SAVE**. This stores the sound as a timbre. If the take has two or more notes, it
   also stores a behavior library that any other sound can then play with.

The neural timbres and **BAKE DDSP** (which fine-tunes a neural timbre from a take of 8 s or
more) need trained models in `checkpoints/`. No models are published, so you have to train
them yourself; see [Reproduce the paper](#reproduce-the-paper).

## How it works

There are five steps. Live playing and offline rendering use the same code.

1. **Capture a timbre.** Quill finds the pitch of the recording and measures the strength
   of each harmonic. What is left after the harmonics are removed is kept as noise. To play
   another pitch, it moves the harmonics while keeping the spectral shape in place.
2. **Describe each note.** In a recording with several notes, Quill cuts the notes apart
   and gives each one a label: *plain*, *vibrato* or *slide*. It stores the note's pitch and
   loudness curves, plus where the note sat in its phrase.
3. **Find a match.** For each note of a new melody, Quill picks a recorded note with the
   same label and a similar position, length and pitch.
4. **Fit it.** The chosen curves are stretched to the new note's length and moved to its
   pitch. A few simple rules clean them up, for example removing stray wobble from a plain
   note.
5. **Make sound.** The curves drive a timbre. For live playing this is a fast additive
   synthesizer. For rendered audio it can be a small neural model (DDSP).

Both kinds of timbre take the same two inputs, **pitch and loudness**. The behavior library
supplies exactly these. That shared interface is why any library can drive any timbre.

<details>
<summary><b>Technical details</b> (algorithms, numbers, code layout)</summary>

**Layers.**

```
L2  Neural timbre   DDSP harmonic-plus-noise models, one per instrument (offline rendering)
L1  Behavior        note segmentation, articulation labels, behavior libraries, retrieval,
                    MIDI gesture interpreter
L0  Spectral core   harmonic + noise analysis, additive resynthesis, real-time MIDI engine
```

The audio callback depends only on `numpy` and `numba`; `torch` and `librosa` stay outside
it.

**1. Capture.** PESTO estimates f0, with pYIN as a fallback. On a short-time Fourier
transform, parabolic interpolation of the log-magnitude peaks measures up to 60 harmonics
per frame. The harmonics are subtracted from the magnitude spectrum, keeping the original
phase, and what remains is stored as a 40-band noise envelope and a short attack. To play a
new pitch, the synthesizer resamples the spectral envelope at the new harmonic frequencies,
so the formants stay in place.

**2. Segmentation and labels.** pYIN gives an f0 curve. Note boundaries are the union of
detected onsets and steps in the median-filtered f0; the steps catch legato notes that have
no new attack. Rules on each note's pitch contour assign the label: under 30 cents of range
is *plain*, a mostly one-way drift of more than 60 cents is a *slide*, and four or more
direction changes make a *vibrato*. Each note is stored as four 48-point curves (pitch
deviation, energy, brightness, noisiness) and six context features (pitch, duration, gap
before, gap after, phrase start, phrase end). See
[`docs/behavior_library_format.md`](docs/behavior_library_format.md).

**3. Retrieval.** Candidates are limited to the same label, then ranked by Euclidean
distance over the standardized context features. The app can also add a small cost for
pitch and energy jumps at note boundaries, and a bonus for taking the note that followed the
previous choice in its source phrase.

**4. Adaptation.** The curves are interpolated to the note's length at 250 frames per
second. Plain notes get a 3 Hz low-pass to remove leftover vibrato, vibrato notes lose drift
below 2 Hz, and slides take their interval from the score. When a note is much longer or
shorter than its source, whole vibrato cycles are added or removed so the recorded rate is
kept. Pitch deviation becomes f0, and energy shapes a phrase-level loudness envelope. Notes
join with a 20 ms loudness crossfade.

**5. Synthesis.** For live playing, the spectral engine renders a 256-sample block for 16
voices in a median of 2.65 ms (p95 3.1 ms) against a 5.8 ms budget on an Apple M2. For
rendered audio, a DDSP model (an MLP and GRU decoder, 494,718 parameters) turns f0 and
loudness into 60 harmonic and 65 noise-band amplitudes at 16 kHz, trained with a
multi-scale spectral loss.

**Live playing.** A gesture interpreter turns overlapping keys into legato or slides, fast
note clusters into strums, and the mod wheel into vibrato depth. In behavior mode, each key
press retrieves a trajectory using a running estimate of how long you hold notes.

**Code layout.**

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

</details>

## Results

All numbers are from the paper. The listening data and its analysis are in
[`eval/listening/`](eval/listening/).

| Question | Result |
|---|---|
| Does the rendered playing follow the behavior source, and the sound follow the timbre source? | Yes in 12 of 12 checks across violin, trumpet and guitar |
| Do listeners hear the borrowed playing as human-like? | 19 of 19 listeners preferred it over a flat version |
| Do the three labels add expression? | 18 of 19 preferred labeled renders over all-plain ones |
| Can listeners tell whose playing it is, on another instrument? | 109 of 114 cross-instrument ABX answers were correct |
| Does the vibrato label alone change the vibrato? | Vibrato-band energy rose by a median factor of 7.0 in the control signal and 4.7 after synthesis (29 paired notes) |
| Can both pieces come from a short recording? | Glass: held-out spectral loss 7.1, against 12.1 to 13.2 through the violin and trumpet models |

## Reproduce the paper

There are two levels. The first needs no data and finishes in seconds. The second rebuilds
everything from the original datasets.

| Level | What it checks | You need |
|---|---|---|
| **A. Quick check** | every listening-study number, and that the stored results are complete | this repository only |
| **B. Full rebuild** | every rendering and timbre number, recomputed from scratch | three datasets and four model trainings |

The paper's results map to scripts as follows.

| Paper result | Script | Level |
|---|---|---|
| Listening study: M1 to M6 and the ABX trials | `eval/listening/analyze_study_v2.py` | A |
| 12/12 source attribution, paired counterfactual, glass 2×2 | `tools/reproduce_lbd.py` | B (A checks the stored numbers only) |
| Glass reconstruction: 7.1 against 12.1 to 13.2, and 8.9 | `tools/eval_timbre_cv.py` | B |

### Level A: quick check

Set up the environment as in [Try the app](#try-the-app), then run:

```bash
python eval/listening/analyze_study_v2.py
python tools/reproduce_lbd.py --check-only
```

The first script reads the anonymous responses in `eval/listening/` and prints every
statistic. Look for these lines:

```
M4: 19/19  (greater) p=0.000002
X1-X6 pooled: 109/114 = 95.6%  p=7.4e-27
```

It rewrites `eval/listening/listening_stats_v2.json`. If your numbers match, `git status`
shows no change to that file.

The second script checks that `checkpoints/eval/eval_results.json` contains every number the
paper reports. Without trained models it ends with:

```
PASS: hashes and stored results check out; 10 of 10 checkpoints not present.
```

### Level B: full rebuild

The rebuild runs in five steps. Each step uses the output of the one before.

```
datasets ──► 1. environment ──► 2. source data ──► 3. behavior libraries ──► 4. timbre models ──► 5. evaluations
```

**Step 1. Environment.** Use the same environment as in [Try the app](#try-the-app), and
tell Quill where your datasets live:

```bash
export QUILL_DATASETS=/path/to/datasets
```

`requirements-lock.txt` pins a full development environment if you want the exact versions.

**Step 2. Source data.** Download each set yourself and accept its terms. No dataset audio
is included in this repository.

| Data | Where to get it | Put it here |
|---|---|---|
| URMP | register on the URMP dataset page (Li et al., 2019) | `$QUILL_DATASETS/URMP/`, with the separated stems `AuSep_*.wav` and their `Notes_*.txt` |
| GuitarSet | annotations through `mirdata`; mono microphone audio from the GuitarSet Zenodo record | `$QUILL_DATASETS/mirdata_guitarset/` and `$QUILL_DATASETS/GuitarSet_mic/<track>_mic.wav` |
| Wine glasses | decent\|SAMPLES Wine Glasses, a free download from decent\|SAMPLES | `assets/glass/timbre_train/`, the 13 files below |

The glass set uses these 13 files from the sample library: `Amaltheus Cellars Glass Note
1-4.wav`, `Auburn Road Wine Glass Note 1-4.wav`, `C#6-073-01` to `-04.wav`, and
`Fishbowl-1.wav`.

**Step 3. Behavior libraries.** These commands turn the recordings into the four behavior
libraries in `checkpoints/`.

```bash
python tools/extract_trajectories_urmp.py --inst vn  --urmp $QUILL_DATASETS/URMP -o checkpoints/urmp_vn_trajectories.npz
python tools/extract_trajectories_urmp.py --inst tpt --urmp $QUILL_DATASETS/URMP -o checkpoints/urmp_tpt_trajectories.npz
python tools/extract_guitarset_trajectories.py   # writes $QUILL_DATASETS/guitarset_trajectories.npz
cp $QUILL_DATASETS/guitarset_trajectories.npz checkpoints/
python tools/build_glass_assets.py               # writes checkpoints/glass_style.npz
python tools/upgrade_library_format.py           # adds format metadata; skips files that already have it
```

*How to check:* extraction is deterministic, so a rebuilt library should match the paper's
exactly. `python -m pytest -q tests/test_urmp_extraction_rules.py` checks the extraction
rules against every label and context feature of the paper's URMP libraries.

**Step 4. Timbre models.** First make one folder of WAV clips per instrument. Each clip
should be one instrument playing one note at a time, with no accompaniment.

| Model | Clips to use | Amount the paper used |
|---|---|---|
| violin | URMP separated violin stems (`AuSep_*_vn_*.wav`) | about 45 s |
| trumpet | URMP separated trumpet stems (`AuSep_*_tpt_*.wav`) | about 40 s |
| guitar | GuitarSet microphone audio | about 60 s |
| glass | the 13 files from Step 2 | about 82 s |

The script reads at most 120 files per folder. Then train the four models:

```bash
python -W ignore -m neural.train_ddsp --glob "<violin clips>/*.wav"  --name urmp_vn_12k  --steps 12000 --out checkpoints
python -W ignore -m neural.train_ddsp --glob "<trumpet clips>/*.wav" --name urmp_tpt_12k --steps 12000 --out checkpoints
python -W ignore -m neural.train_ddsp --glob "<guitar clips>/*.wav"  --name guitarset    --steps 12000 --out checkpoints
python -W ignore -m neural.train_ddsp --glob "assets/glass/timbre_train/*.wav" --name glass --steps 6000 --out checkpoints
```

Each command writes `checkpoints/ddsp_<name>.pt`, keeping the weights with the best
validation loss. Training uses the Apple GPU when there is one and the CPU otherwise.

*How to check:* each run also writes three held-out notes, `ddsp_<name>_val*_orig.wav` and
`ddsp_<name>_val*_recon.wav`. Listen to them side by side.

The exact clips behind the paper's violin, trumpet and guitar models were not saved as a
script. A rebuilt model will therefore differ slightly from the paper's, and its file hash
will not match. The glass model is trained on a fixed list of 13 files, so its training data
match the paper's.

**Step 5. Evaluations.**

```bash
python tools/reproduce_lbd.py     # re-runs the rendering evaluations and compares with the stored numbers
python tools/eval_timbre_cv.py    # glass cross-validation; writes checkpoints/eval/timbre_fidelity_cv.json
```

`reproduce_lbd.py` re-runs the evaluations and prints PASS or FAIL for each paper number
within a stated tolerance. For rebuilt models it also reports a hash mismatch and keeps
going; this is expected. Models trained on other clips can land outside the tolerance.

Both scripts overwrite the stored results with your new numbers. To compare and then restore
the originals:

```bash
git diff checkpoints/eval/              # see what changed
git checkout checkpoints/eval/          # restore the stored versions
```

**Tests.** `ruff check . && python -m pytest -q` runs the lint and the full test suite.
Tests that need missing checkpoints or a GPU are skipped.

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
[Level B](#level-b-full-rebuild).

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
- **Latency.** On a MacBook Air (M2) with its built-in speakers, a note reaches the sound
  card a median of 24.4 ms after it enters the engine (95th percentile 29.7 ms, 200 trials;
  run `python -m eval.latency_e2e`). This is a software measurement. It leaves out the
  keyboard, MIDI transport and the speaker, and PortAudio's own fixed latency figure for the
  same stream (43.9 ms) does not match its timestamps. No acoustic measurement has been made,
  and Bluetooth outputs were not tested.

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
