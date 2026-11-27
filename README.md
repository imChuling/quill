# Quill

Quill learns how an instrument sounds and how it is played as two separate assets, so you
can mix them: play a wine glass with a violinist's vibrato, or a trumpet with a guitarist's
slides.

[![Demo](https://img.shields.io/badge/Demo-YouTube-daa520?style=flat&labelColor=100d08)](https://www.youtube.com/watch?v=EhepbJxW9SM)
[![ISMIR 2026](https://img.shields.io/badge/ISMIR_2026-Late--Breaking_Demo-daa520?style=flat&labelColor=241f14)](https://ismir2026program.ismir.net/lbd_613.html#details)
[![License](https://img.shields.io/badge/License-CC_BY--NC_4.0-c5962b?style=flat&labelColor=100d08)](https://creativecommons.org/licenses/by-nc/4.0/)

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
Late-Breaking Demo paper. The trained models and behavior libraries are not published; see
[Checkpoints](#checkpoints).

## Abstract

An expressive renderer must learn two things: how an instrument *sounds* and how it is
*played*. Quill factorizes them into two separately learned, reusable assets: a lightweight
DDSP timbre model and a note-level style library of pitch and energy trajectories, retrieved
by articulation-conditioned nearest-neighbor lookup. Either asset can be swapped across
instruments without retraining. Cross-rendering across violin, trumpet, and guitar passes
all 12 source-attribution checks. In a pre-specified listening study (N=19), listeners track
behavior across timbres and rate renders that carry it as more human-like. A paired
counterfactual test isolates the articulation-label intervention from note-level confounds.
A case study shows that both assets can also be learned from 82 s of rubbed-glass recordings.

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
ui/         desktop app (pywebview), render service
web_demo/   static listening page with prerendered clips
eval/       evaluations and the listening-study data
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
from the score. Pitch deviation becomes f0, and energy shapes a phrase-level loudness
envelope. Notes join with a 20 ms loudness crossfade.

**5. Make sound.** For live playing, the spectral engine renders a 256-sample block for 16
voices in a median of 2.65 ms (p95 3.1 ms) against a 5.8 ms budget on an Apple M2. For
rendered audio, a DDSP model (an MLP and GRU decoder, 494,718 parameters) turns f0 and
loudness into 60 harmonic and 65 noise-band amplitudes at 16 kHz, trained with a
multi-scale spectral loss.

When you play live, a gesture interpreter turns overlapping keys into legato or slides,
fast note clusters into strums, and the mod wheel into vibrato depth. In behavior mode,
each key press retrieves a trajectory using a running estimate of how long you hold notes.

## Results

From the paper unless noted. Listening data and analysis are in
[`eval/listening/`](eval/listening/).

| Question | Result |
|---|---|
| Does behavior follow its source and timbre its own? | 12/12 source-attribution checks across violin, trumpet and guitar |
| Do listeners hear retrieved behavior as human-like? | 19/19 preferred it over a flat control |
| Do articulation labels add expression? | 18/19 preferred labeled over all-plain renders |
| Can listeners tell whose playing it is on another instrument? | 109/114 cross-instrument ABX responses correct |
| Does the label alone change the vibrato? | Paired median vibrato-band ratio 7.0 in the control signal, 4.7 after synthesis (n=29) |
| Can both assets come from a small recording? | Glass: held-out spectral loss 7.1, against 12.1 to 13.2 through the violin and trumpet models |
| Guitar technique detection (pluck, slide, sustain), IDMT-SMT-Guitar | macro-F1 0.828 with a probe on MERT features (rule tree 0.545, random forest 0.774) |

## Quickstart

```bash
conda create -n quill python=3.10 && conda activate quill
pip install -r requirements.txt
python ui/app_web.py
```

In the app, **PRESS TO CAPTURE** a sound, play the keyboard and record into the piano roll.
**SAVE** stores the tone and extracts a behavior library if the take has several notes, so
you can then replay the same performance with another sound's behavior. Capture, live
playing and behavior extraction need no checkpoints. The neural timbres and **BAKE DDSP**
(which fine-tunes a neural timbre from a take of 8 s or more) need trained DDSP models in
`checkpoints/`, which you have to train yourself. Class-compliant MIDI keyboards work out of
the box.

## Checkpoints

No trained models or behavior libraries are published:

| Assets | Source | Why not published |
|---|---|---|
| violin and trumpet models and libraries | URMP | URMP has no redistribution terms |
| glass model and library | decent\|SAMPLES Wine Glasses, a free sample library | its license does not clearly allow training on the samples or sharing what is trained on them |
| guitar model and library | GuitarSet (CC BY 4.0) | the guitar model does not sound good enough to release |

To rebuild them, use `tools/extract_trajectories_urmp.py` (after registering for URMP) or
`tools/extract_guitarset_trajectories.py` for the libraries, and `neural/train_ddsp.py` for
the timbre models. [`checkpoints/MODEL_CARDS.md`](checkpoints/MODEL_CARDS.md) describes
every file the paper used, with its hash.

## Reproduce the paper

```bash
python tools/reproduce_lbd.py --check-only   # hashes checkpoints, checks stored results, under 1 s
python tools/reproduce_lbd.py                # re-runs every evaluation, about 10 min on a GPU
```

`--check-only` needs no checkpoints: it checks the stored results and the hash of every
checkpoint that is present, and lists the missing ones. The full run needs all of them,
rebuilt as above.
Numbers are stored in `checkpoints/eval/eval_results.json`. Scripts that read public
datasets look under `$QUILL_DATASETS`.

```bash
ruff check . && python -m pytest -q    # tests that need missing checkpoints or a GPU skip
```

## Limitations

- **Naturalness.** In the listening study, MIDI-DDSP was rated more natural than Quill
  (median 5 against 4, on different melodies). On one melody, 16 of 19 listeners found an
  earlier parametric behavior model more natural than retrieval (exploratory item,
  p = 0.004).
- **How notes connect.** Retrieval is conditioned on pitch, duration, phrase position and
  three labels, not on whether a note is joined to the next. Renders tend to join notes that
  the player detached, so staccato and short detached notes are the weakest case.
- **Scope.** Sources must be pitched and monophonic, and score rendering reduces chords to
  one line. Neural output is 16 kHz, and each DDSP model was trained on about 40 to 80 seconds
  of audio.
- **Labels.** The three articulation labels come from rules on the pitch contour and are
  not human-verified. Thresholds suit bowed vibrato; mild vibrato can be labeled plain.
- **Latency.** Block render time is measured. End-to-end latency from key press to sound
  has not been measured.

## Reflection

**Lower error is not a better performance.** Against held-out playing, the average curve
for a label has a lower error than retrieval does, and it has no vibrato. This is why
the evaluation relies on listening tests and boundary statistics, not on pointwise error
alone.

**What retrieval earns.** The listening study supports one specific claim: listeners can
tell whose playing a render carries, even on another instrument. It does not show that
retrieval sounds more natural. A test that isolates what retrieval keeps would fix the
melody and timbre and compare a parametric vibrato with two different players.

**What transfers.** In follow-up analysis not included in this snapshot, where a violinist
detaches notes predicted where a trumpeter does (AUC 0.86, against 0.84 for a predictor
trained on trumpet), while how deeply each instrument detaches did not transfer. The next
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
