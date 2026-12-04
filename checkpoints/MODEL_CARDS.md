# Model Cards

This file describes every checkpoint and behavior library used in the ISMIR 2026 LBD
paper, so that the paper's numbers can be traced. None of them is published.

The README section *Checkpoints* gives the reason for each, and *Reproduce the paper*
explains how to rebuild them.

## DDSP timbre models

All four share one architecture: a harmonic-plus-noise synthesizer driven by an MLP and GRU
decoder that reads f0 and loudness and outputs 60 harmonic and 65 noise-band amplitudes.
494,718 parameters, 16 kHz audio, 250 control frames per second, trained with a multi-scale
spectral loss.

### ddsp_urmp_vn_12k.pt

- **Source**: URMP violin, single instrument
- **Training data**: about 45 s of mono 16 kHz audio
- **Steps**: 12,000
- **License**: weights CC BY-NC 4.0; URMP has no stated license and requires registration and citation
- **Published**: no
- **SHA-256**: `d63c58185c753f096033c3d941725acbdebd1822455297b69c2fb7516dfd9f3d`

### ddsp_urmp_tpt_12k.pt

- **Source**: URMP trumpet, single instrument
- **Training data**: about 40 s of mono 16 kHz audio
- **Steps**: 12,000
- **License**: weights CC BY-NC 4.0; URMP has no stated license and requires registration and citation
- **Published**: no
- **SHA-256**: `ed653891fc0ed21151ef12f4495d2b9b01ef8239be08af2d667b42e3e853b831`

### ddsp_glass.pt

- **Source**: decent|SAMPLES Wine Glasses, a free sample library: twelve rubbed takes across three glasses, plus one fishbowl
- **Training data**: about 82 s of mono 16 kHz audio
- **Steps**: 6,000, keeping the weights with the best validation loss (step 3,250)
- **Published**: no; the sample library's license does not clearly allow training on it or sharing the result
- **SHA-256**: `b718be519aee9e87271ad7ebbe8810b76179f55a8555d6189c02b88cc396151f`

### ddsp_guitarset.pt

- **Source**: GuitarSet acoustic guitar, single instrument
- **Training data**: about 60 s of mono 16 kHz audio
- **Steps**: 12,000
- **License**: GuitarSet is CC BY 4.0
- **Published**: no; the model does not sound good enough to release
- **SHA-256**: `bdc153946fec299a07943950fa0e014c5663e481e0c8d2e5fedac6f0c5fb012e`

## Desktop-app timbre models (not used in the paper)

Same architecture as above. The desktop app loads these in place of the paper's violin and
trumpet models when the file exists (`UI_TIMBRE_CKPT` in `neural/neural_take.py`). The
evaluation scripts and the web render service always load the paper checkpoints, so the
paper's numbers do not depend on these files. Deleting a file returns the app to the paper
model.

### ddsp_mididdsp_vn.pt

- **Source**: timbre distillation from the pretrained MIDI-DDSP violin (Wu et al., ICLR 2022; code and weights Apache 2.0, trained on URMP)
- **Training data**: 44 phrases, about 392 s of 16 kHz audio, synthesized by MIDI-DDSP from seeded random diatonic phrases of 6 to 10 notes (MIDI 55 to 88); the dry synthesizer output is used, taken before MIDI-DDSP's learned room reverb
- **Steps**: fine-tuned from `ddsp_urmp_vn_12k.pt` for 4,000 steps, keeping the weights with the best validation loss (step 2,500)
- **Published**: no; the teacher was trained on URMP
- **SHA-256**: `c6c90f44d680c1a65555136186b85d9a69a79254a024f2e1d9bf7023436d009e`

### ddsp_mididdsp_tpt.pt

- **Source**: timbre distillation from the pretrained MIDI-DDSP trumpet, same method as the violin
- **Training data**: 40 phrases, about 372 s of 16 kHz dry synthesizer output (MIDI 54 to 82)
- **Steps**: fine-tuned from `ddsp_urmp_tpt_12k.pt` for 3,000 steps, keeping the weights with the best validation loss (step 2,750)
- **Published**: no; the teacher was trained on URMP
- **SHA-256**: `03cb968a148c22a4b8b1ec86362c032ad43cf6c95fa96b94e48d586f2ee199e3`

## Behavior distillation model

### behavior_distilled.pt

An optional student that refines a retrieved trajectory. It predicts a correction to the
retrieved 4×48 trajectory, learned from MIDI-DDSP renders.

- **Architecture**: residual MLP, 201-256-256-192 (a 9-D note condition plus the
  flattened retrieved trajectory in, a 4×48 correction out), 166,848 parameters
- **Teacher**: MIDI-DDSP violin model (expression and synthesis generators)
- **Training data**: 1,916 note-level trajectory pairs from 24 GuitarSet solo MIDI files
  rendered by the teacher. Split by source file, 19 for training and 5 for validation. The
  URMP violin library serves only as the retrieval prototype.
- **Result**: on held-out files, measured against the teacher's trajectories, retrieval error
  divided by student error is 1.74 ± 0.13 over five seeds. There is no listening evaluation.
- **License**: weights CC BY-NC 4.0; MIDI-DDSP is Apache 2.0
- **Published**: no
- **SHA-256**: `238df55dadd812f4cea34dfefb9000d64d8eeaeba9855e79cabaf4cea8be1a8c`

## Vibrato model

### vibrato_model.pt

An optional model that synthesizes vibrato from parameters instead of using the retrieved
pitch curve. The app uses retrieval by default.

- **Architecture**: MLP 12-64-32-8. Input: pitch, duration, gaps, phrase flags,
  articulation and instrument. Output: rate, depth, onset and a 5-point depth envelope.
- **Training data**: vibrato-labeled notes from URMP violin, URMP cello and GuitarSet guitar
  libraries; plain notes are included with a target depth of zero
- **Steps**: 2,000
- **Validation note**: the original validation used a random split by note. URMP reuses
  some solo recordings in several ensemble pieces, so copies of a validation note could
  appear in training. A later check that removed duplicate recordings and held out whole
  pieces found no clear gain over the per-instrument median for vibrato depth or rate. In
  practice the model switches vibrato on and off by label and supplies a typical vibrato.
- **License**: CC BY-NC 4.0
- **Published**: no
- **SHA-256**: `79b6f544502e8b8d893ae9d18ba5211cf5d866c04ce4b64934ad918304635405`

### vibrato_model_dedup.pt

A retrained version for the grouped re-validation above. The app still loads the paper
version.

- **Architecture**: same MLP, 12-64-32-8
- **Training data**: URMP violin with duplicated tracks dropped (1,173 vibrato and 4,262
  plain notes) and GuitarSet guitar (599 vibrato and 12,115 plain). No cello library was
  available. Targets are clipped to the output range (depth up to 25 cents); about 19% of
  the GuitarSet vibrato-labeled notes exceed it, mostly bends and pitch-tracking errors.
- **Training**: 300 epochs, Adam at 1e-3, seed 0, all deduplicated notes (`tools/train_vibrato.py`)
- **Validation**: 5-fold cross-validation, grouped by piece (URMP) or player (GuitarSet).
  On held-out vibrato notes the model does not beat the per-instrument median: violin depth
  error 2.12 against 2.17 cents and rate 0.65 against 0.65 Hz; guitar depth 5.54 against
  5.82 cents and rate 1.42 against 1.46 Hz. Every 95% interval of the difference includes
  zero. Plain notes get a depth of 0.00 cents.
- **Difference from the paper version**: 0.43 cents in depth and 0.08 Hz in rate on
  average, on violin vibrato notes
- **License**: CC BY-NC 4.0
- **Published**: no
- **SHA-256**: `7ff640bb417a490434cd03ecf50a4fadfcb4de4f2acf1504b739cf07a71256a3`

## Behavior libraries (npz)

The file format is described in
[`docs/behavior_library_format.md`](../docs/behavior_library_format.md).

URMP has no standard license, requires registration and citation, and says nothing about
derived data, so the URMP-derived libraries are not published.
`tools/extract_trajectories_urmp.py` is the script that built the paper's files, and
`tests/test_urmp_extraction_rules.py` checks that its rules reproduce every stored label and
context feature.

### urmp_vn_trajectories.npz

- **Source**: URMP violin performances
- **Contents**: note-level pitch, energy, brightness and noise trajectories with articulation labels
- **License**: derived trajectories, no audio; URMP has no stated license
- **Published**: no
- **SHA-256**: `0f081f432874392fe8e3ca8e4558fd2be0eb6fb916e9bd04654e031a43a157fe`
- **SHA-256 (file before format v1.0, as used at LBD submission)**: `fe77bfaed5a0f6c9fb7794df44a412828c17d303347b42fce3b3b9a5790dc25c`

### urmp_tpt_trajectories.npz

- **Source**: URMP trumpet performances
- **License**: derived trajectories, no audio; URMP has no stated license
- **Published**: no
- **SHA-256**: `d80a59f5ee0c01e1394d52a5f31549d358531cc9c4b6f20a66e2d74cbc6a042c`
- **SHA-256 (file before format v1.0, as used at LBD submission)**: `fe76134694393f5e764a4dd671f78dd3cd025dea4e212d0acbdeb903e36f7ff2`

### guitarset_trajectories.npz

- **Source**: GuitarSet acoustic guitar performances
- **License**: derived trajectories, no audio; GuitarSet is CC BY 4.0
- **Published**: no; held back with the guitar model
- **SHA-256**: `ac41f33d253d86bbbf6406f30cb186203b0f59bd5bb52a67631444a24283275b`
- **SHA-256 (file before format v1.0, as used at LBD submission)**: `7c04c47fa559c7701f0f7934b7a0a61c8029807bf105f75c226f8d299ad854c2`

### glass_style.npz

- **Source**: decent|SAMPLES Wine Glasses, 24 notes
- **Published**: no; see `ddsp_glass.pt`
- **SHA-256**: `198675c22031590bf2115e2324bc8bd49b4901a579ffa9505f687003be9f1bcf`
- **SHA-256 (file before format v1.0, as used at LBD submission)**: `d92eefbdaa704f4577a4b2ec584aa905d0830d773b6250cd38b90f6c127c2077`
