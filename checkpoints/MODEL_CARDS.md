# Model cards

## Distribution policy

The default spectral instrument needs no checkpoint. The [evaluator](../tools/eval_quill.py) computes the [nine reported metrics](../docs/research.md#rendering-with-the-original-assets) using four DDSP models and four [gesture libraries](../docs/behavior_library_format.md).

Before rendering, the [reproduction script](../tools/reproduce_lbd.py) verifies the hashes of all ten archived files. The two predictors are checked only for archive integrity. The public release omits all ten files. See the [data terms](../docs/third_party_licenses.md).

The archived libraries contain 7,582 violin, 4,054 trumpet, 16,861 guitar and 24 glass notes. These counts include repeated entries.

## Timbre

The DDSP models take pitch and loudness at 250 Hz and synthesize mono audio at 16 kHz. An MLP and GRU predict 60 harmonic amplitudes and 65 noise bands. Each model has 494,718 parameters and uses multi-scale spectral loss.

| File | Source, mono 16 kHz | Training steps |
|---|---|---:|
| `ddsp_urmp_vn_12k.pt` | URMP violin stems | 12,000 |
| `ddsp_urmp_tpt_12k.pt` | URMP trumpet stems | 12,000 |
| `ddsp_guitarset.pt` | GuitarSet microphone audio | 12,000 |
| `ddsp_glass.pt` | Wine Glasses, about 82 seconds | 6,000 |

The exact audio durations for violin, trumpet and guitar were not recorded. The URMP weights carry CC BY-NC 4.0. The GuitarSet model and library were withheld because of synthesis quality.

The glass model used 12 rubbed takes from three glasses and one fishbowl take. Validation loss was lowest at step 3,250. The sample terms leave training and redistribution unclear.

## Predictors

`behavior_distilled.pt` corrects retrieved violin gestures with a residual MLP trained on 1,916 MIDI-DDSP note pairs. Of 24 GuitarSet MIDI files, 19 were used for training and five for validation. Across five seeds, the ratio of retrieval to student error was 1.74 ± 0.13 on held-out files. This measures agreement with the teacher. No listening test was run.

`vibrato_model.pt` predicts rate, depth, onset and a five-point depth envelope. Training used URMP violin and cello and GuitarSet guitar. Splitting by note allowed the same recording in both sets.

[Grouped validation](../tools/train_vibrato.py) held out URMP pieces and GuitarSet players, without cello. Across five folds, all 95% intervals for error differences from the instrument median included zero. The resulting `vibrato_model_dedup.pt` differs from the paper checkpoint. The predictors carry CC BY-NC 4.0.

<details>
<summary>Grouped vibrato errors</summary>

| Error on held-out vibrato notes | Model | Instrument median |
|---|---:|---:|
| Violin depth (cents) | 2.12 | 2.17 |
| Violin rate (Hz) | 0.65 | 0.65 |
| Guitar depth (cents) | 5.54 | 5.82 |
| Guitar rate (Hz) | 1.42 | 1.46 |

Target depth was capped at 25 cents. About 19% of guitar vibrato labels exceeded that cap.

</details>

<details>
<summary>Optional desktop timbres</summary>

The [desktop renderer](../neural/neural_take.py) also accepts `ddsp_mididdsp_vn.pt` and `ddsp_mididdsp_tpt.pt` through `UI_TIMBRE_CKPT`. Both started from URMP weights and were fine-tuned on MIDI-DDSP phrases. The [paper evaluation](../tools/eval_quill.py) uses the original URMP weights.

</details>
