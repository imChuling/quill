# Reproducing the Quill study

The [ISMIR study](https://ismir2026program.ismir.net/lbd_613.html#details) paired note gestures with trained DDSP models. Each model received pitch and loudness at 250 frames per second. The [desktop instrument](../README.md) also plays spectral snapshots without training. The results below apply to the study recordings and scores.

[Public checks](#public-checks) · [Listening study](#listening-study) · [Rendering](#rendering-with-the-original-assets) · [Software tests](#software-tests)

## Public checks

The public release omits study recordings, models and libraries. From the repository root, use the [desktop environment](../README.md#run-on-macos).

```bash
python eval/listening/analyze_study_v2.py
python tools/reproduce_lbd.py --check-only
```

- The first command rewrites [listening statistics](../eval/listening/listening_stats_v2.json). Review changes with `git diff -- eval/listening/listening_stats_v2.json`.
- The second checks [stored fields](../checkpoints/eval/eval_results.json) and hashes available assets. A public checkout normally reports `0/10`. Missing files are allowed in this mode. The command does not render or reproduce the study.

## Source attribution

Across six pairings, the pitch features were closer to the behavior source and the spectrum was closer to the timbre source. These checks measure which source the selected features follow. They do not establish perceptual realism or isolate the contribution of the trained decoder. The two tests per pairing share the same renders. ISMIR Figure 2 and the [v1.0 archive](https://github.com/imChuling/quill/tree/v1.0) agree on all 12 comparisons, though six ratios differ between runs at the reported precision.

<details>
<summary>Distance measures, ratios and code</summary>

The [evaluation](../tools/eval_quill.py) uses vibrato modulation, drift and RMS pitch deviation in cents for pitch, and mean MFCCs 1–12 for spectrum. It averages Euclidean distances over *Lyrical* and *Folk*, then divides the distance to the intended source by the distance to the other source. Ratios below 1 favor the intended source.

| Behavior | Timbre | Fig. 2 pitch | Fig. 2 timbre | Stored pitch | Stored timbre |
|---|---|---:|---:|---:|---:|
| Violin | Trumpet | 0.24 | 0.05 | 0.145 | 0.047 |
| Violin | Guitar | 0.18 | 0.32 | 0.184 | 0.320 |
| Trumpet | Violin | 0.02 | 0.03 | 0.024 | 0.034 |
| Trumpet | Guitar | 0.07 | 0.17 | 0.063 | 0.168 |
| Guitar | Violin | 0.39 | 0.48 | 0.418 | 0.468 |
| Guitar | Trumpet | 0.29 | 0.48 | 0.298 | 0.475 |

```python
import json
from pathlib import Path

data = json.loads(Path("checkpoints/eval/eval_results.json").read_text())
for pair, d in data["decoupling"].items():
    if pair != "passed":
        pitch = d["b_beh"] / d["b_tim"]
        timbre = d["t_tim"] / d["t_beh"]
        print(pair, f"{pitch:.3f}", f"{timbre:.3f}")
```

</details>

## Vibrato

Each of four violin melodies was rendered twice, once with every note labeled vibrato and once with every note labeled plain. Across 29 matched notes lasting at least 0.3 seconds, the median vibrato-to-plain ratio for pitch modulation (3.5–9 Hz) was 7.01 in the controls and 4.73 in the audio.

The control ratio was 1.55 before post-processing. The 7.01 result includes articulation-specific rules and cannot isolate the effect of retrieval.

<details>
<summary>Processing steps and sampling</summary>

| Processing | Median ratio |
|---|---:|
| Controls without post-processing | 1.55× |
| Controls with the same rules for all labels | 1.61× |
| Controls with label-specific rules | 7.01× |
| Pitch measured in the resulting audio | 4.73× |

The supplementary random baseline in [eval_quill.py](../tools/eval_quill.py) has a limitation. `RandSameLabel` does not request the articulation field, so six-field queries fall back to the plain pool. The archived random result cannot establish an advantage over random selection within each label. The paired comparison above does not use this baseline.

The code measures the root sum of squared FFT magnitudes in the band, divided by the number of samples. It adds 0.0001 to both values before division. Each pair shared the same synthesis noise. The bootstrap resampled notes individually, without grouping by melody. [Label detection](../checkpoints/eval/labeler_validation.json) was tested separately.

</details>

## Glass

Glass and violin passed all four attribution checks. [Median spectral loss](../checkpoints/eval/timbre_fidelity_cv.json) in the [reconstruction test](../tools/eval_timbre_cv.py) was 7.1 for held-out takes and 8.9 for held-out glasses (12 takes from three glasses). Lower is better.

## Listening study

Nineteen listeners chose which of two performances in a new timbre best matched a reference in pitch and dynamics. Both candidates used the same melody. Across the six main trials, listeners made 109 correct matches in 114 responses. These are repeated judgments from the same 19 people. No one chose “unsure”.

Listeners heard two melodies repeatedly. Level differences in X5 (4.8 dB RMS) and X6 (5.6 dB RMS) may have helped. These trials did not test live performance on new melodies.

One submission contained two invalid choices (X4 and X7). The [analysis](../eval/listening/analyze_study_v2.py) counted both as incorrect. The [study plan](../eval/listening/prereg_v2.md) left this case unspecified.

<details>
<summary>Matching results and scoring rules</summary>

| Reference | Target | Lyrical | Folk |
|---|---|---|---|
| Violin | Trumpet | X1 · 19/19 | X2 · 19/19 |
| Trumpet | Violin | X3 · 17/19 | X4 · 17/19 |
| Guitar | Violin | X5 · 18/19 | X6 · 19/19 |

X7 and X8 used melodies an octave higher. X7 transferred violin behavior to glass. X8 reversed the pairing.

| Scoring | X1–X6 | X7 | X8 |
|---|---:|---:|---:|
| Published | 109/114 | 16/19 | 15/19 |
| Omit the two entries | 109/113 | 16/18 | 15/19 |
| Omit the submission | 104/108 | 16/18 | 14/18 |

The last two rows are retrospective checks. Under all three rules, X1–X7 passed the one-sided binomial test against chance (50%) after Bonferroni correction (0.05/8). X8 fell short (published p = 0.0096).

</details>

<details>
<summary>Naturalness, expression and perceived differences</summary>

| Item | Comparison | Published scoring |
|---|---|---|
| M1 | More like a human performance | 19/19 chose retrieval over no behavior |
| M2 | More expressive | 18/19 chose labeled notes over all plain |
| M3 | More natural, exploratory | 16/19 chose the parametric model over retrieval |
| M4 | Violin and guitar behavior on violin | 19/19 reported a difference |
| M5 | Naturalness on a 1–5 scale | Median 4 for Quill and 5 for MIDI-DDSP |
| M6 | Violin and glass behavior on glass | 17/19 reported a difference |

- **M1, M2, M4 and M6** used one-sided binomial tests. M4 and M6 had no identical pairs, so false alarms cannot be estimated.
- **M3** used one pair (two-sided binomial p = 0.0044).
- **M5** used different melodies for each system (paired Wilcoxon p < 0.001). This limits the comparison.

</details>

<details>
<summary>Responses and scoring code</summary>

The [interface](../tools/build_study_v2.py) randomized order and candidate positions by listener ID. Some listeners may have joined the earlier pilot, which used a fixed order. Only pilot totals survive. The results here use v2 responses only. Study audio is omitted.

[Response codes](../eval/listening/raw_codes_v2.txt) · [Stimulus key](../eval/listening/study_v2_manifest.json) · [Main responses](../eval/listening/responses_main_v2.csv) · [Matching responses](../eval/listening/responses_abx_v2.csv) · [Statistics](../eval/listening/listening_stats_v2.json)

On line 14 of the raw codes, two entries identify the reference instead of a candidate.

| Trial | Recorded ID | Candidate IDs |
|---|---:|---|
| X4 | 15 | 17 or 13 |
| X7 | 22 | 8 or 9 |

The intended choices are unknown. The archived CSV marks incorrect matches as `foil`. The [decoder](../tools/decode_study_v2.py) uses `nonmatch`.

```python
import json
from pathlib import Path

root = Path("eval/listening")
key = json.loads((root / "study_v2_manifest.json").read_text())["abx"]
lines = (root / "raw_codes_v2.txt").read_text().splitlines()
rows = [dict(part.split("=") for part in line.split("|")[1:]) for line in lines]

def invalid(row, item):
    allowed = {str(item["match"]), str(item["foil"]), "u"}
    return row[item["qid"]] not in allowed

for rule in ("published", "omit entries", "omit submission"):
    scores = {"X1-X6": [], "X7": [], "X8": []}
    for row in rows:
        if rule == "omit submission" and any(invalid(row, t) for t in key):
            continue
        for item in key:
            q = item["qid"]
            if row[q] == "u" or (rule == "omit entries" and invalid(row, item)):
                continue
            group = q if q in ("X7", "X8") else "X1-X6"
            scores[group].append(int(row[q]) == item["match"])
    print(rule, [f"{sum(s)}/{len(s)}" for s in scores.values()])
```

</details>

## Rendering with the original assets

Use a separate checkout. Rendering writes WAVs and replaces `checkpoints/eval/eval_results.json`.

1. Place the [ten study files](../checkpoints/MODEL_CARDS.md) in `checkpoints/`. Check the [data terms](third_party_licenses.md).
2. Run `python tools/reproduce_lbd.py --check-only` and verify all ten hashes. Rendering stops for missing files but may continue after a hash mismatch.
3. Run `python tools/reproduce_lbd.py` to compare [nine fields](../tools/reproduce_lbd.py) against the stored results within tolerance. Training, listening, glass cross-validation and live performance require separate tests.

<details>
<summary>Files and training instructions</summary>

| Assets | Source and preparation |
|---|---|
| `urmp_vn_trajectories.npz`, `urmp_tpt_trajectories.npz` | [Extract violin and trumpet trajectories](../tools/extract_trajectories_urmp.py) from URMP stems and note annotations. |
| `guitarset_trajectories.npz` | [Extract GuitarSet trajectories](../tools/extract_guitarset_trajectories.py) from microphone recordings and annotations with `mirdata`. |
| `glass_style.npz` | [Build a glass phrase](../tools/build_glass_assets.py) from the Wine Glasses samples. |
| `ddsp_urmp_vn_12k.pt`, `ddsp_urmp_tpt_12k.pt`, `ddsp_guitarset.pt`, `ddsp_glass.pt` | [Train one DDSP model per timbre](../neural/train_ddsp.py). Exact training subsets for violin, trumpet and guitar are unknown. |
| `behavior_distilled.pt` | [Export MIDI-DDSP controls](../tools/export_mididdsp_teacher.py), [convert the teacher output](../tools/build_mididdsp_teacher.py) and [train the student](../tools/train_distilled_behavior.py) with the violin retrieval library. |
| `vibrato_model.pt` | Original vibrato predictor. The current [grouped validation script](../tools/train_vibrato.py) writes a different file, `vibrato_model_dedup.pt`, using a different split. |

The [archived instructions](https://github.com/imChuling/quill/blob/f865b7ecc5f220fb2b1d7fb78c35bb790e6e0c3c/README.md#level-b-full-rebuild) cover the four libraries and four timbre models. Rebuilding the two predictors requires additional work. Retraining may change the results.

</details>

<details>
<summary>Notes on the technical report and writing sample</summary>

**Technical report.** Table 1 should read “RMS pitch deviation in cents” in place of “loudness”. Loudness drives synthesis.

- **Timing (§3).** The reported 2.65 ms measures synthesis of one 256-sample block with 16 voices on an M2. The original timing log is unavailable. End-to-end latency requires a separate measurement.
- **Note transitions (§5).** Median dips were 10.9 dB for violin and 25.9 dB for trumpet. Figure 4’s 15 dB limit applies to the calibration signal. Individual transitions can exceed it. The predictor used annotated performance gaps.
- **Guitar (§6).** Fréchet Audio Distance was close with VGGish features (9.85 for Quill and 9.78 for the sampler). MFCC features favored the sampler (40,189 vs. 34,472 in the same order). Neither comparison establishes equivalence.

The transition and guitar figures above come from local records outside this checkout.

**Writing sample.** Section 8.3 of *Quill: Timbre and Performance Behavior as Separate Assets* (December 2026) reports an AUC of 0.70 on VocalSet scales. Tied ranks in the [script](../tools/validate_labeler_vocalset.py) depend on row order. Average ranks give 0.712 on the same notes.

Notes inherit the recording label. The score is pitch range with at least four sign changes and zero otherwise. [Archived scores](../checkpoints/eval/labeler_validation_vocalset.json) include 1,081 zeros among 2,422 notes.

```python
import json
from pathlib import Path
from scipy.stats import rankdata

path = Path("checkpoints/eval/labeler_validation_vocalset.json")
files = json.loads(path.read_text())["files"]
scores, positive = [], []
for clip in files:
    for note in clip["preds_detail"]:
        scores.append(note["rng"] if note["sign_changes"] >= 4 else 0)
        positive.append(clip["tech"] == "vibrato")
n = sum(positive)
ranks = rankdata(scores, method="average")
auc = (ranks[positive].sum() - n * (n + 1) / 2) / (n * (len(scores) - n))
print(len(scores), scores.count(0), round(auc, 3))
```

</details>

## Software tests

The [development snapshot](../requirements-lock.txt) records scikit-learn 1.7.2 and transformers 5.12.1. The [offline guitar experiments](../requirements.txt) specify 1.4.2 and 5.14.1 respectively. Record the versions used when comparing runs. The desktop and CI environments have their own dependency lists.

Run `python -m pytest tests/test_sound_reference.py -q` in the test environment below. The [sound tests](../tests/test_sound_reference.py) use synthetic gestures and an oscillator in place of the DDSP decoder. They check pitch, drive, level, transitions and releases without private recordings. Use the full comparison below to test a trained model.

<details>
<summary>Inspect a trained key in Python</summary>

The [keyboard pipeline](../desktop/key_pipeline.py) selects an action, plans a gesture, applies the target instrument’s response and renders the note. To inspect the plan before the acoustic response, pass a wrapper to one bridge.

```py
from dataclasses import replace
from desktop.key_adapter import DEFAULT_PIPELINE
from ui.bridge import QuillBridge

def inspect_plan(event, context, profile, selected):
    plan = DEFAULT_PIPELINE.planner(event, context, profile, selected)
    # Set a breakpoint here during offline rendering.
    return plan

bridge = QuillBridge(key_pipeline=replace(DEFAULT_PIPELINE, planner=inspect_plan))
```

A behavior model can return `Selection(controls)` directly. Set `use_recorded_techniques=False` on the pipeline to bypass Quill’s technique selector. Only a selection with a matching donor can use the recorded gesture path. A synchronous synthesizer returns `NoteAudio.from_samples(mono)`. The bridge maintains the history used to connect consecutive gestures.

Choose a donor before retrieving controls. Changing only the donor row afterwards is rejected. The API does not yet provide arbitrary row selection. If a custom engine raises an exception, restart the phrase with a fresh player. The retrieval cursor can advance even when a note fails.

The trained piano roll has its own phrase cursor, resonance setting and CPU decoder noise stream. It shares model weights and pipeline configuration with live keys. Keep hooks short, store observations per cursor and copy arrays before retaining them. The spectral renderer and paper evaluation follow their original paths.

</details>

<details>
<summary>Compare audio and controls across source trees</summary>

Use the desktop environment. Set `OLD` to a clean checkout of the source under comparison. Each run needs a new output directory.

```bash
python -m tests.research_smoke
python tests/sound_regression.py /tmp/quill-reference --source "$OLD"
python tests/sound_regression.py /tmp/quill-current --compare /tmp/quill-reference
```

The [comparison](../tests/sound_regression.py) checks four spectral renders and live controls from two synthetic recordings. Use the same machine, dependencies and thread settings. A changed sample or control value fails the check. This measures implementation drift. Perceptual quality requires listening.

With the private Portfolio library, add `--portfolio "$PORTFOLIO"` to both comparison commands, using fresh directories. This selects the nine trained pairs. Haven sends timed messages through the MIDI router and mixes the events offline. Cove and a technique probe use the keyboard renderer. No physical device is tested.

The [Python adapter](../quill/_engine.py) uses the existing capture and file export paths. Its default render uses the spectral snapshot. With a paired local DDSP checkpoint, `engine="keys"` uses the saved performance switches. It does not restore mixer settings or train a model. To compare the nine Cove exports with a private reference, run `python -m tests.research_smoke --portfolio "$PORTFOLIO" --reference "$REFERENCE"`.

</details>

Run `python -m tests.public_smoke` to test paired capture, note controls and two crossed renders with generated recordings.

<details>
<summary>Run the headless tests in a separate environment</summary>

```bash
python3.10 -m venv .venv-test
source .venv-test/bin/activate
python -m pip install -r requirements-ci.txt
python -m pytest tests -q -m "not slow" -rs
node --test tests/*.test.cjs
```

The [workspace tests](../tests/workspace_pair.test.cjs) check independent selection, two successive swaps and release presets. The [session tests](../tests/session93.test.cjs) cover saved selections and playback state. These tests exercise the handlers without a MIDI device.

Keep the test and desktop environments separate. If you set `NUMBA_CACHE_DIR`, use a different directory for each environment. Tests may skip missing local recordings or weights. The [CI workflow](../.github/workflows/test.yml) shows the Linux CPU setup and a second run with JIT disabled.

</details>
