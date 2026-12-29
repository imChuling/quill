# Library formats

## Note gestures

[Capture](../desktop/capture_pairs.py) and the [research extractor](../tools/extract_style.py) store one row per note in an `.npz` file. Durations and gaps use seconds.

| Field | Shape | Contents |
|---|---|---|
| `trajectories` | `(N, 4, 48)` | Four curves per note, sampled at 48 positions from onset to release |
| `features` | `(N, 6)` or `(N, 7)` | MIDI pitch, duration, preceding and following gaps, phrase-start and phrase-end flags, optional articulation |
| `confidence` | `(N, 4)` | Extraction confidence per channel |
| `traj_keys` | `(4,)` | Channel names in storage order |
| `meta` | scalar | JSON array of per-note records, including source and note index |

The four channels are pitch in cents, ln RMS, log₂ spectral centroid and log₁₀ spectral flatness. Each is relative to the note median. The legacy energy label `z_score` means median-centered ln RMS.

<details>
<summary>Articulation labels and optional fields</summary>

The [research labeler](../tools/extract_style.py) applies the first matching rule. Net change compares the first and last four pitch points.

| Condition | Label |
|---|---|
| Confidence below 0.5 or range below 30 cents | Plain (0) |
| Net change exceeds both 60 cents and 60% of the range | Slide (2) |
| At least four changes in pitch direction | Vibrato (1) |
| Range of at least 80 cents | Slide (2) |
| Otherwise | Plain (0) |

The original GuitarSet library omitted the 80-cent fallback. Desktop capture can revise the vibrato label. Legato describes the join between notes and has no separate label in this table.

Recent captures may store timing and level across notes in `reference_hz`, `reference_hop`, `reference_db`, `reference_level_start` and `reference_level_hop`.

Research files may include `format_version`, `fps`, `source`, `license` and `traj_units`.

</details>

<details>
<summary>Extract and inspect a note</summary>

```bash
python tools/extract_style.py solo.wav -o phrase.npz
```

```python
import numpy as np

with np.load("phrase.npz", allow_pickle=False) as library:
    curves = library["trajectories"]
    seconds = float(library["features"][0, 1])
    print(curves.shape, seconds)
    pitch_cents = curves[0, 0]
```

</details>

The [standalone player](../tools/behavior_player.py) can audition a library with a sine oscillator.

## Articulations

[Version 2](../analysis/tplib.py) of `.tplib` stores metadata and keys in `manifest.json` and float32 arrays in `arrays.npz`. Pluck grains contain source audio. Check the recording terms before sharing.

| Entry | Contents |
|---|---|
| `pluck` | A 2,646-sample attack and its level bucket |
| `slide` | Interval in semitones, duration in seconds and eight relative pitch points |
| `legato` | Amplitude and spectral tilt around the join, 25 points each |
| `strum` | Direction and onset offsets in milliseconds from the first string |
| `sustain` | Optional snapshot of harmonics, noise, attack and reference pitch |

Each optional `traj` channel holds 48 points, a confidence score and its source. The loader sets `traj` to `None` when absent.

<details>
<summary>Read a slide</summary>

```python
from analysis.tplib import load_tplib

library = load_tplib("guitar.tplib")
print(library["meta"].get("format_version"))
for slide in library["slide"]:
    print(slide["interval_st"], slide["dur_s"], slide["curve_ctrl"])
```

</details>
