# Quill Behavior Library Format (v1.0)

A behavior library is an `.npz` file that records how each note in a set of recordings was played. Each note is stored as four 48-frame trajectories (pitch, energy, brightness, noise), a 6-dimensional context vector used to find it again, and an optional articulation label. A renderer looks up a similar note for each note of a new score and uses its trajectories as control signals.

## File structure

| Key | Shape | Dtype | Description |
|---|---|---|---|
| `trajectories` | `(N, 4, 48)` | float32 | Performance trajectories, time-normalized to 48 frames per note |
| `features` | `(N, 6)` or `(N, 7)` | float32 | Context vectors for nearest-neighbor retrieval |
| `confidence` | `(N, 4)` | float32 | Per-dimension confidence from 0 to 1, from extraction quality |
| `meta` | scalar | str (JSON) | Per-note metadata as JSON array |
| `traj_keys` | `(4,)` | str | Trajectory dimension names: `['pitch', 'energy', 'brightness', 'noise']` |
| `format_version` | scalar | str | `"1.0"` |
| `fps` | scalar | int32 | Frame rate: `250` (frames correspond to 4 ms each at playback) |
| `source` | scalar | str | Dataset or recording source description |
| `license` | scalar | str | License terms |
| `traj_units` | `(4,)` | str | Units per trajectory dimension |

## Trajectory dimensions

| Dim | Key | Unit | Description |
|---|---|---|---|
| 0 | `pitch` | cents from median | Micro-pitch deviation (vibrato, drift, scoop) |
| 1 | `energy` | log-RMS minus note median | Loudness envelope shape (attack, decay, sustain). Natural log, so 1 unit is about 8.7 dB. Files store the unit name `z_score` for historical reasons; the values are not standardized |
| 2 | `brightness` | log2 residual | Spectral centroid deviation from expected |
| 3 | `noise` | log10 residual | Spectral flatness deviation from expected |

All trajectories are time-normalized to 48 frames regardless of note duration. At playback, they are linearly interpolated to the actual note length at 250 fps.

## Context features (6-D or 7-D)

| Idx | Name | Description |
|---|---|---|
| 0 | `midi` | MIDI pitch (fractional, from pYIN) |
| 1 | `dur` | Duration in seconds |
| 2 | `prev_gap` | Gap before this note (seconds; 1.0 if first note) |
| 3 | `next_gap` | Gap after this note (seconds; 1.0 if last note) |
| 4 | `is_first` | 1.0 if first note in phrase, else 0.0 |
| 5 | `is_last` | 1.0 if last note in phrase, else 0.0 |
| 6 | `art` | Articulation label (optional; 0=plain, 1=vibrato, 2=slide) |

Retrieval uses Euclidean distance on the feature vector. When `art` is present (7-D), it conditions retrieval to the same-label pool.

## Articulation labels

Labels are assigned by rules on each note's 48-point pitch curve (cents), checked in this order:

| Condition | Label |
|---|---|
| pitch confidence below 0.5, or pitch range under 30 cents | plain (0) |
| net change from the first to the last 4 points above 60 cents and above 60% of the range | slide (2) |
| four or more changes of direction | vibrato (1) |
| range of 80 cents or more | slide (2) |
| otherwise | plain (0) |

The same rules are used for every library (`tools/extract_style.py`, `tools/extract_trajectories_urmp.py`). They are not human-verified. The 30-cent range threshold suits bowed vibrato; mild vibrato can be labeled plain.

## Per-note metadata (JSON)

Each entry in the `meta` JSON array contains:

| Field | Type | Description |
|---|---|---|
| `track`, `track_id` or `src` | str | Source recording identifier (the key name differs between libraries) |
| `note_idx` | int | Note index within the track |
| `midi` | float | Detected MIDI pitch |
| `dur` | float | Duration in seconds |
| `art` | int | Articulation label (0/1/2); may be absent |

## Loading example

```python
import numpy as np

lib = np.load("my_library.npz", allow_pickle=True)  # a library you have built
assert str(lib["format_version"]) == "1.0"

trajs = lib["trajectories"]   # (N, 4, 48)
feats = lib["features"]       # (N, 7)
fps = int(lib["fps"])          # 250

# Get the pitch trajectory of note 5
pitch_cents = trajs[5, 0, :]  # 48 frames, cents from median

# Stretch to actual note duration
import json
meta = json.loads(str(lib["meta"]))
dur = meta[5]["dur"]
n_frames = int(dur * fps)
pitch_stretched = np.interp(
    np.linspace(0, 1, n_frames),
    np.linspace(0, 1, 48),
    pitch_cents,
)
```

## Distribution of the bundled libraries

None of the libraries used in the paper is published. `checkpoints/MODEL_CARDS.md` gives
the reason for each. To build your own, use `tools/extract_style.py` on your recordings,
`tools/extract_guitarset_trajectories.py` for GuitarSet, or
`tools/extract_trajectories_urmp.py` for a registered URMP download.

## Playback

See `tools/behavior_player.py` for a minimal player that takes a score (MIDI pitch, duration, articulation) and a library, retrieves matching trajectories by nearest-neighbor lookup, and outputs 250 fps control signals: f0 in Hz and a standardized log-loudness curve.
