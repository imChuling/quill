# `.tplib`: articulation library format, version 1

A `.tplib` file stores the articulations of the spectral (L0) instrument: how its notes
start, slide, join and strum. It is separate from the note-level behavior library
(`behavior_library_format.md`), which feeds the retrieval renderer.

An articulation library holds **control curves that can be retargeted, not audio slices**.
That is the difference from a sampler. A slide is stored as a normalized curve that can be
stretched to any interval and duration, and a strum is stored as per-string time offsets
that can be applied to any chord. Libraries can be shared and combined.

## Container

`.tplib` = **ZIP** with two members:
```
manifest.json   # structure + scalars + strings (human-readable)
arrays.npz      # all float32 arrays (numpy compressed)
```
The manifest refers to arrays in `arrays.npz` by `"key"` strings. Keeping structure and data apart makes a read followed by a write lossless.

## Contents

```python
ArticulationLibrary = {
  "pluck":  [ {"rms_bucket": 0|1|2, "grain": float32[2646]} ],     # 60ms@44.1k transient residual, three velocity buckets
  "slide":  [ {"interval_st": float, "dur_s": float,
               "curve_ctrl": float32[8]} ],                        # normalized spline g(τ)∈[0,1] (normalized by interval and duration)
  "legato": [ {"amp_curve": float32[25], "tilt_curve": float32[25]} ],  # ±50ms@250Hz transition curves
  "strum":  [ {"offsets_ms": float32[N], "direction": "up"|"down"} ],   # string-order offset vector + direction
  "sustain": TimbreSnapshot,                                       # timbre snapshot reference (embedded, self-contained)
  "meta":   {"instrument_guess": str, "source": str,
             "stats": {pluck,slide,legato,strum counts}, "format_version": 1}
}
```

### Field semantics
- **pluck.grain**: the residual of a pluck transient, played back as a grain (Roads 2001). `rms_bucket` picks one of three grains by velocity.
- **slide.curve_ctrl**: the normalized shape g(τ) ∈ [0, 1] of a slide, where τ is the fraction of its duration. The synthesizer
  retargets it to any start pitch, interval and duration with `f0 = f0_start · 2^(g(t/T) · interval / 12)`. Velocity sets the slide speed.
- **legato.amp_curve / tilt_curve**: amplitude and brightness over the ±50 ms around a legato join (250 Hz, 25 points).
- **strum.offsets_ms**: the onset of each string relative to the first, in milliseconds. `direction` is up or down. Applies to any chord.
- **sustain**: the timbre (`TimbreSnapshot`: f0_ref, H_env[60, T], N_env[40, T], attack_res[2646], and optional partial
  frequencies and vibrato). It is independent of the articulations, so a timbre from one library can be combined with the
  articulations of another.

## Reading and writing
```python
from analysis.tplib import build_library, save_tplib, load_tplib

lib = build_library(labeled_events, y, sr, sustain_snapshot=snap)
save_tplib("guitar.tplib", lib)  # lossless round trip
lib2 = load_tplib("guitar.tplib")
```
The loader fills missing fields with defaults and ignores unknown keys, so older and newer files both load. `format_version` records the version.

## Conventions
- Arrays are always `float32`. Scalars and strings go in `manifest.json` (UTF-8).
- Times are in seconds (`dur_s`) or milliseconds (`offsets_ms`). Intervals are in semitones (`interval_st`).
- The default sample rate is 44,100 Hz. The `sustain` snapshot carries its own sample rate.
- The timbre and the articulations may come from different `.tplib` files, as long as each is valid on its own.
