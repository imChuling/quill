# Third-party dependencies and licenses

Quill's own code is released under CC BY-NC 4.0. This file lists what it
depends on and the terms that come with each part.

In short: the real-time core uses only permissively licensed libraries (BSD, MIT, Apache,
ISC), with no GPL code. The terms to watch are the research-only datasets and a few
pretrained models with non-commercial weights.

## Runtime libraries

| Dependency | License | Note |
|---|---|---|
| numpy, scipy | BSD-3 | |
| numba | BSD-2 | |
| librosa | ISC | |
| soundfile | BSD-3; the bundled libsndfile is LGPL-2.1 | linked dynamically, do not link statically |
| sounddevice | MIT (PortAudio, MIT) | |
| mido, python-rtmidi | MIT (RtMidi, MIT-like) | |
| pywebview | BSD-3 | |
| PyYAML | MIT | |
| React, ReactDOM 18.3.1 | MIT | bundled in `ui/web/vendor/` with their license text |
| Cormorant Garamond, Cormorant SC, Italianno, Spline Sans Mono | SIL OFL 1.1 | bundled in `ui/web/vendor/fonts/` with `OFL.txt` |
| torch, transformers, nnAudio | BSD, Apache-2.0, MIT | |

## Pretrained models

| Model | Used for | License |
|---|---|---|
| PESTO | f0 estimation in the capture path | code LGPL-3.0; used as an installed package, its code is not copied into this repository |
| basic-pitch | note transcription | Apache-2.0 |
| Demucs (htdemucs_6s) | optional stem separation before capture | code MIT; the weights were trained partly on research-only data such as MUSDB18, so use them for research and non-commercial work only |
| MERT-v1-95M | offline technique-classification probe, not part of the app | weights CC BY-NC 4.0 |
| MIDI-DDSP | evaluation baseline and teacher for the optional distillation model | Apache-2.0 |

## Datasets

None of these datasets is redistributed here.

| Dataset | Used for | License and terms |
|---|---|---|
| URMP | violin and trumpet DDSP models and behavior libraries | no standard license; registration and citation required; no terms for derived data, so the derived models and libraries are not published |
| decent\|SAMPLES Wine Glasses | glass DDSP model and behavior library (the paper's case study) | free sample library; its license does not clearly cover training, so the derived model and library are not published |
| GuitarSet | guitar DDSP model and behavior library | CC BY 4.0 |
| IDMT-SMT-Guitar, IDMT-SMT-Bass | technique-classification evaluation | non-commercial research only |
| TinySOL | timbre-fidelity evaluation | CC BY 4.0 |
| NSynth | timbre-fidelity evaluation | CC BY 4.0 |

No model or behavior library trained on these datasets is published; see
`checkpoints/MODEL_CARDS.md`.
