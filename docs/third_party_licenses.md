# Third-party licenses

Quill uses [CC BY-NC 4.0](../LICENSE). The tables below summarize the terms recorded for external libraries, models and datasets. The release omits the study datasets and [trained assets](../checkpoints/MODEL_CARDS.md).

## Runtime libraries

| Dependency | License | Note |
|---|---|---|
| numpy, scipy | BSD-3 | |
| numba | BSD-2 | |
| librosa | ISC | |
| soundfile | BSD-3 (libsndfile LGPL-2.1) | Use dynamic linking for libsndfile |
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
| PESTO | Pitch estimation in the capture path | LGPL-3.0 code, installed separately |
| basic-pitch | note transcription | Apache-2.0 |
| Demucs (htdemucs_6s) | optional stem separation before capture | MIT code. Weights trained partly on research data including MUSDB18. Use for non-commercial research. |
| MERT-v1-95M | Offline technique classification | weights CC BY-NC 4.0 |
| MIDI-DDSP | evaluation baseline and teacher for the optional distillation model | Apache-2.0 |

## Datasets

| Dataset | Used for | License and terms |
|---|---|---|
| URMP | violin and trumpet DDSP models and behavior libraries | Registration and citation required. No standard license or explicit terms for derived data. |
| decent\|SAMPLES Wine Glasses | glass DDSP model and behavior library (the paper's case study) | Free samples. Training rights unclear. |
| GuitarSet | guitar DDSP model and behavior library | CC BY 4.0 |
| IDMT-SMT-Guitar, IDMT-SMT-Bass | technique-classification evaluation | non-commercial research only |
| TinySOL | timbre-fidelity evaluation | CC BY 4.0 |
| NSynth | timbre-fidelity evaluation | CC BY 4.0 |
