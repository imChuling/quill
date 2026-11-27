# v1 pilot: what survives and why it is not used

The paper's listening results come from the v2 study (N=19); see [`README.md`](README.md).
This file records the earlier v1 pilot and explains why its numbers were replaced.

## Why v1 was replaced

v1 was run in early August 2026 with a fixed stimulus order for every participant and no
per-participant randomization. Per-participant answers were not kept, only summary counts,
so most of its statistics cannot be audited. v2 fixed both problems: each participant got
an independent random order, and every answer is stored in this directory. v2 replaced the
v1 numbers in the paper entirely. Some v2 participants also took part in v1, which the
paper discloses.

## What survives from v1

**Main test (N=13).** Summary counts only:

| Question | Result |
|---|---|
| Q1: retrieved behavior vs no behavior | 13/13 chose retrieved behavior |
| Q2: labeled vs all plain | 11/13 chose labeled |
| Q3: parametric model vs retrieval | 8/13 (no clear preference) |
| Q4: cross-instrument behavior | 13/13 heard a difference |
| Q5: naturalness | Quill 3.9/5, MIDI-DDSP 4.5/5 |

Eight of the 13 participants had formal musical training (reported verbally at the time).

**ABX (N=18, 6 trials each).** 108 answers, 1 `unsure` excluded, 98 of 107 correct
(91.6%). Per-trial and per-participant answers were not kept.

## Lesson

The v1 summaries pointed the same way as v2, but without per-participant data they could
not support per-trial or per-listener claims. The v2 study keeps every answer,
randomizes per participant and fixed its analysis plan before collecting data.
`analyze_listening.py` holds the v1 data format for reference.
