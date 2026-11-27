# Listening study data

Every listening-study number in the paper comes from the files in this directory, and
`analyze_study_v2.py` recomputes all of them.

The paper reports the **v2 study** (N=19), run under a preregistration
written before any answers were collected ([`prereg_v2.md`](prereg_v2.md)). An earlier
pilot (v1) is described in [`surviving_records.md`](surviving_records.md); its numbers are
not used in the paper.

## Design

- One self-contained HTML page with embedded audio, built by `tools/build_study_v2.py`.
- Each participant enters a two-digit ID, which seeds the question order and the A/B
  positions, so every participant hears a different order.
- At the end the page shows an answer code. Participants sent it back, and
  `tools/decode_study_v2.py` decodes it into the anonymous CSVs below.
- Part 1 has six questions (M1 to M6): forced choices and one naturalness rating. Part 2 is
  a cross-instrument ABX test with eight trials (X1 to X8). The full list, the hypothesized
  directions and the statistical plan are in `prereg_v2.md`.

## Files

| File | Contents |
|---|---|
| `prereg_v2.md` | preregistration, fixed before data collection |
| `study_v2_manifest.json` | which audio file each question and trial uses |
| `raw_codes_v2.txt` | the answer codes as received, one line per participant |
| `responses_main_v2.csv` | Part 1 answers: `participant_id, qid, response` |
| `responses_abx_v2.csv` | Part 2 answers: `participant_id, trial_id, response` (`match`, `nonmatch` or `unsure`) |
| `analyze_study_v2.py` | statistics exactly as preregistered |
| `listening_stats_v2.json` | the script's output, one entry per number in the paper |
| `analyze_listening.py` | analysis script for the v1 pilot format, kept for reference |

The CSVs keep only anonymous IDs. There are no names, contact details or response times.

## Results

| Question | Result |
|---|---|
| M1: retrieved behavior vs no behavior, which sounds more like a real performance | 19/19 chose retrieved behavior |
| M2: with articulation labels vs all plain, which is more expressive | 18/19 chose labeled |
| M3: parametric behavior model vs retrieval, which is more natural (exploratory) | 16/19 chose parametric (two-sided p = 0.004) |
| M4: violin vs guitar behavior on the same violin timbre | 19/19 heard a difference |
| M5: naturalness, Quill vs MIDI-DDSP (1 to 5, different melodies) | median 4 vs 5 (Wilcoxon p < 0.001) |
| M6: violin vs glass behavior on the glass timbre | 17/19 heard a difference |
| X1 to X6: cross-instrument ABX, violin, trumpet and guitar | 109/114 correct; each trial significant after Bonferroni correction |
| X7, X8: cross-instrument ABX with glass, reported separately | 16/19 and 15/19; X8 not significant |

One-sided binomial tests unless noted. No `unsure` answers were given in the ABX.

## Recompute

```bash
python eval/listening/analyze_study_v2.py
```
