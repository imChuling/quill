# Listening study records

The ISMIR paper reports the second study (v2). The [results and scoring notes](../../docs/research.md#listening-study) cover the interim analysis, two invalid responses and the glass trials. The [earlier pilot](surviving_records.md) contributed no observations to the published totals.

| File | Contents |
|---|---|
| [Study plan](prereg_v2.md) | Questions, hypotheses and planned tests |
| [Stimulus key](study_v2_manifest.json) | Reference and candidate IDs for each trial |
| [Response codes](raw_codes_v2.txt) | One submission per line |
| [Main responses](responses_main_v2.csv) · [Matching responses](responses_abx_v2.csv) | Decoded responses by participant and question |
| [Analysis](analyze_study_v2.py) · [Statistics](listening_stats_v2.json) | Script and published scoring output |

From the repository root, run `python eval/listening/analyze_study_v2.py`. It reads the raw codes and stimulus key, then rewrites the statistics file. The CSVs are provided for inspection. The study audio is not included.
