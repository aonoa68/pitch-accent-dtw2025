# v2 materials: phrase-level measure and end-point test

Code, derived data and results for the manuscript

> Placing speakers on the Tokyo–Kansai pitch-accent gradient: a phrase-level,
> speaker-normalized acoustic measure evaluated on a transitional dialect community and on
> Tokyo-type and Kansai-type speakers

## Layout

| Folder | Contents |
| --- | --- |
| `code/` | Analysis scripts and `items.json` (phrase list with high/low descriptions for the four varieties). `place_items.py` computes phrase-level DTW distances, `norm_scores.py` / `znorm_new.py` apply the reference-wise score normalization, `endpoint_test.py` runs the end-point test (`--seed 0`), `baselines_recorded*.py` compute the baselines, `norm_scores_sens.py` and `run_tilt_sens_20261210.sh` run the sensitivity analyses. |
| `data/alignments/` | Forced alignments (phrase start/end times and scores) for the 68 Kashiwabara speakers, the author's four renditions, and the 14 newly recorded speakers. |
| `data/f0_contours/` | Extracted F0 contours (one array per recording). |
| `results/` | Per-speaker scores and summary tables: main analysis (`results_znorm_track`), end-point test (`results_endpoint`), recorded-reference baselines (`results_recorded_refs`), unnormalized scores (`results_znorm_none`), and sensitivity analyses (`results_znorm_sens_*`, `results_endpoint_tilt*`). |
| `logs/` | Run logs for the analyses reported in the paper. |

## Speaker identifiers

Kashiwabara recordings are identified by a session code (e.g. `100_181029_0276`); newly
recorded speakers by `TK01`–`TK03` and `TK05`–`TK08` (seven Tokyo-type speakers) and
`KS01`–`KS07` (seven Kansai-type speakers); the
author's renditions by `tokyo`, `kansai`, `tarui`, `kagoshima`. No file in this release
contains participant names.

## Not included

Raw recordings, questionnaire responses and per-speaker metadata are not released, to
protect participant privacy. wav2vec 2.0 embedding caches are omitted because of their
size; they can be regenerated from audio with the baseline scripts.

## Paths

The scripts expect the project root in the variable `ROOT` (set to `.` here) and the audio
folders given by their command-line options; the audio itself is not part of this release.
