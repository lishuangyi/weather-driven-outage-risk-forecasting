# Re-fitting the v1 ensemble from public data

The frozen v1.0.0 ensemble ([MODEL.md](MODEL.md)) was trained with experiment code and caches that are not part of
this repository; the caches were deleted ([TRAINING_INVENTORY.md](TRAINING_INVENTORY.md)). This page describes a
training chain that rebuilds every member of that ensemble from the published inputs with the recovered recipes:

```
public inputs → training tables → 14 re-fitted members → configs/inference_refit_v1.json → infer.py → scores
```

**Goal.** A runnable, repeatable chain that rebuilds the members of the v1 ensemble from public data. **Not a goal:**
numerical identity with the frozen weights. The training-time weather snapshot of 2022–2024 and the training
software versions were not recovered, so the re-fitted members give different outputs from the frozen ones (measured
below). The frozen v1.0.0 stays the reference model; the re-fit is a separate, versioned configuration.

## Run it

```bash
make setup-cuda && source .venv/bin/activate                 # uv: pinned CUDA 12.8 closure in .venv
python scripts/download_artifacts.py training full-2025      # 2022-2024 inputs (weather of all 40 counties) + 2025
python scripts/download_artifacts.py training-40c            # 40-county outages, radar, denominators (release v1.3.0)
# or build them from the outputs of the data pipeline (DATA.md):
for y in 2022 2023 2024; do
  python data_pipeline/assemble_inputs.py --training --start $y-01-01 --end $((y+1))-01-01 --outages-from $((y-1))-01-01 \
    --outages <work>/eaglei_counts_$((y-1)).parquet <work>/eaglei_counts_$y.parquet --radar <work>/radar_series_$y.parquet \
    --out data/training/training_$y
done
make refit                                                    # = bash scripts/refit_v1.sh
python infer.py --input-dir data/inputs/input_2025_full --output out/refit_2025.csv --config configs/inference_refit_v1.json
```

The `training-40c` asset (99 MB, with a `NOTICE.md` of sources and licences) belongs to release v1.3.0. CPU users can
download the re-fitted models instead of fitting them (`download_artifacts.py refit-models`). `make refit` needs a CUDA GPU (6 GB was enough; the GRU fits peaked at 2 GB), about 9 GB of RAM
and 10 GB of disk. On an i7-9750H with an RTX 2060 the 18 tables took 46 min and the 14 fits 42–46 min (80 min in one cold run).
Table and fit steps write a JSON receipt (rows, seconds, peak memory, SHA-256) and are skipped when their receipt
exists, so an interrupted run resumes; skipping does not re-check the output files. Export runs every time.

| Step | What it does | Code |
|---|---|---|
| training inputs | 40-county EAGLE-I counts from 1 January of the previous year, MRMS county statistics, the 40 denominators of `configs/inference.json` | `data_pipeline/assemble_inputs.py --training` |
| tables | 6 training tables per year (Task A main, full-path, input dropout, GRU sequences; Task B main, GRU sequences) with the feature code of inference and the training-time semantics recovered from the archived code | `training.ensemble table` |
| members | 14 fits: 5 Task A boosters, 2 GRUs, the Task B joint tree, 5 Task B no-radar families (116 boosters), climatology | `training.ensemble fit` |
| export | copies the new model files to `models/refit-v1/` and writes `configs/inference_refit_v1.json` with their SHA-256; members, blend weights, routing and the pinned constants are inherited from `configs/inference.json`, never re-selected | `training.ensemble export` |

Recipes, the recovered training-time semantics and every assumption are in
[`configs/reproduction.json`](../configs/reproduction.json). Training labels are 2022–2024 only; 2025 is never read
by the chain.

## Determinism

Two builds in separate work directories, each fitting all 14 members, gave byte-identical training tables (18/18) and
exported model files (126/126); the configurations are identical after normalising the model-directory path
([`artifacts/reproduction/refit_v1_lock.json`](../artifacts/reproduction/refit_v1_lock.json)).
Both builds resumed some tables from earlier invocations, so all 18 tables were then built once more in a fresh
directory in one invocation: every SHA-256 matched (46 min, peak 4.8 GB RAM).
A cold run then started from a fresh clone (commit `26ac0e3`) with a new virtual environment from
`requirements/cuda.txt`, the `training-40c` archive and an empty work directory: `make refit` took 80 min (peak
8.5 GB RAM) and reproduced all 18 tables, all 126 model files and the committed `configs/inference_refit_v1.json`
byte for byte; lint, tests and the SQL smoke test passed.
Stack: NVIDIA driver 621.40, CUDA 12.8, xgboost 3.4.1, torch 2.11.0+cu128, cupy 14.2.0, Python 3.12.13 under WSL2.
Release 1.3.1 (environments built with uv, code split into modules) was checked the same way, with two more cold
runs from fresh clones, each with an empty work directory: commit `12baa9d` (v1.3.0) in a uv environment with
uv's Python 3.12.15, and commit `db039a6` (1.3.1 layout) set up by `make setup-cuda`. Each reproduced all 18
tables, all 126 model files and the configuration committed at its own commit byte for byte (the two differ only
in the description string). The 1.3.1 run: `make refit` 88 min, peak 8.4 GB RAM; lint, the tests (111 passed,
1 skipped) and the SQL smoke test passed.
Other GPUs, drivers or package versions were not checked and may give slightly different models.

## What matches the frozen ensemble exactly

Values that depend only on the training rows and labels, recomputed by the chain and compared with the frozen
artifacts:

- the stored `base_score` intercept of every re-fitted booster;
- the two Task A Q95 mixture levels and the 7 tail constants of the Task B no-radar ladders (recomputed; the Q95
  cut-off itself is inherited from `configs/inference.json`); every numeric constant of the exported configuration
  equals `configs/inference.json`;
- the Task B climatology (3,171,148 training targets, largest difference 0.0);
- the normaliser of the GRU state inputs.

## Member diagnostics (2024, a training year)

Eight members compared with their frozen weights on their filtered 2024 training rows of the 40 counties
([`artifacts/reproduction/member_diagnostics_2024.json`](../artifacts/reproduction/member_diagnostics_2024.json)).
2024 is in the training data of both, so this measures in-sample output agreement; it says nothing about
generalization.

| Member | Rows | Correlation | Mean \|Δ\| | 99th pct \|Δ\| | Max \|Δ\| |
|---|---:|---:|---:|---:|---:|
| Task A joint tree | 499,493 | 0.9957 | 9.1e-5 | 1.4e-3 | 0.015 |
| Task A GRU | 499,493 | 1.0000 | 1.4e-5 | 3.0e-4 | 0.0075 |
| Task A Q95 member (probability) | 499,493 | 0.9957 | 0.011 | 0.073 | 0.26 |
| Task A no-radar fallback | 499,493 | 0.9955 | 9.2e-5 | 1.4e-3 | 0.014 |
| Task A no-weather fallback | 499,493 | 0.9828 | 2.4e-4 | 2.9e-3 | 1.14 |
| Task A no-history fallback | 499,493 | 0.9956 | 6.7e-5 | 8.7e-4 | 0.0091 |
| Task B joint tree | 1,056,812 | 0.9983 | 6.1e-5 | 9.3e-4 | 0.012 |
| Task B GRU | 1,056,812 | 0.9994 | 1.1e-4 | 1.5e-3 | 0.13 |

Δ is the member output on its own scale: outage share before clipping for the boosters, the clipped share for the
GRUs, the classifier probability for the Q95 member. The registered member gates (`configs/reproduction.json`:
largest Δ ≤ 1e-6, largest change of an architecture risk ≤ 0.001) are not met: every largest Δ exceeds 1e-6, and for
the five boosters with a risk comparison the largest risk change is 0.78–0.98 (99th percentile 0.12–0.22). The gates
are diagnostics, not acceptance criteria. The no-weather fallback predicts a log-ratio to persistence, so a small
change of the ratio on a large persistence value gives its largest Δ of 1.14. Not compared output by output: the five
Task B no-radar families (their tail constants match) and the climatology (exact match above).

**Why they differ.** One documented difference is the weather: the published 2022–2024 weather was assembled on
2026-11-10, after the models were fitted. Where checked, the outage history, radar and GRU history agree with training
(normalisers and fingerprints above), but 6,744 of 8,021 split thresholds of the Task A joint tree are found among
the rebuilt cut points, and the mean weather-run age on the Task A GRU training rows is 0.9 % higher in the re-fit.
The training software versions are also unknown.
Assumptions A1, A2, A3 and A5 in `configs/reproduction.json` list everything that was supplied rather than recovered.

## Route diagnostics (2024, in-sample)

`scripts/route_diagnostics.py` runs both configurations through `infer.py`'s pipeline on the 2024 inputs (a training
year of both), records the path every request actually took, and scores both ensembles and persistence on the same
requests. Removing one input table (predictions without it, scoring still on the full truth) forces each fallback
route ([`artifacts/reproduction/route_diagnostics_2024*.json`](../artifacts/reproduction/)). The two configurations
differ only in model paths and hashes: features, clipping, weights and routing are identical, and every request took
the same route under both.

| Input | Route | Task A re-fit / frozen / persistence | Task B re-fit / frozen / persistence |
|---|---|---:|---:|
| complete | main | 70.06 / 70.17 / 49.75 | 78.09 / 78.08 / 69.56 |
| without radar | no-radar | 69.90 / 69.90 / 49.75 | 78.40 / 78.36 / 69.56 |
| without weather | Task A no-weather; Task B main | 54.20 / 53.93 / 49.75 | 73.74 / 73.83 / 69.56 |
| without outage history | no-history | 42.54 / 42.65 / 49.75 | 24.73 / 24.73 / 69.56 |

Persistence is scored from the full input, so it keeps the outage history that the "without outage history" run
lacks. On the main route the Task A gap is at the longer leads (1–6 h: +0.08; 7–24 h: −0.12; 25–48 h: −0.16), and
0.44 % of Task A requests (1,337) fall on the other side of risk 0.5. Every route of the re-fit scores within 0.3
points of the frozen route; no route stands out, so no implementation error was found. These are in-sample numbers
and do not test generalization.

## Ensemble on 2025 (one locked run)

Pre-registered in `configs/reproduction.json` (`replay_2025`) and run once, after the re-fit was locked (commit
`2dbbc78`, member diagnostics added in `10b9626`, the commit the replay ran at): `infer.py` on the full-year 2025 inputs with each configuration, then
`python -m outage_forecast.training.ensemble replay` (`outage_forecast.reproduce` until 1.3.0), which scores both files and persistence on the same request keys, truth
and evaluator. Intervals: paired block bootstrap, 7 consecutive issue days per block, drawn separately inside each
window segment, 2,000 resamples, seed 0, 95 % percentile interval, challenge score recomputed on every resample
([`artifacts/reproduction/replay_2025.json`](../artifacts/reproduction/replay_2025.json), with the SHA-256 of both
prediction files and of the inputs). In 1.3.1 the replay was rerun once with the same files, only to check the
new cohort digest: every score and interval matched this record, and only the six `cohort_sha256` values were
replaced (the old ones hashed memory addresses; see `cohort_sha256_note` in the record).

| Window (role in the development of v1.0.0) | Task | Re-fit | Frozen | Persistence | Re-fit − frozen [95 % interval] | Re-fit − persistence | Frozen − persistence |
|---|---|---:|---:|---:|---:|---:|---:|
| 2025 full year | A | 54.56 | 54.88 | 43.92 | −0.32 [−0.68, +0.02] | +10.64 [+5.09, +15.72] | +10.96 [+5.47, +15.90] |
|  | B | 73.51 | 73.44 | 66.33 | +0.07 [−0.07, +0.26] | +7.18 [+5.28, +9.07] | +7.12 [+5.24, +8.99] |
| June–August 2025 (member and weight selection) | A | 54.06 | 54.45 | 38.69 | −0.38 [−1.15, +0.41] | +15.37 [+9.27, +22.28] | +15.76 [+10.04, +22.32] |
|  | B | 75.30 | 75.13 | 65.88 | +0.17 [−0.003, +0.30] | +9.42 [+7.01, +11.90] | +9.26 [+6.81, +11.74] |
| other 9 months (retrospective; January–May informed one fallback decision) | A | 54.67 | 55.00 | 46.92 | −0.32 [−0.67, −0.01] | +7.75 [+1.07, +13.56] | +8.08 [+1.44, +13.95] |
|  | B | 72.77 | 72.75 | 66.59 | +0.02 [−0.18, +0.27] | +6.18 [+4.36, +7.84] | +6.16 [+4.37, +7.77] |

- The frozen scores equal the published full-year-input benchmark at the displayed precision, and the frozen
  prediction file is byte-identical to an earlier run on the same input.
- **Task A**: the re-fit is 0.3–0.4 points below the frozen ensemble in every window; in the other 9 months the
  interval just excludes zero. **Task B**: point estimates within ±0.2 points; every interval includes zero (in
  June–August only just).
- The diagnostic tolerance registered beforehand (|score difference| ≤ 0.05 per task) is met only for Task B in the
  other 9 months. It was a diagnostic, not an acceptance criterion; the difference is reported, not tuned away.
- Both ensembles beat persistence by similar margins in every window.
- The replay is retrospective for both ensembles. The re-fit used 2022–2024 labels only, but inherits the members and
  weights that v1 selected on June–August 2025 and a fallback decision informed by January–May 2025; no window of
  2025 is an independent test.

## Status

| Item | Status |
|---|---|
| every member and fallback route re-fitted by the chain | done (14 members, 126 files) |
| two builds give the same artifacts | done, on one machine and stack |
| member diagnostics against the frozen weights | reported above |
| ensemble scores on 2025, one locked run | reported above |
| numerical identity with the frozen weights | not reached; not a goal (training-time weather not recovered) |
| run from a clean checkout | cold runs in fresh clones (pip and uv environments) reproduced every file; inputs and re-fitted models published in release v1.3.0 |
