# Weather-Driven Power-Outage Risk Forecasting for AI Data Centers

[![CI](https://github.com/lishuangyi/weather-driven-outage-risk-forecasting/actions/workflows/ci.yml/badge.svg)](https://github.com/lishuangyi/weather-driven-outage-risk-forecasting/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Forecasts the share of customers without power in five US counties, 48 hours ahead (hourly, Task A) and 6 hours
ahead (every 5 minutes, Task B), and maps each forecast to a grid-supply risk score for four AI data-center power
architectures. All inputs are public: EAGLE-I outage records, NOAA HRRR weather forecasts and MRMS radar.

Local scores with the challenge formula (pooled over counties, architectures, issues and leads; not certified by the
organisers), next to persistence, which holds the latest observation, on the same requests:

<!-- run-report:benchmarks -->
| Model | Data window | Role of the window in development | Task A model / persistence | Task B model / persistence |
|---|---|---|---:|---:|
| Frozen ensemble | 2022–2024 | training | — | — |
| Frozen ensemble | 2025-06-01 to 2025-08-31 | member and weight selection | 54.45 / 38.69 | 75.13 / 65.88 |
| Frozen ensemble | the other 9 months of 2025 | retrospective; January–May informed one fallback decision¹ | 55.00 / 46.92 | 72.75 / 66.59 |
| Reference trainer² | 2024 | chronological test (fit 2022–2023, selection on 2023) | 55.01 / 49.75 | 72.54 / 69.56 |
| Reference trainer² | all of 2025 | retrospective (fit 2022–2024) | 44.30 / 43.92 | 68.87 / 66.33 |
<!-- /run-report:benchmarks -->

¹ January–May 2025 informed one decision: we rejected a fallback-routing change because of its January–May score.
² One XGBoost model per task, trained from scratch on the SQL training table ([TRAINING.md](docs/TRAINING.md)). It
loses to persistence on Task A in January–February 2025, during the multi-day Los Angeles wildfire outages; its
Task A margin over persistence for the year, +0.4, has a 95 % interval of [−3.4, +3.9]. Event-state features for
such multi-day events are the first planned experiment ([docs/ROADMAP.md](docs/ROADMAP.md)).

![System overview: public archives, data pipeline, input tables, inference, DuckDB warehouse, reference trainer, evaluation](docs/assets/diagram-system-overview.png)

## Quick start (CPU)

Runs on Linux or WSL with [uv](https://docs.astral.sh/uv/), which also installs Python 3.12 when it is missing.
Release assets are downloaded over HTTPS (or with the GitHub CLI when it is installed) and checked against the
SHA-256 in `artifacts/release_v1.0.0.json`.

```bash
git clone https://github.com/lishuangyi/weather-driven-outage-risk-forecasting.git
cd weather-driven-outage-risk-forecasting
make setup            # .venv with uv: pinned CPU requirements + editable install (make setup-cuda for a GPU)
make models data      # frozen models (39 MB) + June–August 2025 inputs (75 MB), SHA-256 verified
make test             # test suite on a 2-day input in tests/fixtures (13,440 requests)
make predict          # out/predictions.csv: 618,240 forecasts, about 1 min on CPU
make warehouse        # out/warehouse.duckdb: features, labels, quality checks, scores
```

The make targets use `.venv/bin/python` when it exists. The pinned dependency closures are `requirements/cpu.txt`
and `requirements/cuda.txt` (CUDA 12.8 wheels; the NVIDIA driver is the only system requirement). Without uv,
`make setup-pip` installs the CPU closure with pip into the active Python 3.12.

Three entry points:

- **Frozen inference** (`make predict`, `infer.py`): the v1.0.0 ensemble, a GRU history network and XGBoost Tweedie
  trees with fallbacks for missing radar, weather or outage history ([docs/MODEL.md](docs/MODEL.md),
  [docs/MISSING_INPUTS.md](docs/MISSING_INPUTS.md)). Its outputs are reproducible from the released weights; the
  experiment code that trained it is not included.
- **Re-fit of the v1 ensemble** (`make refit`, GPU): rebuilds all 14 members from the public 2022–2024 inputs with
  the recovered recipes and writes `configs/inference_refit_v1.json` (inputs: `download_artifacts.py training
  training-40c`). Repeated builds, including a cold run from a fresh clone, gave byte-identical models on one
  machine. Its outputs differ from the frozen weights (the training-time weather was not recovered); in a
  retrospective 2025 replay it scores 54.56 / 73.51 against 54.88 / 73.44 for the frozen ensemble, whose members and
  weights it inherits ([docs/REPRODUCTION.md](docs/REPRODUCTION.md)).
- **Training from scratch** (`make train`): the reference trainer, one XGBoost model per task on the SQL training
  table ([docs/TRAINING.md](docs/TRAINING.md)).

## What the repository shows

- **Point-in-time features.** A forecast issued at time T reads only data published by T; tests change all later
  data and check that earlier forecasts stay identical. Training labels at a cut-off C use only revisions published
  before C ([docs/TEMPORAL_CORRECTNESS.md](docs/TEMPORAL_CORRECTNESS.md)).
- **A second, SQL implementation of the data layer.** DuckDB (bronze → silver → gold) builds features, labels,
  quality checks and the metric. Parity tests show that it matches the Python code on the 30 outage-history
  features, the labels and the scores. The reference trainer's weather and radar features are defined in SQL only.
- **Checked evaluation.** One cohort for model and persistence, prediction files checked against the request set
  and the risk mapping, paired block-bootstrap intervals, and generated tables bound to a versioned run report.

## Benchmarks

The score is 100 × (0.75 × normalised AUPRC + 0.25 × (1 − MAE)) on the risk scale. The cohort is the requests with
available truth: 84–86 % of 2025, and only 25–33 % for Rockingham, whose outage feed has long gaps.

Scores come from the full-year 2025 inputs, with windows defined by UTC issue time. On the June–August package used by
`make predict`, truth ends on 31 August, and the same forecasts score 54.52 / 38.82 and 75.13 / 65.88. All
breakdowns are in [docs/RESULTS.md](docs/RESULTS.md): by lead, county, architecture and month, plus robustness to
missing or delayed inputs, calibration, coverage, uncertainty, and an example storm. The tables are generated from a
versioned run report that records the commit, the SHA-256 of every input, model and prediction file, the seeds and the
machine ([artifacts/runs/benchmark.json](artifacts/runs/benchmark.json)).

**Uncertainty.** We use a paired bootstrap over blocks of 7 issue days, with the analysis fixed in code before it was
run. On 2025 the frozen ensemble beats persistence:

<!-- run-report:bootstrap-summary -->
| | Score difference vs persistence, 95 % CI |
|---|---|
| Frozen ensemble, Task A | +11.0 [+5.6, +16.1] |
| Frozen ensemble, Task B | +7.1 [+5.2, +9.0] |
| Reference model, Task A | +0.4 [−3.4, +3.9] |
| Reference model, Task B | +2.5 [+1.8, +3.5] |
<!-- /run-report:bootstrap-summary -->

The reference model's Task A interval includes zero, so it cannot be told apart from persistence.

**Beyond the challenge score.** Two analyses were fixed in code before they were run, then fitted on June–August
2025 and replayed on September–December:

- **Event probability.** A separate calibrated event probability improves the Brier score of Task A. It does not
  improve Task B.
- **Fixed-threshold alert replay.** With summer cutoffs for a nominal 4 alerts per county per 30 days, the model and
  persistence each issued 2.7 in autumn. At that volume the model's alerts are right more often than persistence's,
  but its recall of new outages is not distinguishably higher (+4.3 points, 95 % interval [−0.5, +8.8]).

Details are in [RESULTS.md §11](docs/RESULTS.md#11-event-probability-and-fixed-threshold-alert-replay).

## Usage

With the environment active (`source .venv/bin/activate`):

| Task | Command |
|---|---|
| Forecast an input directory | `python infer.py --input-dir <dir> --output <file.csv>` |
| Build the SQL warehouse and score a forecast file | `python -m outage_forecast.warehouse build --input-dir <dir> --predictions <file.csv>` |
| Run an analysis query | `python -m outage_forecast.warehouse query sql/analysis/model_vs_persistence.sql` |
| Train the reference model | `python scripts/download_artifacts.py training full-2025 && make train` |
| Confidence interval vs persistence | `python -m outage_forecast.evaluation --input-dir <dir> --predictions <file.csv>` |
| Event probability and fixed-threshold alert replay | `make calibration alerts` (needs the full-year 2025 inputs and predictions) |
| Versioned run report of the benchmarks | `make report` (evaluations in `configs/benchmark.json`; tables in the docs are generated from it) |
| Demo with a summary page | `make demo` (see [docs/DEMO.md](docs/DEMO.md)) |
| Rebuild the inputs from public archives | `bash data_pipeline/build_inputs.sh --start 2025-06-01 --end 2025-09-01` (see [docs/DATA.md](docs/DATA.md)) |

Input tables are Parquet or CSV in the layout described in [docs/DATA.md](docs/DATA.md). A forecast file has one row
per request: `task_id, architecture_id, county_fips, issue_time, target_time, predicted_x, predicted_risk`.

## Testing and CI

On every push, GitHub Actions installs the CPU environment and runs these steps:

1. `ruff`.
2. `make sql-smoke`: builds the DuckDB warehouse on the 2-day fixture and scores the recorded predictions, with no
   model files present.
3. Downloads the frozen models.
4. `pytest` on the fixture. The tests cover:
   - end-to-end inference against recorded predictions;
   - no lookahead: later data leaves earlier forecasts and the SQL history, weather and radar features unchanged;
   - input validation;
   - atomic warehouse builds with a quality gate;
   - prediction files: duplicate, missing and extra keys, invalid values, a `predicted_x` that differs between
     architectures and a risk that does not follow the architecture mapping are rejected; one cohort per score;
   - official MCC values and request counties checked against the configuration;
   - SQL against Python parity for the 30 history features, the labels and the scores;
   - the metric against scikit-learn;
   - training labels as of a cut-off: later corrections, blank revisions and new 5-minute records leave the
     training set unchanged; the reference trainer's NULL handling and output format;
   - the event probability (fitted map, fit cut-off) and the alert replay (onset rules, budget ties, one-to-one
     matching, alerts unchanged by later truth);
   - the run report on the fixture, that every benchmark table in the docs matches the committed report, and that
     an analysis is rejected when its predictions or inputs were replaced after it ran.

Two checks need local data and are skipped in CI: full-window parity (June–August 2025) and the reference training run.

## Project structure

```
src/outage_forecast/   inputs.py → features/ → tasks/ (members, blend, fallbacks) → models/ (backend) → output.py, pipeline.py;
                       training/ (ensemble/, reference.py, workflow.py), warehouse.py (SQL), evaluation.py, calibration.py,
                       alerts.py, run_report.py (docs/ARCHITECTURE.md)
sql/                   bronze/ silver/ gold/ scoring/ events/ analysis/ (DuckDB)
configs/               runtime configuration (feature schemas, member weights, fallbacks, model SHA-256); benchmark spec
artifacts/             release manifest, run report, training report, bootstrap results
data_pipeline/         builds the input tables from HRRR, MRMS, EAGLE-I and Census polygons
demo/  notebooks/      demo runner with summary page; notebook front end
tests/                 pytest suite and 2-day fixture
docs/                  model, data, SQL, training, results, model card; diagrams/ (generator + HTML)
```

## Documentation

[Model card](docs/MODEL_CARD.md) · [Results](docs/RESULTS.md) · [Model](docs/MODEL.md) · [Architecture](docs/ARCHITECTURE.md) ·
[Temporal correctness](docs/TEMPORAL_CORRECTNESS.md) · [Missing inputs](docs/MISSING_INPUTS.md) ·
[SQL warehouse](docs/SQL.md) · [Training](docs/TRAINING.md) · [Data](docs/DATA.md) · [Demo](docs/DEMO.md) ·
[Roadmap](docs/ROADMAP.md)

## Limitations

- **Replay assumptions.** Publication times are assumed, because the archives do not record them. Delaying outage
  records by 3 min and weather runs by 4 h lowers the scores to 49.77 / 72.97.
- **Scope.** Five counties, one evaluation year, and a fixed issue grid. Task B models the 15-minute series and does
  not resolve 5-minute dynamics.
- **Training code.** The frozen weights come from experiment code that is not included. The reference trainer is the
  reproducible training path.

## Background, data and licence

This project started as my entry to Huawei TechArena 2026 (Topic 2, Challenge 2). This repository is an independent,
cleaned-up version, and no challenge materials are included. Code and models are by
[@lishuangyi](https://github.com/lishuangyi).

### Data sources

Every input is public. The released inputs and models are derived from these sources:

| Source | Provider and licence | Used for | In the release assets |
|---|---|---|---|
| [EAGLE-I county outage records v4](https://doi.org/10.6084/m9.figshare.24237376) | Oak Ridge National Laboratory, CC BY 4.0 (© ORNL) | outage history and truth | aggregated to county × 15-minute counts (input directories; `training-40c` for 40 counties) |
| [NOAA HRRR](https://mesowest.utah.edu/html/hrrr/) (HRRR-Zarr archive, `s3://hrrrzarr`) | NOAA / University of Utah, public domain | weather forecasts | county-polygon statistics of 14 variables |
| [NOAA MRMS](https://registry.opendata.aws/noaa-mrms-pds/) composite reflectivity (`s3://noaa-mrms-pds`) | NOAA, public domain | radar exposure | county frame statistics every 10 minutes |
| [US Census TIGER/Line 2025 counties](https://www2.census.gov/geo/tiger/TIGER2025/COUNTY/) | US Census Bureau, public domain | county polygons | not shipped; used to aggregate the grids |
| Customer denominators (40 counties) | recorded constants of this project (`configs/inference.json`) | outage share | `mcc` tables of the input directories and `training-40c` |

Changes to EAGLE-I: aggregation to county × 15-minute counts, deduplication, selection of counties and years,
Parquet conversion; values otherwise unchanged. The `training-40c` archive carries a `NOTICE.md` with the same
credits. Details: [docs/DATA.md](docs/DATA.md) and [DATA_LICENSES.csv](DATA_LICENSES.csv). The code is licensed
under the [MIT licence](LICENSE).
