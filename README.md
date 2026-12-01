# Weather-Driven Power-Outage Risk Forecasting for AI Data Centers

[![CI](https://github.com/lishuangyi/weather-driven-outage-risk-forecasting/actions/workflows/ci.yml/badge.svg)](https://github.com/lishuangyi/weather-driven-outage-risk-forecasting/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Forecasts the share of customers without power in five US counties, 48 hours ahead (hourly) and 6 hours ahead
(every 5 minutes). Each forecast is then mapped to a grid-supply risk score for four AI data-center power
architectures. All inputs are public: EAGLE-I outage records and NOAA HRRR weather forecasts and MRMS radar.

- **Point-in-time features.** A forecast issued at time T reads only data published by T. Tests enforce this by
  changing all later data.
- **Two implementations of the data layer.** Python (polars) for inference and DuckDB SQL (bronze → silver → gold)
  for features, labels, quality checks and scoring. Parity tests show that both give the same results.
- **Frozen ensemble.** GRU history network and XGBoost Tweedie trees, with fallback models when radar, weather or
  outage history is missing.
- **Reproducible.** Pinned dependencies, SHA-256-checked release artifacts, offline CPU inference and CI.

## Quick start

Requires Python 3.12 on Linux or WSL. Release assets are downloaded over HTTPS (or with the GitHub CLI when it is
installed) and checked against the SHA-256 in `artifacts/release_v1.0.0.json`.

```bash
git clone https://github.com/lishuangyi/weather-driven-outage-risk-forecasting.git
cd weather-driven-outage-risk-forecasting
make setup            # CPU environment: pinned requirements + editable install
make models data      # frozen models (39 MB) + June–August 2025 inputs (75 MB), SHA-256 verified
make test             # test suite on a 2-day input in tests/fixtures (13,440 requests)
make predict          # out/predictions.csv: 618,240 forecasts, about 1 min on CPU
make warehouse        # out/warehouse.duckdb: features, labels, quality checks, scores
```

## System overview

![System overview: public archives, data pipeline, input tables, inference, DuckDB warehouse, reference trainer, evaluation](docs/assets/diagram-system-overview.png)

The data pipeline turns the public archives into five county-level input tables. Each row keeps the time it became
available. Two paths read these tables:

- **Inference** runs the frozen ensemble and writes forecasts.
- **The DuckDB warehouse** builds point-in-time features and labels. Its training table feeds the reference trainer.

Both prediction paths are scored by the same SQL metric against the same truth and a persistence baseline.

## Model

Both tasks share one core: a GRU over the last 7 days of outages, and a joint XGBoost feature tree over outage
history, weather forecasts and radar.

![Shared core: GRU history network and joint feature tree](docs/assets/diagram-shared-core.png)

<details>
<summary><b>Task A</b>: three members, 48 hourly forecasts</summary>

![Task A: GRU, joint feature tree and Q95 tail member](docs/assets/diagram-task-a.png)
</details>

<details>
<summary><b>Task B</b>: two members on the 15-minute grid, held to 5-minute outputs</summary>

![Task B: joint Tweedie tree and GRU on a 15-minute grid](docs/assets/diagram-task-b.png)
</details>

Features, members and design choices are in [docs/MODEL.md](docs/MODEL.md). The fallback routes are in
[docs/MISSING_INPUTS.md](docs/MISSING_INPUTS.md).

## Benchmarks

These are local scores with the challenge formula: 100 × (0.75 × normalised AUPRC + 0.25 × (1 − MAE)) on the risk
scale, pooled over counties, architectures, issues and leads. They are not certified by the organisers. Persistence
holds the latest observation. Both are scored on one cohort: the requests with available truth (84–86 % of 2025; only
25–33 % for Rockingham, whose outage feed has long gaps).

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
loses to persistence on Task A in January–February 2025, during the multi-day Los Angeles wildfire outages. The
frozen ensemble's event features and GRU are built for exactly such events.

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
   - prediction files: duplicate, missing and extra keys or invalid values rejected; one cohort per score;
   - SQL against Python parity for the 30 history features, the labels and the scores;
   - the metric against scikit-learn;
   - the reference trainer's NULL handling, purging and output format;
   - the event probability (fitted map, fit cut-off) and the alert replay (onset rules, budget ties, one-to-one
     matching, alerts unchanged by later truth);
   - the run report on the fixture, and that every benchmark table in the docs matches the committed report.

Two checks need local data and are skipped in CI: full-window parity (June–August 2025) and the reference training run.

## Project structure

```
src/outage_forecast/   inference package; warehouse.py (SQL runner), reference.py (trainer), evaluation.py, calibration.py,
                       alerts.py, run_report.py
sql/                   bronze/ silver/ gold/ scoring/ events/ analysis/ (DuckDB)
configs/               runtime configuration (feature schemas, member weights, fallbacks, model SHA-256); benchmark spec
artifacts/             release manifest, run report, training report, bootstrap results
data_pipeline/         builds the input tables from HRRR, MRMS, EAGLE-I and Census polygons
demo/  notebooks/      demo runner with summary page; notebook front end
tests/                 pytest suite and 2-day fixture
docs/                  model, data, SQL, training, results, model card; diagrams/ (generator + HTML)
```

## Documentation

[Model card](docs/MODEL_CARD.md) · [Results](docs/RESULTS.md) · [Model](docs/MODEL.md) ·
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

Data: EAGLE-I (ORNL, CC BY 4.0), NOAA HRRR and MRMS (public domain), US Census TIGER/Line (public domain). See
[DATA_LICENSES.csv](DATA_LICENSES.csv). The code is licensed under the [MIT licence](LICENSE).
