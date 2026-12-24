# Weather-Driven Power-Outage Risk Forecasting for AI Data Centers

[![CI](https://github.com/lishuangyi/weather-driven-outage-risk-forecasting/actions/workflows/ci.yml/badge.svg)](https://github.com/lishuangyi/weather-driven-outage-risk-forecasting/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![uv](https://img.shields.io/badge/env-uv-blueviolet)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**Will the power go out in the next 48 hours?** This project forecasts the share of customers without power in five
US counties, and turns each forecast into a power-supply risk for AI data centers. It began as a team entry to Huawei
Tech Arena 2026, which took **3rd place** 🥉.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme-storm-dark.svg">
  <img src="docs/assets/readme-storm-light.svg" alt="Share of customers without power in Wayne County (Detroit), 26 to 29 June 2025: the forecast issued on 27 June rises above the data-center risk thresholds but peaks at 0.35%, while the observed peak is 2.6%" width="100%">
</picture>

*One selected storm: Wayne County (Detroit), June 2025. The forecast issued about a day before the peak (orange)
already rises into the risk band (yellow), but underestimates how bad the storm gets.*

**Does it beat "nothing will change"?** Yes, on both tasks:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme-scores-dark.svg">
  <img src="docs/assets/readme-scores-light.svg" alt="Challenge score on 2025 data, no-change forecast vs this model. 48 hours ahead: 38.69 vs 54.45 in June to August and 46.92 vs 55.00 in the other nine months. 6 hours ahead: 65.88 vs 75.13 and 66.59 vs 72.75" width="100%">
</picture>

These are local scores computed with the challenge formula, not certified by the organisers.
[Details and uncertainty](#results)

**In short**

- **Inputs, all public:** EAGLE-I outage records, NOAA HRRR weather forecasts and NOAA MRMS radar
- **Model:** a GRU network blended with XGBoost trees, using only data available at forecast time
- **Output:** hourly forecasts for 48 hours (Task A), 5-minute forecasts for 6 hours (Task B), and a risk for four
  data-center power architectures (ARC01–ARC04)
- **Data years:** 2022–2024 for training, 2025 for selection and retrospective evaluation, 2026 sealed and not read
- **Run it:** release v1.3.1 with published weights. [Install](#install), then `make models data predict`

**Contents:** [How it works](#how-the-forecaster-works) · [Install](#install) · [Project layout](#project-layout) ·
[Use](#use) · [Results](#results) · [Scoring](#how-the-score-is-computed) ·
[Reproducibility](#reproducibility-and-tests) · [Limitations](#limitations) · [Data and licence](#data-sources-and-licence)

## How the forecaster works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme-flow-dark.svg">
  <img src="docs/assets/readme-flow-light.svg" alt="Outage history, weather forecasts and storm radar feed a GRU network and XGBoost trees; their blend gives outage forecasts for 48 hours and 6 hours, and each forecast becomes a supply risk for four power architectures" width="100%">
</picture>

The 48-hour blend also includes a small classifier for extreme values (the Q95 tail below). The data pipeline, the SQL
warehouse and the baseline are drawn in [ARCHITECTURE](docs/ARCHITECTURE.md).

Every feature at issue time T reads only rows that were available by T. The ensemble has two families of models:

- a GRU network, over the last 7 days of outage history and the weather forecast at each lead;
- XGBoost Tweedie trees, over point-in-time lag, rolling, event, weather and radar features.

On the main route, the member predictions are blended with fixed weights:

```math
\begin{aligned}
\hat x_A &= \mathrm{clip}\left( 0.4\, \text{GRU} + 0.4\, \text{tree} + 0.2\, \text{Q95 tail},\ 0,\ 1 \right) \\
\hat x_B &= \mathrm{clip}\left( 0.5\, \text{tree} + 0.5\, \text{GRU},\ 0,\ 1 \right)
\end{aligned}
```

Missing inputs change the route ([MISSING_INPUTS](docs/MISSING_INPUTS.md)):

- missing radar swaps the tree member for a radar-free one;
- missing outage history selects a separate model for each task;
- missing weather selects a weather-free Task A tree for the affected leads. Task B keeps its members and passes
  the missing weather values.

The ensemble predicts Task B on 15-minute leads:

- a later 5-minute lead holds the value of the 15-minute lead at or below it;
- the +5 and +10 min leads use the persistence observation, or the +15 min forecast when there is none. These two
  leads count in the pooled score.

The XGBoost baseline (see [Results](#results)) instead predicts every requested lead directly.

[MODEL](docs/MODEL.md) describes every member, and [ARCHITECTURE](docs/ARCHITECTURE.md) maps the code.

## Install

You need Linux or WSL2, `git`, `make`, `curl` and [uv](https://docs.astral.sh/uv/). If Python 3.12 is missing, uv installs
it.

```bash
# 1. uv, once per machine; then open a new shell
curl -LsSf https://astral.sh/uv/install.sh | sh
uv --version

# 2. the code and a CPU environment in .venv (requirements/cpu.txt + editable install)
git clone https://github.com/lishuangyi/weather-driven-outage-risk-forecasting.git
cd weather-driven-outage-risk-forecasting
make setup
```

Other setups:

- **GPU (training, `make refit`, faster inference):** `make setup-cuda` installs the CUDA 12.8 closure,
  `requirements/cuda.txt`. The CUDA libraries come as wheels, so a compatible NVIDIA driver is the only system
  requirement. `make refit` needs this setup.
- **Another interpreter:** `make setup PY=/path/to/python3.12` installs into that interpreter. Every make target
  uses `.venv/bin/python` when it exists, or `PY` when you give it.
- **Without uv:** with Python 3.12 and pip, run `python3.12 -m venv .venv`, then `make setup-pip PY=.venv/bin/python`.
  This installs the CPU closure with pip.

The make targets run without activating the environment. To call `python` yourself, run
`source .venv/bin/activate` first.

### Run the 2025 summer forecast

```bash
make models data   # model weights (39 MB) + June–August 2025 inputs (75 MB)
make predict       # out/predictions.csv: 618,240 forecasts, about 1 min on CPU
make warehouse     # out/warehouse.duckdb: features, labels, checks, scores
make test          # test suite on the 2-day fixture in tests/fixtures
make demo          # one-week demo: out/demo/summary.html (docs/DEMO.md)
```

Release assets are downloaded over HTTPS, or with the GitHub CLI when it is installed. Each file is checked against
the SHA-256 recorded in `artifacts/release_v*.json`. [Use](#use) shows how to forecast your own inputs.

<!-- run-report:package-score -->
Scored on this package alone, the forecasts reach Task A **54.52** vs 38.82 and Task B **75.13** vs 65.88 (persistence). The June–August numbers in [Results](#results) use the full-year inputs; the package truth ends on 31 August, so the two can differ slightly.
<!-- /run-report:package-score -->

## Project layout

```
infer.py                  command-line entry point: an input directory in, the seven-column forecast CSV out
Makefile                  setup, download, predict, refit, train, report, test: every workflow in one place
src/outage_forecast/
  inputs.py               reads and validates the five input tables
  features/               point-in-time features: outage history, calendar, weather, radar
  tasks/                  Task A and Task B: members, fixed blend weights, fallback routes
  models/                 model backend: loads boosters and GRU networks once and evaluates them
  output.py               forecasts → one row per request, architecture risk, CSV
  pipeline.py             forecast(): inputs → features → tasks → output
  diagnostics.py          route of every row, input coverage, member outputs
  training/ensemble/      retrains the ensemble from public data (make refit)
  training/reference.py   XGBoost baseline on the SQL training table (make train)
  warehouse.py            builds and queries the DuckDB warehouse in sql/
  metrics.py              challenge score; evaluation.py, calibration.py, alerts.py: bootstrap and analyses
  run_report.py           versioned run report and the generated results in the docs
sql/                      DuckDB: bronze → silver → gold features and labels, scoring, events, analysis queries
configs/                  runtime configurations (members, weights, fallbacks, model SHA-256), benchmark spec, protocol
artifacts/                release manifests, run report, bootstrap and analysis results, retraining records
models/                   downloaded or locally fitted model files (not in git)
data/                     downloaded or rebuilt input tables (not in git)
requirements/             pinned dependency closures: cpu, cuda, dev, data, notebook
data_pipeline/            builds input tables from EAGLE-I, HRRR, MRMS and Census county polygons
scripts/                  asset download, retraining driver, figures, fixture and release builders
demo/, notebooks/         one-week demo with a summary page; notebook front end
tests/                    pytest suite and the 2-day fixture
docs/                     model, data, SQL, training, results, reproduction, model card; diagrams/ (figure generator)
```

## Use

### Forecast your own inputs

```bash
python infer.py --input-dir path/to/inputs --output out/my_forecast.csv     # or: outage-forecast with the same flags
```

An input directory holds five tables, each in Parquet or CSV ([DATA](docs/DATA.md) lists the columns):

- `requests/forecast_requests`: what to forecast, as `task_id, architecture_id, county_fips, issue_time,
  target_time`. Required.
- `mcc/MCC`: customers served per county. Required, and must match the configured denominators.
- `eaglei/eaglei_outages`: outage history.
- `weather/weather_forecasts`: HRRR county statistics.
- `radar/mrms_county_series`: radar exposure.

Requests must follow the configured grid:

- they must be for the five configured counties;
- Task A issues at 00:00 UTC, with hourly leads from +1 to +48 h;
- Task B issues at 00:00, 06:00, 12:00 and 18:00 UTC, with 5-minute leads from +5 to +360 min.

If the outage, weather or radar table is missing, the matching fallback route is used. An unreadable or incomplete
file, or a request off the grid, stops the run with exit code 2. Write the output outside the input directory.

The output has one row per request:

```
task_id,architecture_id,county_fips,issue_time,target_time,predicted_x,predicted_risk
A,ARC01,06037,2025-06-01T00:00:00Z,2025-06-01T01:00:00Z,0.00035717120044864714,0.071007497500805705
```

With a CUDA setup it runs on the GPU when one is available, and `--device cpu` or `--device cuda` forces the device.
`--config configs/inference_refit_v1.json` selects the retrained ensemble. Get its weights first, either with
`python scripts/download_artifacts.py refit-models` or by running `make refit`.

### From Python

```python
from pathlib import Path

from outage_forecast.config import Config
from outage_forecast.diagnostics import Diagnostics
from outage_forecast.inputs import read_inputs
from outage_forecast.output import submission
from outage_forecast.pipeline import forecast

config = Config.load()                                   # configs/inference.json, model hashes verified
tables = read_inputs(Path('data/inputs/input_2025'), config)
diag = Diagnostics(keep_members=True)                    # optional: routes and member outputs before blending
frame = forecast(tables, config, 'cpu', diag=diag)
Path('out').mkdir(exist_ok=True)
submission(frame).write_parquet('out/forecast.parquet')  # the seven output columns
diag.members['A']['gru']                                 # Task A GRU output per county, issue and lead
```

The input tables, the model backend (`models=`), the model files (a configuration file) and the output can each be
replaced ([ARCHITECTURE](docs/ARCHITECTURE.md)).

### Train and evaluate

- **Retrain the ensemble (GPU, about 1.5 h):**

  ```bash
  python scripts/download_artifacts.py training training-40c
  make refit
  ```

  It rebuilds all 14 members from the public 2022–2024 inputs with the recorded recipes. It then writes
  `configs/inference_refit_v1.json`. Cold runs from a fresh clone reproduced every model file byte for byte on the
  tested machine. The retrained weights differ from the published ones, because the weather inputs used at training time
  were not recovered ([REPRODUCTION](docs/REPRODUCTION.md)).
- **Train the XGBoost baseline from scratch (about 3 min on GPU):**

  ```bash
  python scripts/download_artifacts.py training full-2025
  make train
  ```

  It fits one XGBoost model per task on the SQL training table ([TRAINING](docs/TRAINING.md)).
- **Score any forecast file in SQL:**

  ```bash
  python -m outage_forecast.warehouse build --input-dir data/inputs/input_2025 --predictions out/predictions.csv
  python -m outage_forecast.warehouse query sql/analysis/model_vs_persistence.sql
  ```

  The first command builds a DuckDB warehouse and scores the file. The second runs one of the analysis queries in
  `sql/analysis/` ([SQL](docs/SQL.md)).
- **Paired bootstrap interval vs persistence:**

  ```bash
  python -m outage_forecast.evaluation --input-dir data/inputs/input_2025 --predictions out/predictions.csv
  ```

  `make bootstrap`, `make calibration` and `make alerts` run the 2025 analyses. They need the `full-2025` inputs and
  the full-year forecasts:

  ```bash
  python scripts/download_artifacts.py full-2025
  python infer.py --input-dir data/inputs/input_2025_full --output out/frozen_2025_full.csv
  ```
- **Regenerate the benchmarks:** `make report` re-scores every evaluation in `configs/benchmark.json`. It needs all
  the input and prediction files that the spec lists. It then regenerates the text blocks in this README and the
  tables in the docs. To redraw the README figures, run
  `python docs/diagrams/build_readme_figures.py --storm` after `make models data predict`.
- **Rebuild the inputs from the public archives:**

  ```bash
  uv pip install --python .venv/bin/python -r requirements/data.txt     # HRRR decoding also needs libblosc
  bash data_pipeline/build_inputs.sh --start 2025-06-01 --end 2025-09-01 --out data/inputs/input_2025_rebuilt
  ```

  A separate `--out` keeps the downloaded inputs intact. [data_pipeline/README.md](data_pipeline/README.md) and
  [DATA](docs/DATA.md) have the details.

## Results

These are local scores computed with the challenge formula described [below](#how-the-score-is-computed). The
challenge organisers have not certified them. Each score sits next to persistence, which holds the latest
observation, on the same requests. Each window's role in development is named, because a window used for selection
is not a test.

<!-- run-report:benchmarks -->
- **Ensemble** (GRU + XGBoost, trained on 2022–2024)
  - 2025-06-01 to 2025-08-31, member and weight selection: Task A **54.45** vs 38.69 · Task B **75.13** vs 65.88
  - the other 9 months of 2025, retrospective; January–May informed one fallback decision: Task A **55.00** vs 46.92 · Task B **72.75** vs 66.59
- **XGBoost baseline** (one model per task, trained from scratch)
  - 2024, chronological test (fit 2022–2023, selection on 2023): Task A **55.01** vs 49.75 · Task B **72.54** vs 69.56
  - all of 2025, retrospective (fit 2022–2024): Task A **44.30** vs 43.92 · Task B **68.87** vs 66.33
<!-- /run-report:benchmarks -->

January–May 2025 informed one decision: a fallback-routing change was rejected because of its January–May score.

**How sure are the gains?** The test is a paired bootstrap over blocks of 7 issue days on all of 2025, fixed in code
before it was run. It gives the score gain over persistence with its 95 % interval:

<!-- run-report:bootstrap-summary -->
- Ensemble, Task A: +11.0 [+5.6, +16.1]
- Ensemble, Task B: +7.1 [+5.2, +9.0]
- XGBoost baseline, Task A: +0.4 [−3.4, +3.9]
- XGBoost baseline, Task B: +2.5 [+1.8, +3.5]
<!-- /run-report:bootstrap-summary -->

The XGBoost baseline's Task A interval includes zero, so it cannot be told apart from persistence. On Task A it loses
to persistence in January–February 2025, during the multi-day Los Angeles wildfire outages. Event-state features for such events are
the first planned experiment ([ROADMAP](docs/ROADMAP.md)).

<!-- run-report:coverage-summary -->
Truth exists for 83.9 % (Task A) and 86.1 % (Task B) of the 2025 requests. Rockingham, NH is the exception at 24.8 % / 33.4 %, because its outage feed has long gaps.
<!-- /run-report:coverage-summary -->

The windows are defined by UTC issue time. Every number in this section comes from a versioned run report,
[artifacts/runs/benchmark.json](artifacts/runs/benchmark.json), and from the bootstrap files it links. The report
records the commit and the SHA-256 of every input, model and prediction file. The text blocks are generated from it,
and a test fails when they disagree. The score chart at the top reads the same
fields (`python docs/diagrams/build_readme_figures.py`).
[docs/RESULTS.md](docs/RESULTS.md) has the full breakdowns:

- by lead, county, architecture and month;
- robustness to missing or delayed inputs;
- calibration, event probability and an alert replay;
- an example storm.

## How the score is computed

Let $`u_c(t)`$ be the outage share of county $`c`$ at time $`t`$: customers out divided by customers served, using
final record revisions.

**Truth.**

- **Task A:** the mean of the four quarter-hour observations that end at the target time $`t`$ (formula below).
  Each of the four must be present and lie in [0, 1].
- **Task B:** the record at $`t`$ itself when there is one; a blank record stays missing. Otherwise it is the
  observation at the quarter hour at or before $`t`$, i.e. at $`15\,\text{min} \cdot \lfloor t / 15\,\text{min} \rfloor`$.

```math
x_c(t) = \frac{1}{4} \sum_{j=0}^{3} u_c(t - 15j\ \text{min}) \qquad \text{(Task A)}
```

**Risk of an architecture.** A logistic curve with $`k = 4000`$ maps a share $`x`$ to a risk for architecture
$`a`$:

```math
r_a(x) = \frac{1}{1 + e^{-k\,(x - x_{0,a})}}
```

The thresholds $`x_{0,a}`$ are 0.001 (ARC01), 0.00117 (ARC02), 0.00143 (ARC03) and 0.0016 (ARC04). The
implementation clips the exponent to ±700.

For request $`i`$, the true risk is $`r_i = r_{a_i}(x_i)`$ and the forecast risk is $`\hat r_i = r_{a_i}(\hat x_i)`$.
The request is an event when $`y_i = \mathbf{1}[r_i \ge 0.5]`$.

**Score.** Sort the distinct forecast risks $`q_1 > q_2 > \dots`$. At each threshold $`q_j`$, all requests with
$`\hat r_i \ge q_j`$ are flagged; tied risks form one threshold, as in scikit-learn. $`P_j`$ is the precision of the
flagged set and $`R_j`$ its recall, with $`R_0 = 0`$. Then:

```math
\begin{aligned}
\pi &= \frac1N \sum_i y_i \\
\mathrm{AP} &= \sum_j (R_j - R_{j-1})\,P_j \\
\mathrm{AUPRC}_{\text{norm}} &= \mathrm{clip}\left(\frac{\mathrm{AP} - \pi}{1 - \pi},\, 0,\, 1\right) \\
\mathrm{MAE} &= \frac1N \sum_i | \hat r_i - r_i | \\
\text{Score} &= 100 \left[ 0.75\, \mathrm{AUPRC}_{\text{norm}} + 0.25\, (1 - \mathrm{MAE}) \right]
\end{aligned}
```

**Cohort.** Each task is scored once per window. The score pools every county, architecture, issue time and lead
whose truth exists and lies in [0, 1], and the model and persistence are scored on the same rows. If the cohort holds
only one class, AP and the normalised AUPRC are set to 0. The score is implemented twice: in numpy
(`src/outage_forecast/metrics.py`) and in SQL (`sql/scoring/`). Tests check the two against each other and against
scikit-learn.

**Persistence** holds the latest usable quarter-hour outage share, observed and published by the issue time, at
every lead. It uses 0 when there is no history.

## Reproducibility and tests

- **Same inputs, same bytes.** For the same inputs, configuration, device and wheels, predictions are
  byte-identical. The release checks cover:
  - the fixture, with each input missing in turn;
  - the 2025 predictions of both configurations;
  - `make refit` from a fresh clone.
- **No look-ahead.** A forecast issued at T reads only data published by T. Tests change all later data and check
  that earlier forecasts stay identical. Training labels at a cut-off C use only revisions published before C
  ([TEMPORAL_CORRECTNESS](docs/TEMPORAL_CORRECTNESS.md)).
- **Two implementations of the data layer.** The DuckDB warehouse rebuilds the outage-history features, the labels
  and the score in SQL. Parity tests match it against the Python code.
- **CI runs on every push to `main` and on every pull request.** It sets up with uv and runs `ruff` and the SQL smoke
  test. It downloads the model weights and runs `pytest` on the fixture. CI skips full-window parity, because it needs the
  summer inputs and predictions. Full baseline training is the separate `make train` workflow.

## Limitations

- **Replay assumptions.** The archives do not record publication times, so availability times are assumed. With
  outage records 3 min late and weather runs 4 h late, the June–August 2025 package scores fall from 54.52 / 75.13 to
  49.77 / 72.97 ([DATA](docs/DATA.md)).
- **Scope.** The scope is five counties, one replay year for the ensemble and a fixed issue grid. Task B models the 15-minute
  series and does not resolve 5-minute dynamics.
- **Training of the published weights.** The published weights came from experiment code that is not included.
  `make refit` retrains the same ensemble from recorded recipes, but its weights are not identical to the published
  ones ([REPRODUCTION](docs/REPRODUCTION.md)).

## Data sources and licence

Every input is public. The released inputs and models are derived from:

- **[EAGLE-I county outage records v4](https://doi.org/10.6084/m9.figshare.24237376)**
  - Provider: Oak Ridge National Laboratory, CC BY 4.0 (© ORNL).
  - Use: outage history and truth.
  - Changes: aggregated to county × 15-minute counts, deduplicated, counties and years selected, converted to
    Parquet. Values are otherwise unchanged.
- **[NOAA HRRR](https://mesowest.utah.edu/html/hrrr/)**, from the HRRR-Zarr archive (`s3://hrrrzarr`)
  - Provider: NOAA and the University of Utah, public domain.
  - Use: county-polygon statistics of 14 forecast variables.
- **[NOAA MRMS](https://registry.opendata.aws/noaa-mrms-pds/)** composite reflectivity (`s3://noaa-mrms-pds`)
  - Provider: NOAA, public domain.
  - Use: county radar statistics every 10 minutes.
- **[US Census TIGER/Line 2025 counties](https://www2.census.gov/geo/tiger/TIGER2025/COUNTY/)**
  - Provider: US Census Bureau, public domain.
  - Use: aggregating the grids to counties. Not shipped.
- **Customer denominators of 40 counties**
  - Source: recorded constants of this project, in `configs/inference.json`.

The `training-40c` archive carries a `NOTICE.md` with the same credits. [DATA](docs/DATA.md) and
[DATA_LICENSES.csv](DATA_LICENSES.csv) have the details.

The code is under the [MIT licence](LICENSE). Code and models are by
[@lishuangyi](https://github.com/lishuangyi). The project started as an entry to Huawei TechArena 2026 (Topic 2,
Challenge 2). This repository is an independent, cleaned-up version and contains no challenge materials.

**Documentation:**

- results: [Model card](docs/MODEL_CARD.md) · [Results](docs/RESULTS.md);
- model and code: [Model](docs/MODEL.md) · [Architecture](docs/ARCHITECTURE.md) ·
  [Missing inputs](docs/MISSING_INPUTS.md) · [Temporal correctness](docs/TEMPORAL_CORRECTNESS.md);
- data and SQL: [Data](docs/DATA.md) · [SQL warehouse](docs/SQL.md);
- training and reproduction: [Training](docs/TRAINING.md) · [Reproduction](docs/REPRODUCTION.md);
- other: [Demo](docs/DEMO.md) · [Roadmap](docs/ROADMAP.md).
