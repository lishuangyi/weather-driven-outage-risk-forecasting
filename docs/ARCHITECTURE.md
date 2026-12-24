# Architecture

The package `src/outage_forecast` is built from small modules, each with one job and a narrow interface. Inference
runs input tables → features → tasks (model members, blend, fallbacks) → output. Training, evaluation and reporting
sit beside it and reuse the same feature code. This page maps the modules and shows how to swap or inspect each
part. The tests in `tests/test_modules.py` run the swaps shown below.

![System overview: public archives, data pipeline, input tables, inference, DuckDB warehouse, XGBoost baseline, evaluation](assets/diagram-system-overview.png)

## Inference

```
input directory ──read_inputs──▶ InputTables ──forecast()──────────────────────────────▶ assembled frame ──write──▶ CSV
 (CSV / Parquet)    inputs.py     requests, mcc,   │  pipeline.py                         output.assemble   output.py
                                  outages,         │
                                  weather, radar   ├─ features/  history, base frame, weather, radar
                                                   ├─ tasks/     task_a, task_b: members → blend → fallback routes
                                                   ├─ models/    ModelBackend (default ModelStore): boosters, GRUs
                                                   └─ diagnostics.Diagnostics: routes, coverage, member outputs
```

| Module | Responsibility | Interface |
|---|---|---|
| `config.py` | runtime configuration (`configs/inference*.json`): feature schemas, member files and weights, fallback routes, model SHA-256 | `Config.load(path, verify_models=True)` |
| `inputs.py` | read and validate the five input tables; times to UTC seconds; request keys kept as given | `read_inputs(dir, config) -> InputTables`; `InputError` (exit code 2) |
| `features/history.py` | outage history visible at the issue time; history, event and GRU sequence inputs | `OutageHistory`, `history_features`, `event_features`, `raw_sequence` |
| `features/base.py` | native frame: one row per (county, issue, native lead) with calendar, MCC, county and history columns | `native_frame(task, groups, history, mcc, config)` |
| `features/weather.py`, `features/radar.py` | weather run selection and derived columns; radar exposure | `select_weather`, `task_b_weather`, `RadarSeries.exposure` |
| `features/task_a.py` | Task A assembly shared by inference and the re-fit tables | `weather_frames`, `group_features`, `group_columns` |
| `models/store.py` | load the model files of a configuration once; evaluate boosters and GRU networks | `ModelBackend` protocol: `tree(path, x, rounds)`, `gru(task, frame, raw, lead_step, leads, q95)`; `ModelStore` |
| `models/matrix.py`, `sequence.py`, `networks.py`, `tree_heads.py` | float32 model inputs; GRU sequence packing; GRU architecture; Task B tree-family heads | used by the store and the tasks |
| `tasks/task_a.py`, `tasks/task_b.py` | members of a task, blend weights, per-row fallback routes | `predict_native(frame, tables, history, radar, models, config, diag) -> NativePrediction` |
| `output.py` | native predictions → one row per request (Task B +5/+10 min anchors), risk, formatting | `assemble(...)`, `submission(frame)`, `write(frame, path)` |
| `pipeline.py` | orchestration | `forecast(tables, config, device, models=, diag=)`, `run(input_dir, output, ...)` |
| `diagnostics.py` | observation only: the route of every native row, input coverage, optional member outputs | `Diagnostics(keep_members=False)` |
| `cli.py`, `infer.py` | command line: argument checks, cache directories, atomic output | `python infer.py --input-dir … --output …` |

The ensemble is fixed by its configuration: members, weights, fallbacks and file hashes all live in
`configs/inference.json` (frozen v1.0.0) or `configs/inference_refit_v1.json` (re-fit). The code has no member
registry. A task module holds the order of the blend and the precedence of its fallbacks.

## Training, evaluation and reporting

| Module | Responsibility |
|---|---|
| `training/ensemble/` | training of the v1 ensemble from the public inputs and its recorded recipes (`python -m outage_forecast.training.ensemble`, `make refit`): `recipes` (profile), `tables` (training tables), `trees`, `gru`, `families` (fits and comparisons), `export` (runtime configuration), `replay` (locked comparison with the frozen ensemble), `cli` |
| `training/reference.py`, `training/workflow.py` | reference trainer on the DuckDB training table (`gold.*` views, not the Python inference features); `workflow` prepares point-in-time features and as-of labels and evaluates predictions (`prepare`, `evaluate`) |
| `warehouse.py` + `sql/` | DuckDB warehouse: bronze/silver/gold layers, quality checks, the official scorer |
| `evaluation.py`, `metrics.py`, `calibration.py`, `alerts.py` | paired block bootstrap, challenge score, event probability, alert replay |
| `provenance.py`, `run_report.py` | input and prediction digests; the versioned run report and the tables in the docs |

## Swapping and inspecting parts

**Input source.** Anything that builds a valid `InputTables` can feed the models, e.g. tables read from a database
or a subset of requests. Build it with the same columns and types as `inputs.read_inputs`. That function is the
reference: requests keep their raw key strings next to the parsed fields, times are UTC seconds and missing
outage or weather tables are empty frames.

```python
from pathlib import Path

import polars as pl

from outage_forecast.config import Config
from outage_forecast.inputs import read_inputs
from outage_forecast.pipeline import forecast

config = Config.load()
tables = read_inputs(Path('data/inputs/input_2025'), config)
tables.requests = tables.requests.filter(pl.col('county') == '48201')     # e.g. one county
frame = forecast(tables, config, 'cpu')
```

**Model files.** To use other model files, write a configuration that points at them. Copy
`configs/inference.json`, change `path` / `weights` / `normalizer` / `checkpoint` and their `sha256` fields (the
Task A GRU has separate weights and normalizer files, the Task B GRU one checkpoint), and keep the feature schema of
each member. `Config.load` refuses a file whose hash differs. `python infer.py --config <file>` selects the
configuration, and `python -m outage_forecast.training.ensemble export` writes one for newly fitted files.

**Model backend.** `forecast(..., models=backend)` replaces how members are evaluated (on the backend's own
device). A backend has `device`,
`tree(path, x, rounds=None)` and `gru(task, frame, raw, lead_step, leads, q95)`, and returns float32 arrays aligned
with the input rows. Typical uses are a stub that returns constants in a test, a wrapper that records or perturbs
member inputs, or another runtime. `tests/test_modules.py` wraps `ModelStore` with a recorder and checks that the
output stays byte-identical.

**Routes and member outputs.**

```python
from outage_forecast.diagnostics import Diagnostics

diag = Diagnostics(keep_members=True)            # one collector per run
frame = forecast(tables, config, 'cpu', diag=diag)
diag.routes['A']              # county, issue, lead_minutes, route (main | main_no_radar | no_weather | no_history)
diag.members['A']['gru']      # county, issue, lead_minutes, value: the member's output before blending
diag.members['B']['joint_tree']
```

Members are recorded on the rows they were evaluated on, in their own dtype and scale. For example, the Task B
joint tree runs only on rows with radar, while the radar-free tree system runs on the others.
`scripts/route_diagnostics.py` uses the routes to score each path.

**Output.** `forecast` returns the assembled frame: request columns, `p` (float64) and the two formatted output
columns. `output.submission(frame)` gives the seven submission columns; write them to any format. `output.write`
writes the challenge CSV.

## Invariants kept by every change

- Byte-identical predictions for the same inputs, configuration, device and wheels. Golden checks: the fixture CSV
  with each input missing in turn, the 2025 predictions of both configurations, and `make refit` from a fresh clone
  (18 table hashes, 126 model files, the exported configuration).
- No look-ahead: features use only records available at the issue time (`tests/test_no_lookahead.py`,
  [TEMPORAL_CORRECTNESS.md](TEMPORAL_CORRECTNESS.md)).
- Inference reads only the package and the input directory, writes only the output file, and needs no network.
