# Roadmap

| Stage | Content | Status |
|---|---|---|
| 1. Release | cleaned package, pinned artifacts with checksums, CPU quick start, tests (end-to-end, no-lookahead, input validation, metric), CI | done (v1.0.0) |
| 2. SQL / DuckDB | point-in-time feature and evaluation database: `bronze` (Parquet views) → `silver` (typed observations with revisions, forecast runs, quality checks) → `gold` (issue-level features, labels, scored cases). `ASOF JOIN` for the as-of lookups, SQL labels for both tasks, the challenge metric in SQL, and parity tests against the Python features and scorer | done ([SQL.md](SQL.md)) |
| 3. Reference training | `outage_forecast.training.reference`: training table built in SQL (`gold.examples`), one XGBoost model per task, chronological split (2022 fit / 2023 selection by the challenge score / 2024 test / 2025 final), purging at the boundaries, compared with persistence and the frozen ensemble | done ([TRAINING.md](TRAINING.md)) |
| 4. Write-up | [model card](MODEL_CARD.md), [results](RESULTS.md), [temporal correctness](TEMPORAL_CORRECTNESS.md), [missing inputs](MISSING_INPUTS.md), model diagrams (`docs/diagrams/`) | done |
| 5. Correctness round (2026-12) | training labels as of each cut-off (`gold.labels_as_of`), also for the event-probability fit; SQL latest value and lags over all visible history; SQL checks of MCC, request counties, shared `predicted_x` and the risk mapping; Task B +5/+10 minute label note; weather flag and routing levels documented; alert analysis renamed fixed-threshold replay; analyses bound to their predictions and inputs; lint over the whole repository; validation protocol locked in `configs/protocol.json` | done (code and tests); effect on published numbers checked in the locked batch below |
| 6. Training inventory and route | static inventory of the original training assets; route chosen 2026-12-01: re-fit the v1 members from public data, numerical identity not a goal | inventory drafted (under review); route chosen |
| 6a. Re-fit of v1 | `make refit`: 14 members from the public 2022–2024 inputs, identical files from two builds on one machine, member diagnostics on 2024, one pre-registered 2025 replay against the frozen ensemble ([REPRODUCTION.md](REPRODUCTION.md)) | done; release v1.3.0 (40-county training inputs, re-fitted models) |
| 7. Command chain (generalization phase) | `prepare → fit → predict → evaluate` with explicit inputs and windows; `fit` runs without 2025 inputs or outer truth; training-data manifest | planned |
| 8. Experiments, generalization (locked protocol) | Task A event-state features; 5 vs 40 training counties; threshold event-probability head; small tuning and a LightGBM control; optional: quantiles, sequence model, availability stress test | planned |
| 9. Locked replay batch (2025, retrospective) | one retrospective replay of 2025 with new candidates, the frozen v1.0.0 control and the full regression after the fixes (fixed input snapshot and request set); calibration, alert and bootstrap analyses rerun with bindings; a fixed-budget alert replay (same rolling 30-day cap per county for every method) | planned |

**2025 is consumed.** It selected the v1 members and weights (June–August), informed a fallback decision
(January–May), scored the reference trainer and the re-fit replay. Results on 2025 are retrospective from now on; new
candidates need a test window named in advance and not used in development. **The blind test window of the
generalization round is calendar 2026** (named 2026-12-02, `configs/protocol.json`, `sealed.independent_test_2026`):
no 2026 outage, weather or radar data is read until every candidate and the evaluation are committed; then it is
scored once.
