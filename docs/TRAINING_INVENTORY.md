# Training inventory of the frozen v1.0.0 ensemble

Reviewed by the owner on 2026-12-02 (written 2026-12-01, updated after the re-fit). Static inventory: files were listed, read and hashed; no original script was run or
imported, no serialized object was loaded, nothing was downloaded. "missing" means not found in the searched scope.

## Where the originals are

| Item | Location (relative to the original competition project, kept locally, not published) | Status |
|---|---|---|
| Frozen weights | `aidc/models/` (submission package) | **identical**: every weight file in this repo's `models/` has the same SHA-256 as the package (126 files; the package additionally holds five non-weight files: a README and Python code) |
| Training source | `archive/legacy_source_20261126.tar.zst` (24,803 source files; .py/.json/.md/... under 2 MB) | present; weights, Parquet, NumPy and checkpoints were **not** archived |
| Training working directory (feature matrices, caches, intermediate models; about 72 GB) | deleted on 2026-11-26 | **missing** |
| Cold backup of the project directory after that clean-up (1.97 GB) | outside WSL `$HOME` (Windows drive) | not inspected (outside the agreed search scope) |
| Searched scope | WSL `$HOME`, without symlinks, mounts, credentials, browser data and tool configuration | — |

## Data assets

| Asset | Found | Counties | Years | Notes |
|---|---|---|---|---|
| Inputs in the repo layout (`input_<year>_full`) | yes, byte-identical to the repo's `data/inputs` | outages, requests, radar, MCC: 5; weather: 40 | 2022–2025 | EAGLE-I from 1 December of the previous year |
| EAGLE-I 15-minute counts | yes (`data/pipeline_work/eaglei_counts_<year>.parquet`) | 40 | 2021–2025 | public build: deduplicated, `source_record_time = timestamp` |
| MRMS county radar series | yes (`data/pipeline_work/radar_series_<year>.parquet`) | 40 | 2022–2025 | |
| HRRR county statistics | yes (inside `input_<year>_full/weather`) | 40 | 2022–2025 | 00Z and previous-day 18Z runs |
| Customer denominators (MCC) | 5 in the inputs; **40 in `configs/inference.json` (`denominators`)** | 40 | — | the 35 neighbour values exist only as recorded constants; their source build is missing |
| Census TIGER county polygons | yes (`tl_2025_us_county.zip`) | all | 2025 | |
| Training feature matrices (`matrix('current00_48h', y)`, chunk `.x/.y.npy`, `exposure_<y>.parquet`, `matrices/B_<y>.parquet`) | **missing** | 40 | 2022–2024 | lived in the deleted working directory |

## Members

All members: labels 2022–2024 only, 40 training counties, fused with the fixed weights of `configs/inference.json`
(read, not re-selected). Members and weights were chosen on June–August 2025.

| Member | Training script (in the source archive) | Recipe as recorded | Missing |
|---|---|---|---|
| Task A joint tree (`task_a/joint_tree.ubj`, weight 0.4) | `experiments_st_tide/evaluation/a_jointtree_20261029/jointtree.py` (+ `a_multiwindow_20261014/mw.py`, `p2_lag.py`, `run_decay.py`, `event_features.py`, `radar_full.py`) | 226 columns (185 base + 12 lagavg + 9 ev + 20 full-year rx); label 1000 · min(y, 0.03); `reg:tweedie`, power 1.35; 600 rounds; `max_bin` 64; CUDA; all rows of 2022–2024 with finite truth and persistence; seed 42 delivered (8 seeds run) | feature matrices; exact row order of the cached chunks; package versions at fit time |
| Task A GRU (`task_a/gru/`, weight 0.4) | `a_gru_formal_20261027/agru_formal.py` (+ `recovery_gru_20261019/agru.py`, `bgru.py`, `a_multiwindow_20261014/nn_mw.py`) | 7 days of 15-min history (240 × 6) + 11 event-state values; AdamW lr 8e-4, weight decay 1e-4, batch 128, fp16; loss smooth-L1 on log1p(y / 1e-4) + 0.55 × count loss, masked; severity-weighted sampling 1 + 2·[≥ Q95] + 3·[≥ Q99]; epoch 1; deterministic; normaliser fitted on the fit years; seed 42 | training tensors; normaliser fit rows (only the saved `normalizer.npz`) |
| Task A Q95 member (`task_a/q95_tail.ubj`, weight 0.2) | `a_q95_20261023/q95.py` (+ `a_bottleneck_20261022/a0.py`) | `binary:logistic` on 1[truth ≥ Q95]; mixture (1 − p95)·μ0 + p95·μ1 with μ0, μ1 = mean of min(truth, 0.03) below / at or above Q95 on the fit rows; Q95 = 0.000819, μ0 = 0.000167, μ1 = 0.00573 (recorded) | feature matrices; Q95 estimation rows |
| Task A no-radar fallback (`fallback_no_radar_event_tree.ubj`) | `a_rejudge_20261017/cap030_ev.py` via `fit_candidate` (the frozen SHA-256 matches its archived receipt) | 185 combined + 9 event columns, path features on complete paths before the training filter, `winsor_03` Tweedie, 600 rounds, one GPU matrix | — |
| Task A no-weather fallback (`fallback_no_weather.ubj`) | `fit_candidate` call `loss_current00_48h_log_ratio`; every argument and the training-matrix hashes in the archived `models/<name>/model.json` | 150 `base` features, pseudo-Huber (slope 1) on log((truth + 1e-4) / (persistence + 1e-4)), 325 rounds | the calling line (its arguments are in the receipt) |
| Task A no-history fallback (`fallback_no_history.ubj`) | `fit_candidate` call `missing_input_dropout`; receipt in the archived `models/<name>/model.json` | 185 combined features; per (county, issue) weather and history inputs dropped with probability 0.25 each (numpy `default_rng(20261006 + year)` over the sorted keys) before the path features; `winsor_02` Tweedie, 325 rounds | the calling line (its arguments are in the receipt) |
| Task B joint tree (`task_b/joint_tree_tweedie.ubj`, weight 0.5) | `b_jointtree_20261029/train.py` (+ `radar_20261019/b_rxladder.py`, `b_multiwindow_20261016/bmw.py`) | 192 columns (150 base + 22 process + 20 full-year rx); label 1000 · min(x, 0.03); `reg:tweedie` 1.35; 600 rounds; eta 0.05, depth 6, min_child_weight 5, subsample 0.9, colsample 0.9, `max_bin` 64; CUDA; native leads 15–360 min; 40 counties; seeds 42–44 run | feature matrices |
| Task B GRU (`task_b/gru.pt`, weight 0.5) | `b_gru_20261029` (`gru_plain`, epoch 8) | same family as the Task A GRU; checkpoint carries schema and normalisers | training tensors |
| Task B no-radar fallback (5 families, 116 boosters) | `radar_20261019/b_rxladder.py` (ladders, summer-only radar) and `b_multiwindow_20261016/bmw.py` (levels), both via `score_push_20261012/b_heads.fit_family`; members in `ablation_weakvars_20261013.MEMBERS` | ladder: 6 rise-exceedance heads, fall gate, fall severity, tail constant; level: 10 level-exceedance heads; shared40 or the 8-county region; 180 rounds (long-lead ladder 300, leads 180-360 min, process features) | feature matrices |
| Task B no-history fallback (climatology JSON) | recipe in the white paper (section 5.3); the frozen file records its 3,171,148 training targets | mean and median of the training truth per official county and UTC target month; the median is used | build script (simple to rebuild) |

Software at fit time: missing (no lock file of the training environment was archived; the inference lock files are).

## Feature equivalence

- **Historical check.** The project white paper (`web/task-ab/index.html`, section 5) records that the features
  computed at inference were checked value by value against the offline training features (radar exposure within
  2e-13 for A and B; Task B history sequence, GRU 7-day history and event state bit-identical). The inference feature
  code in this repository is that code, so it rebuilds training tables from pinned inputs using the recovered recipes.
- **Current snapshot.** The published 2022-2024 inputs were assembled on 2026-11-10, after the models were fitted. On
  the rebuilt tables the outage history, radar, event state and GRU history agree with training (frozen thresholds,
  normalisers and fingerprints), but the weather differs on a subset of rows (for example, the mean weather-run age
  on the Task A GRU training rows is 0.9 % higher in the re-fit).

## Assessment

- **Recipes**: recovered for every member and fallback, from the archived source, the archived training receipts
  (`models/<name>/model.json`, which record every argument and the training-matrix hashes) and the white paper. The
  scripts depend on a deep chain of experiment modules with hard-coded absolute paths, so they are re-implemented in
  `src/outage_forecast/training/ensemble/` (`src/outage_forecast/reproduce.py` until 1.3.0), recipe by recipe (`configs/reproduction.json`).
- **Data**: the 40-county inputs needed to rebuild the training tables exist (outage counts, radar, weather,
  denominators); the 35 neighbour denominators are kept as the constants pinned in `configs/inference.json`.
- **Not recovered**: the cached training tables themselves, the training-time weather snapshot of 2022-2024, the
  training environment versions, and the derivation of the neighbour denominators.
- **Consequence**: the members are re-fitted from the published inputs with the recovered recipes. Fingerprints of the
  training rows match the frozen artifacts exactly (label means, mixture levels, tail constants, climatology,
  normalisers of the history inputs); the published weather differs on a subset of rows, so re-fitted members are
  close to, but not identical with, the frozen ones. See `docs/REPRODUCTION.md`.
