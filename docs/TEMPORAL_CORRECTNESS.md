# Temporal correctness

A forecast issued at time T may use only information that was available at T. Breaking this rule ("lookahead") is
the most common way a forecasting model looks better offline than it is. This project enforces the rule at three
levels: the data rule, the code, and tests that would fail if it were broken.

## The rule

A record counts at issue time T only if it was **observed and published** by T:

| Source | Observed by T | Published by T | Notes |
|---|---|---|---|
| EAGLE-I outages | `timestamp ≤ T` | `source_record_time ≤ T` | latest visible version per observation time; a blank latest version means missing, not the older value |
| HRRR weather | `model_run_time ≤ T` | `availability_time ≤ T` | latest visible run per target hour; Task A also averages the previous-day 18Z run |
| MRMS radar | frame time ≤ T | `availability_time ≤ T` | 24 h of frames before T |

Every target time is after T, but not every label is: Task B labels at +5 and +10 minutes fall back, when the
series has no record at the exact target time, to the 15-minute value at floor(target / 15 min), which is the
observation **at T itself**. The output step (`output.py`) answers these two leads with the latest observation
visible at T, so where that observation is the one at T the forecast equals the label. This is a property of the
label rule, not lookahead (the value is published by T); it is why the +5 and +10 minute leads are reported
separately from the native 15–360 minute leads (see [RESULTS.md](RESULTS.md)). Fixture regression evidence: on the
two-day test input, +5 and +10 minutes each have 140 scorable requests, and on all of them the predicted outage
share equals the label.

### Latest observation and lags

The latest value (`hist_latest_x`, the persistence forecast), its age and the lags are **as-of lookups over every
outage record visible at T**, however old: the latest usable observation on the 15-minute grid with
`timestamp ≤ T` and `source_record_time ≤ T` (for lag L, the latest one at or before T − L). A series whose last
record is four days old still has a latest value, with an age of 5,760 minutes. Rolling windows cover at most 24 h
and use only the records inside them. Python (`OutageHistory.at`) and SQL implement the same rule; the SQL keeps a
bounded per-issue view for the windows (`gold.visible_history`, default 3 days) and looks further back only for issues
whose view has nothing at or before T − 24 h (`gold.visible_before_lookback`), so the look-back changes no feature
(`tests/test_sql_parity.py::test_the_look_back_no_longer_changes_any_feature`). On the local 2022–2025 inputs no
series has a gap over 72 h, so the earlier 3-day bound changed no published number.

### Labels at a training cut-off

Training and selection sets with a cut-off C use the labels as they were known before C
(`gold.labels_as_of(C)`): the outage versions published before C are selected first, then the latest of them is
chosen per observation time, then the label rule is applied. A correction, a blank record or a new native 5-minute
record published after C therefore changes neither a label nor which examples exist before C; the final truth
(`gold.labels`, used for scoring and the retrospective replay) still takes every revision. Replay assumption: the
public EAGLE-I build deduplicates records and uses the observation time as the publication time
(`source_record_time = timestamp`), so on these inputs the rule is exercised by tests rather than by real revisions.

## Replay assumptions

The public archives do not record when each record was published. Each row therefore gets a publication time by a
fixed rule, and these are the only assumptions in the pipeline:

- HRRR: available at its run time (in reality a run is published some time after it starts).
- EAGLE-I: published at its observation time.
- MRMS: available 4 minutes after the frame time.

To measure how much the assumptions matter, we delayed every outage record by 3 minutes and every HRRR run by
4 hours, and rescored June–August 2025. The scores drop from 54.52 / 75.13 to 49.77 / 72.97. The code respects
any delays it is given and never uses data early. It does not try to compensate for delays.

## Where the code enforces it

| Place | What it does |
|---|---|
| `features/history.py` `OutageHistory.at` | per issue, keeps records with `timestamp ≤ T` and `source_record_time ≤ T` and resolves versions |
| `features/weather.py` `select_weather` | filters candidate runs on `availability ≤ T` and `model_run ≤ T` before choosing one |
| `features/radar.py` | uses only frames with `availability ≤ T` in the 24 h window |
| `sql/gold/01_visible_history.sql` | the same rule in SQL, followed by `QUALIFY row_number()` for versions; an as-of fallback beyond the look-back view |
| `sql/gold/03_labels.sql` | `gold.labels_as_of(C)`: training labels from the versions published before C |
| `sql/gold/04_context_features.sql` | weather and radar as of T in SQL (weather: `run_s ≤ T AND available_s ≤ T`; radar: `frame_s ≤ T AND available_s ≤ T`) |

## Tests that would catch a violation

| Test | How it works |
|---|---|
| `tests/test_no_lookahead.py` | Every record published after a cut-off (outages, weather runs, radar frames) is replaced by an extreme value. Forecasts issued at or before the cut-off must stay **bit-identical**, and later forecasts must change, which shows that the perturbation reaches the model. |
| `tests/test_sql_parity.py::test_sql_features_ignore_future_data` | the same perturbation for the 30 SQL history features |
| `tests/test_warehouse.py::test_context_features_ignore_data_published_after_the_issue` | the same for the SQL weather and radar features, one source at a time, each with a positive control on later issues |
| `tests/test_warehouse.py::test_radar_frame_from_after_the_issue_is_ignored` | a malformed radar frame dated after the issue but marked available before it is not used |
| `tests/test_sql_parity.py::test_history_features_match_python` | the SQL and Python point-in-time features agree on every issue, so they would have to be wrong in the same way |

## Time in model development

- **Training years.** All frozen models were fitted on 2022–2024 labels. 2025 is never a training year.
- **Selection.** The ensemble weights and members were chosen on June–August 2025, the challenge window. This is
  disclosed with every score, and the other 9 months of 2025 serve as a retrospective check ([RESULTS.md](RESULTS.md)); January–May also informed one fallback decision.
- **Reference trainer.** The trainer uses a chronological split: 2022 fit, 2023 selection, 2024 test, 2025 final.
  Each fit or selection set with cut-off C keeps only targets before C, labelled from the versions published before
  C (`gold.labels_as_of`). See [TRAINING.md](TRAINING.md).
