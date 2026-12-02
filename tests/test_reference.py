"""Reference trainer: training set from the warehouse, purging, prediction output format."""
from datetime import datetime, timedelta, timezone

import numpy as np
import polars as pl
import pytest

from conftest import FIXTURE, KEYS, read_predictions
from outage_forecast.training.reference import LABEL, examples, feature_names, fit, labelled, predict, write_predictions
from outage_forecast.warehouse import build


def test_examples_cover_every_request_once():
    frame = examples(FIXTURE)
    requests = pl.read_parquet(FIXTURE / 'requests' / 'forecast_requests.parquet')
    assert frame.height == requests.select('task_id', 'county_fips', 'issue_time', 'target_time').unique().height
    assert frame.select('task', 'county', 'issue_s', 'target_s').is_duplicated().sum() == 0
    features = feature_names(frame)
    assert LABEL not in features and 'issue_s' not in features
    assert {'hist_latest_x', 'wx_gust_max', 'rx_f35_max_24h', 'lead_minutes'} <= set(features)



def test_predictions_have_the_standard_format(tmp_path):
    frame = examples(FIXTURE)
    features = feature_names(frame)
    models = {t: (fit(labelled(frame.filter(pl.col('task') == t)), features, 'cpu', 5, v), v) for t, v in (('A', 'plain'), ('B', 'anchored'))}
    out = tmp_path / 'reference.csv'
    con = build(FIXTURE)
    write_predictions(con, predict(models, frame, features), out)
    con.close()
    p = read_predictions(out)
    requests = pl.read_parquet(FIXTURE / 'requests' / 'forecast_requests.parquet')
    assert p.columns == KEYS + ['predicted_x', 'predicted_risk']
    assert p.height == requests.height
    assert p['predicted_x'].is_between(0, 1).all() and p['predicted_risk'].is_between(0, 1).all()
    x0 = p['architecture_id'].replace_strict({'ARC01': 0.001, 'ARC02': 0.00117, 'ARC03': 0.00143, 'ARC04': 0.0016}).cast(pl.Float64)
    np.testing.assert_allclose(p['predicted_risk'], 1 / (1 + np.exp(-4000 * (p['predicted_x'] - x0))), atol=1e-12)


# ---------------------------------------------------------------- NULL handling and purging (review fixes, 2026-11-18)
def test_fetch_keeps_sql_null_apart_from_zero():
    import duckdb

    from outage_forecast.training.reference import fetch

    f = fetch(duckdb.connect(), 'SELECT * FROM (VALUES (1.5, 1), (NULL, NULL), (0.0, 0)) t(x, n)')
    assert f['x'].to_list() == [1.5, None, 0.0]
    assert f['n'].to_list() == [1, None, 0]


def test_missing_labels_stay_missing():
    con = build(FIXTURE)
    sql_missing = con.execute('SELECT count(*) FROM gold.examples WHERE truth_x IS NULL').fetchall()[0][0]
    con.close()
    frame = examples(FIXTURE)
    assert sql_missing > 0, 'the fixture should contain examples without truth'
    assert frame[LABEL].null_count() == sql_missing
    assert labelled(frame)[LABEL].null_count() == 0
    assert 'truth_published_s' not in feature_names(frame)


def _add_revision(input_dir, county, observed, published, customers_out):
    """Append a later version of one outage observation (a correction, or a blank record when customers_out is None)."""
    path = input_dir / 'eaglei' / 'eaglei_outages.parquet'
    t = pl.read_parquet(path)
    row = pl.DataFrame({'county_fips': [county], 'timestamp': [observed], 'customers_out': [customers_out],
                        'source_record_time': [published]}, schema=t.schema)
    pl.concat([t, row]).write_parquet(path)


OBSERVED = datetime(2025, 7, 9, 12, 0, tzinfo=timezone.utc)
CUTOFF = datetime(2025, 7, 10, tzinfo=timezone.utc).timestamp()


def _rows_using(frame, observed):
    """Task B examples whose label is the observation at `observed` (targets in its 15-minute interval)."""
    t = observed.timestamp()
    return frame.filter((pl.col('task') == 'B') & (pl.col('county') == '48201')
                        & (pl.col('target_s') >= t) & (pl.col('target_s') < t + 900))


def _training_set(input_dir):
    """Labelled examples before CUTOFF, labels as known at CUTOFF, in a canonical order."""
    return labelled(examples(input_dir, cutoff=CUTOFF), before=CUTOFF).select(
        'task', 'county', 'issue_s', 'target_s', LABEL).sort('task', 'county', 'issue_s', 'target_s')


AFTER_CUTOFF = datetime(2025, 7, 12, tzinfo=timezone.utc)


def test_late_correction_leaves_the_training_set_unchanged(fixture_copy):
    """A correction published after C changes the final truth, but not the keys, labels or size of the set before C."""
    reference = _training_set(FIXTURE)
    assert _rows_using(reference, OBSERVED).height > 0
    assert reference.filter(pl.col('task') == 'A').height > 0
    _add_revision(fixture_copy, '48201', OBSERVED, AFTER_CUTOFF, 99_999.0)
    assert _training_set(fixture_copy).equals(reference)
    final = _rows_using(examples(fixture_copy), OBSERVED)
    assert final[LABEL].round(6).unique().to_list() == [round(99_999.0 / 1_827_686, 6)]   # final truth = correction
    assert _rows_using(labelled(examples(fixture_copy)), OBSERVED).height == final.height   # retrospective use


def test_late_blank_revision_leaves_the_training_set_unchanged(fixture_copy):
    reference = _training_set(FIXTURE)
    _add_revision(fixture_copy, '48201', OBSERVED, AFTER_CUTOFF, None)
    assert _training_set(fixture_copy).equals(reference)
    final = _rows_using(examples(fixture_copy), OBSERVED)
    assert final.height > 0 and final[LABEL].null_count() == final.height                 # final truth: now missing


def test_late_exact_task_b_record_leaves_the_training_set_unchanged(fixture_copy):
    """A native 5-minute record published after C replaces the held 15-minute value only in the final truth."""
    reference = _training_set(FIXTURE)
    exact = OBSERVED + timedelta(minutes=5)
    _add_revision(fixture_copy, '48201', exact, AFTER_CUTOFF, 99_999.0)
    assert _training_set(fixture_copy).equals(reference)
    final = examples(fixture_copy).filter((pl.col('task') == 'B') & (pl.col('county') == '48201')
                                          & (pl.col('target_s') == exact.timestamp()))
    assert final.height > 0
    assert final[LABEL].round(6).unique().to_list() == [round(99_999.0 / 1_827_686, 6)]


def test_blank_revision_before_the_cutoff_keeps_the_label_missing(fixture_copy):
    """The latest version before C is blank: the label is missing as of C (an older value is not reused)."""
    _add_revision(fixture_copy, '48201', OBSERVED, datetime(2025, 7, 9, 13, 0, tzinfo=timezone.utc), None)
    rows = _rows_using(examples(fixture_copy, cutoff=CUTOFF), OBSERVED)
    assert rows.height > 0 and rows[LABEL].null_count() == rows.height
    assert _rows_using(_training_set(fixture_copy), OBSERVED).height == 0


def test_correction_before_the_cutoff_is_used(fixture_copy):
    _add_revision(fixture_copy, '48201', OBSERVED, datetime(2025, 7, 9, 13, 0, tzinfo=timezone.utc), 99_999.0)
    rows = _rows_using(_training_set(fixture_copy), OBSERVED)
    assert rows.height > 0
    assert rows[LABEL].round(6).unique().to_list() == [round(99_999.0 / 1_827_686, 6)]


def test_blank_latest_revision_makes_the_label_missing(fixture_copy):
    _add_revision(fixture_copy, '48201', OBSERVED, datetime(2025, 7, 9, 13, 0, tzinfo=timezone.utc), None)
    frame = examples(fixture_copy)
    rows = _rows_using(frame, OBSERVED)
    assert rows.height > 0 and rows[LABEL].null_count() == rows.height
    assert _rows_using(labelled(frame), OBSERVED).height == 0


def test_targets_after_the_cutoff_are_purged():
    frame = labelled(examples(FIXTURE, cutoff=CUTOFF), before=CUTOFF)
    assert frame.height > 0
    assert (frame['target_s'] < CUTOFF).all() and (frame['truth_published_s'] < CUTOFF).all()


# ---------------------------------------------------------------- version order at a cut-off (review by Codex)
def _label_as_of(input_dir, cutoff, target, task='B'):
    con = build(input_dir)
    rows = con.execute(f"SELECT DISTINCT truth_x FROM gold.labels_as_of({float(cutoff)!r}::DOUBLE) "
                       f"WHERE task = '{task}' AND county = '48201' AND target_s = {target.timestamp()}").fetchall()
    con.close()
    assert len(rows) == 1
    return rows[0][0]


def _replace_observation(input_dir, observed, versions):
    """Drop every record of 48201 at `observed`, then append `versions` = [(published, customers_out), ...] in file order."""
    path = input_dir / 'eaglei' / 'eaglei_outages.parquet'
    t = pl.read_parquet(path)
    t = t.filter(~((pl.col('county_fips') == '48201') & (pl.col('timestamp') == observed)))
    rows = pl.DataFrame({'county_fips': ['48201'] * len(versions), 'timestamp': [observed] * len(versions),
                         'customers_out': [v for _, v in versions], 'source_record_time': [p for p, _ in versions]},
                        schema=t.schema)
    pl.concat([t, rows]).write_parquet(path)


T0 = datetime(2025, 7, 9, 12, 0, tzinfo=timezone.utc)
MCC_48201 = 1_827_686


def test_equal_publication_times_take_the_later_delivery_row(fixture_copy):
    _replace_observation(fixture_copy, T0, [(T0, 100.0), (T0, 200.0)])
    assert _label_as_of(fixture_copy, CUTOFF, T0) == pytest.approx(200 / MCC_48201)
    _replace_observation(fixture_copy, T0, [(T0, 200.0), (T0, None)])          # a later blank row wins the tie
    assert _label_as_of(fixture_copy, CUTOFF, T0) is None


def test_publication_time_wins_over_file_order(fixture_copy):
    later = T0 + timedelta(hours=1)
    _replace_observation(fixture_copy, T0, [(later, 300.0), (T0, 100.0)])       # newest version first in the file
    assert _label_as_of(fixture_copy, CUTOFF, T0) == pytest.approx(300 / MCC_48201)


def test_a_version_published_exactly_at_the_cutoff_is_excluded(fixture_copy):
    at_cutoff = datetime.fromtimestamp(CUTOFF, timezone.utc)
    _replace_observation(fixture_copy, T0, [(T0, 100.0), (at_cutoff, 500.0)])
    assert _label_as_of(fixture_copy, CUTOFF, T0) == pytest.approx(100 / MCC_48201)
    assert _label_as_of(fixture_copy, CUTOFF + 1, T0) == pytest.approx(500 / MCC_48201)


def test_a_blank_exact_task_b_record_before_the_cutoff_suppresses_the_held_value(fixture_copy):
    """Task B: a record at the exact target time decides the label even when it is blank; the 15-minute value is
    used only when no exact record was published before the cut-off."""
    exact = T0 + timedelta(minutes=5)
    _replace_observation(fixture_copy, exact, [(exact, None)])
    assert _label_as_of(fixture_copy, CUTOFF, exact) is None
    assert _label_as_of(fixture_copy, exact.timestamp(), exact) is not None     # before it was published: held value
