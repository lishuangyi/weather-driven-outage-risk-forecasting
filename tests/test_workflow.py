"""Explicit workflow: prepare writes point-in-time features and labels as of a cut-off, checked by a manifest."""
from datetime import datetime, timezone

import polars as pl
import pytest

from conftest import EXPECTED, FIXTURE
from outage_forecast.training.workflow import epoch, evaluate, load_prepared, prepare

DAY = ('2025-07-08', '2025-07-09')
CUT = '2025-07-09'


def test_prepare_writes_features_and_labels_before_the_cutoff(tmp_path):
    m = prepare(FIXTURE, DAY, tmp_path / 'p', CUT)
    frame, manifest = load_prepared(tmp_path / 'p')
    assert manifest == m and frame.height == m['rows']['A'] + m['rows']['B']
    assert (frame['issue_s'] >= epoch(DAY[0])).all() and (frame['issue_s'] < epoch(DAY[1])).all()
    labelled = frame.filter(pl.col('truth_x').is_not_null())
    assert labelled.height > 0 and (labelled['target_s'] < epoch(CUT)).all()
    assert (labelled['truth_published_s'] < epoch(CUT)).all()
    assert frame.filter(pl.col('target_s') >= epoch(CUT))['truth_x'].null_count() == frame.filter(
        pl.col('target_s') >= epoch(CUT)).height                       # no label at or after the cut-off
    assert m['feature_order'][0] == 'lead_minutes' and 'truth_x' not in m['feature_order']


def test_prepared_labels_ignore_a_later_correction(tmp_path, fixture_copy):
    prepare(FIXTURE, DAY, tmp_path / 'a', CUT)
    path = fixture_copy / 'eaglei' / 'eaglei_outages.parquet'
    t = pl.read_parquet(path)
    observed = datetime(2025, 7, 8, 12, 0, tzinfo=timezone.utc)
    late = pl.DataFrame({'county_fips': ['48201'], 'timestamp': [observed], 'customers_out': [99_999.0],
                         'source_record_time': [datetime(2025, 7, 12, tzinfo=timezone.utc)]}, schema=t.schema)
    pl.concat([t, late]).write_parquet(path)
    prepare(fixture_copy, DAY, tmp_path / 'b', CUT)
    assert pl.read_parquet(tmp_path / 'a' / 'labels.parquet').equals(pl.read_parquet(tmp_path / 'b' / 'labels.parquet'))
    assert pl.read_parquet(tmp_path / 'a' / 'features.parquet').equals(pl.read_parquet(tmp_path / 'b' / 'features.parquet'))


def test_features_only_without_a_cutoff(tmp_path):
    m = prepare(FIXTURE, DAY, tmp_path / 'p')
    assert 'labels.parquet' not in m['files'] and not (tmp_path / 'p' / 'labels.parquet').exists()
    frame, _ = load_prepared(tmp_path / 'p')
    assert 'truth_x' not in frame.columns


def test_a_changed_prepared_file_is_rejected(tmp_path):
    prepare(FIXTURE, DAY, tmp_path / 'p', CUT)
    labels = pl.read_parquet(tmp_path / 'p' / 'labels.parquet')
    labels.with_columns(pl.col('truth_x') * 2).write_parquet(tmp_path / 'p' / 'labels.parquet')
    with pytest.raises(RuntimeError, match='differs from its manifest'):
        load_prepared(tmp_path / 'p')


def test_evaluate_scores_a_window_against_a_truth_snapshot():
    r = evaluate(EXPECTED, FIXTURE, DAY)
    assert r['tasks']['A']['model']['cases'] == r['tasks']['A']['persistence']['cases'] > 0
    assert r['prediction_checks']['requests without a prediction']['status'] == 'pass'
