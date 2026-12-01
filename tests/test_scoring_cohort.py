"""Scoring cohort: the predictions file must cover the scope exactly once; model and persistence share one cohort."""
import polars as pl
import pytest

from conftest import EXPECTED, FIXTURE
from outage_forecast.warehouse import PredictionError, build

DAY1 = ('2025-07-08', '2025-07-09')


def _write(frame: pl.DataFrame, tmp_path, name='p.parquet'):
    path = tmp_path / name
    frame.write_parquet(path)
    return path


@pytest.fixture
def expected():
    return pl.read_parquet(EXPECTED)


def test_complete_file_scores_model_and_persistence_on_one_cohort(expected, tmp_path):
    con = build(FIXTURE, predictions=_write(expected, tmp_path))
    keys = 'task, arch, county, issue_s, target_s'
    model = con.execute(f"SELECT {keys} FROM gold.scored_cases WHERE model = 'model' ORDER BY ALL").fetchall()
    base = con.execute(f"SELECT {keys} FROM gold.scored_cases WHERE model = 'persistence' ORDER BY ALL").fetchall()
    cohort = con.execute(f'SELECT {keys} FROM gold.score_cohort ORDER BY ALL').fetchall()
    assert model == base == cohort and len(cohort) > 0
    assert con.execute("SELECT count(*) FROM gold.prediction_checks WHERE status = 'FAIL'").fetchall() == [(0,)]


@pytest.mark.parametrize('broken, message', [
    (lambda p: pl.concat([p, p.head(2)]), 'duplicate prediction keys'),
    (lambda p: p.slice(5), 'requests without a prediction'),
    (lambda p: pl.concat([p, p.head(1).with_columns(pl.lit('2025-07-08T00:30:00Z').alias('target_time'))]),
     'predictions without a request'),
    (lambda p: p.with_columns(pl.when(pl.int_range(pl.len()) == 0).then(float('nan'))
                              .otherwise(pl.col('predicted_risk')).alias('predicted_risk')), 'out-of-range'),
    (lambda p: p.with_columns(pl.when(pl.int_range(pl.len()) == 0).then(1.5)
                              .otherwise(pl.col('predicted_x')).alias('predicted_x')), 'out-of-range'),
])
def test_incomplete_or_invalid_files_are_rejected(expected, tmp_path, broken, message):
    with pytest.raises(PredictionError, match=message):
        build(FIXTURE, predictions=_write(broken(expected), tmp_path))


def test_subset_needs_an_explicit_scope(expected, tmp_path):
    issue = pl.col('issue_time').str.to_datetime(time_zone='UTC')
    subset = _write(expected.filter(issue < pl.datetime(2025, 7, 9, time_zone='UTC')), tmp_path)
    with pytest.raises(PredictionError, match='requests without a prediction'):
        build(FIXTURE, predictions=subset)
    con = build(FIXTURE, predictions=subset, scope=DAY1)
    assert con.execute("SELECT count(*) FROM gold.prediction_checks WHERE status = 'FAIL'").fetchall() == [(0,)]


def test_rows_outside_the_scope_are_ignored_and_counted(expected, tmp_path):
    con = build(FIXTURE, predictions=_write(expected, tmp_path), scope=DAY1)
    ignored = con.execute("SELECT violations FROM gold.prediction_checks "
                          "WHERE check_name LIKE 'prediction rows outside%'").fetchall()[0][0]
    in_scope = con.execute('SELECT count(*) FROM gold.score_scope').fetchall()[0][0]
    assert ignored > 0 and ignored + in_scope == expected.height
    assert con.execute("SELECT max(issue_s) < epoch(TIMESTAMPTZ '2025-07-09 00:00:00+00') FROM gold.score_cohort").fetchall() == [(True,)]


def test_coverage_accounts_for_every_requested_case(expected, tmp_path):
    con = build(FIXTURE, predictions=_write(expected, tmp_path))
    req, scored, no_truth, invalid = con.execute(
        'SELECT sum(requested), sum(scored), sum(excluded_no_truth), sum(excluded_invalid_truth) FROM gold.coverage').fetchall()[0]
    assert req == expected.height == scored + no_truth + invalid
    assert scored == con.execute('SELECT count(*) FROM gold.score_cohort').fetchall()[0][0]
    assert no_truth > 0                     # the fixture has blank records, so some targets have no truth


# ---------------------------------------------------------------- scoring input contract (brief 4.3)
X0 = {'ARC01': 0.001, 'ARC02': 0.00117, 'ARC03': 0.00143, 'ARC04': 0.0016}


def _risk(x: pl.Expr) -> pl.Expr:
    x0 = pl.col('architecture_id').replace_strict(X0).cast(pl.Float64)
    return 1 / (1 + (-(4000 * (x - x0)).clip(-700, 700)).exp())


def _failed(con) -> list[str]:
    return [n for (n,) in con.execute("SELECT check_name FROM gold.prediction_checks WHERE status = 'FAIL'").fetchall()]


def test_predicted_x_must_be_shared_by_the_architectures(expected, tmp_path):
    """One architecture gets another predicted_x, with a consistent risk: only the shared-x check fails."""
    first = pl.int_range(pl.len()) == 0
    broken = expected.with_columns(pl.when(first).then(pl.col('predicted_x') + 1e-6).otherwise(pl.col('predicted_x'))
                                   .alias('predicted_x'))
    broken = broken.with_columns(pl.when(first).then(_risk(pl.col('predicted_x'))).otherwise(pl.col('predicted_risk'))
                                 .alias('predicted_risk'))
    with pytest.raises(PredictionError, match='predicted_x differs between architectures'):
        build(FIXTURE, predictions=_write(broken, tmp_path))
    con = build(FIXTURE, predictions=_write(broken, tmp_path), on_fail='continue')
    assert _failed(con) == ['predicted_x differs between architectures']


def test_predicted_risk_must_follow_the_architecture_mapping(expected, tmp_path):
    first = pl.int_range(pl.len()) == 0
    broken = expected.with_columns(pl.when(first).then(1 - pl.col('predicted_risk')).otherwise(pl.col('predicted_risk'))
                                   .alias('predicted_risk'))
    con = build(FIXTURE, predictions=_write(broken, tmp_path), on_fail='continue')
    assert _failed(con) == ['predicted_risk does not match the architecture mapping']
    with pytest.raises(PredictionError, match='does not match the architecture mapping'):
        build(FIXTURE, predictions=_write(broken, tmp_path))


def test_recorded_predictions_satisfy_the_contract(expected):
    risk_error = expected.select((pl.col('predicted_risk') - _risk(pl.col('predicted_x'))).abs().max()).item()
    assert risk_error < 1e-9
    assert expected.group_by('task_id', 'county_fips', 'issue_time', 'target_time').agg(
        pl.col('predicted_x').n_unique().alias('n'))['n'].max() == 1


def test_task_b_five_and_ten_minute_labels_are_the_observation_at_the_issue(expected, tmp_path):
    """Fixture regression evidence (brief 4.4): at +5 and +10 minutes the label falls back to the 15-minute value at the
    issue time, which the output step forecasts with the latest observation, so prediction = label on every scorable
    request; at +15 minutes the label is a later observation."""
    con = build(FIXTURE, predictions=_write(expected, tmp_path))
    rows = con.execute("""
        SELECT l.lead_minutes::INT, l.truth_at_t, count(*), sum((p.predicted_x = l.truth_x)::INT)
        FROM gold.labels l JOIN silver.predictions p USING (task, arch, county, issue_s, target_s)
        WHERE l.task = 'B' AND l.lead_minutes IN (5, 10, 15) AND isfinite(l.truth_x) AND l.truth_x BETWEEN 0 AND 1
        GROUP BY ALL ORDER BY ALL""").fetchall()
    assert rows == [(5, False, 140, 140), (10, False, 140, 140), (15, True, 140, 0)]
