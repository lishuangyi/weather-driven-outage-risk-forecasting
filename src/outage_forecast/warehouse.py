"""DuckDB warehouse: point-in-time features, labels, quality checks and the challenge metric in SQL.

    python -m outage_forecast.warehouse build --input-dir data/inputs/input_2025 \
        --predictions out/predictions.csv --db out/warehouse.duckdb
    python -m outage_forecast.warehouse report --db out/warehouse.duckdb
    python -m outage_forecast.warehouse query sql/analysis/largest_events.sql

Layers (SQL files in sql/, executed in name order):
  bronze  views over the delivered Parquet/CSV files (nothing copied or changed)
  silver  typed tables with an explicit grain, every record revision kept; data-quality checks
  gold    point-in-time outage history per issue, the 30 history features, weather and radar as of the issue,
          request labels, and model-ready examples (features + label) for the reference model
  scoring with --predictions: checks the file against the scope (one valid prediction per request), then scores
          the model and persistence on the same cohort: metrics by dimension, scoreboard, coverage
Reference tables (schema ref) come from configs/inference.json: architectures (x0, k), counties, request grids.

The warehouse is a second, independent implementation next to the Python pipeline; tests/test_sql_parity.py checks
that both give the same features, labels and scores.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

import duckdb

from .config import PACKAGE_ROOT, Config
from .inputs import VARIABLES

WEATHER_STATS = ('mean', 'max')   # statistics of each HRRR variable used by the reference model
# Fixed before any file was checked: predicted_risk must equal sigmoid(k (predicted_x - x0)) within this absolute
# tolerance (values are written with 17 significant digits, so a correct file is off by about 1e-16).
TOLERANCES = {'predicted_risk_abs': 1e-9}

SQL_DIR = PACKAGE_ROOT / 'sql'
TABLES = {'requests': 'requests/forecast_requests', 'mcc': 'mcc/MCC', 'outages': 'eaglei/eaglei_outages',
          'weather': 'weather/weather_forecasts', 'radar': 'radar/mrms_county_series'}
EMPTY = {  # schema of an optional table that is absent (radar) or a missing outage/weather file
    'outages': "SELECT NULL::VARCHAR AS county_fips, NULL::TIMESTAMPTZ AS \"timestamp\", NULL::DOUBLE AS customers_out, "
               "NULL::TIMESTAMPTZ AS source_record_time, NULL::BIGINT AS file_row_number WHERE false",
    'weather': "SELECT NULL::VARCHAR AS county_fips, NULL::TIMESTAMPTZ AS model_run_time, NULL::TIMESTAMPTZ AS availability_time, "
               "NULL::TIMESTAMPTZ AS target_time, NULL::BIGINT AS file_row_number WHERE false",
    'radar': "SELECT NULL::VARCHAR AS county_fips, NULL::TIMESTAMPTZ AS grid_time, NULL::TIMESTAMPTZ AS availability_time, "
             "NULL::DOUBLE AS avail, NULL::DOUBLE AS f35, NULL::DOUBLE AS f50, NULL::DOUBLE AS max_dbz, NULL::DOUBLE AS ring35, "
             "NULL::BIGINT AS file_row_number WHERE false"}


def _quote(path: Path) -> str:
    return "'" + str(path).replace("'", "''") + "'"


def source(path: Path) -> str:
    """Table expression reading one file with its 0-based delivery row number."""
    if path.suffix == '.parquet':
        return f'read_parquet({_quote(path)}, file_row_number = true)'
    # CSV: every column as text (typing happens in silver); row number in file order
    return f'(SELECT *, row_number() OVER () - 1 AS file_row_number FROM read_csv({_quote(path)}, all_varchar = true))'


def locate(input_dir: Path, table: str) -> Path | None:
    """The table's file: CSV wins when both exist (as in the inference reader)."""
    for suffix in ('.csv', '.parquet'):
        path = input_dir / (TABLES[table] + suffix)
        if path.is_file() and path.stat().st_size > 0:
            return path
    return None


def render(sql: str, values: dict[str, str]) -> str:
    out = re.sub(r'\{\{(\w+)\}\}', lambda m: values[m.group(1)], sql)
    return out


def run_layer(con: duckdb.DuckDBPyConnection, layer: str, values: dict[str, str]) -> list[str]:
    done = []
    for path in sorted((SQL_DIR / layer).glob('*.sql')):
        con.execute(render(path.read_text(encoding='utf-8'), values))
        done.append(f'{layer}/{path.name}')
    return done


def reference_tables(con: duckdb.DuckDBPyConnection, config: Config) -> None:
    risk = config['risk']
    con.execute('CREATE OR REPLACE TABLE ref.architectures (arch VARCHAR PRIMARY KEY, x0 DOUBLE, k DOUBLE)')
    con.executemany('INSERT INTO ref.architectures VALUES (?, ?, ?)',
                    [(arch, float(x0), float(risk['k'])) for arch, x0 in risk['x0'].items()])
    con.execute('CREATE OR REPLACE TABLE ref.counties (county VARCHAR PRIMARY KEY, county_index INTEGER)')
    con.executemany('INSERT INTO ref.counties VALUES (?, ?)', [(c, i) for i, c in enumerate(sorted(config.counties))])
    # the official scored counties and their fixed MCC denominators (same source as outage_forecast.inputs.read_mcc)
    con.execute('CREATE OR REPLACE TABLE ref.official_mcc (county VARCHAR PRIMARY KEY, total_customers BIGINT)')
    con.executemany('INSERT INTO ref.official_mcc VALUES (?, ?)', [(c, int(v)) for c, v in config.counties.items()])
    con.execute('CREATE OR REPLACE TABLE ref.tolerances (name VARCHAR PRIMARY KEY, value DOUBLE)')
    con.executemany('INSERT INTO ref.tolerances VALUES (?, ?)', list(TOLERANCES.items()))
    con.execute('CREATE OR REPLACE TABLE ref.request_grid (task VARCHAR PRIMARY KEY, lead_min_minutes INTEGER, '
                'lead_max_minutes INTEGER, lead_step_minutes INTEGER, issue_hours_utc INTEGER[])')
    con.executemany('INSERT INTO ref.request_grid VALUES (?, ?, ?, ?, ?)',
                    [(task, g['lead_min_minutes'], g['lead_max_minutes'], g['lead_step_minutes'], g['issue_hours_utc'])
                     for task, g in config['requests'].items()])


def weather_columns(con: duckdb.DuckDBPyConnection) -> str:
    """Select list of the HRRR statistics used downstream; a statistic missing from the input becomes NULL."""
    present = {name for (name, *_rest) in con.execute('DESCRIBE bronze.weather').fetchall()}
    items = []
    for variable in VARIABLES:
        for stat in WEATHER_STATS:
            source, alias = f'{variable}__{stat}', f'wx_{variable.lower()}_{stat}'
            items.append(f'TRY_CAST("{source}" AS DOUBLE) AS {alias}' if source in present else f'NULL::DOUBLE AS {alias}')
    return ',\n       '.join(items)


class QualityError(RuntimeError):
    """A data-quality check with severity 'error' failed; no gold tables were built from the input."""


class PredictionError(QualityError):
    """The predictions file does not cover the scoring scope exactly once with valid values; nothing was scored."""


Scope = tuple[str, str] | list[tuple[str, str]] | None


def intervals(scope) -> list[tuple[str, str]]:
    """A scope as a list of [start, end) intervals: None, one (start, end) pair, or a list of pairs."""
    if scope is None:
        return []
    if len(scope) == 2 and all(isinstance(t, str) for t in scope):
        return [tuple(scope)]
    return [tuple(i) for i in scope]


def scope_filter(scope) -> str:
    """SQL condition on issue_s for one or more [start, end) windows of UTC issue times (ISO dates or timestamps)."""
    if scope is None:
        return 'TRUE'
    def bounds(start: str, end: str) -> str:
        start, end = (f"epoch(TIMESTAMPTZ '{t}{'' if 'T' in t or ' ' in t else ' 00:00:00'}+00')" for t in (start, end))
        return f'(issue_s >= {start} AND issue_s < {end})'
    return '(' + ' OR '.join(bounds(*i) for i in intervals(scope)) + ')'


def run_scoring(con: duckdb.DuckDBPyConnection, predictions: Path, scope: Scope = None,
                on_fail: str = 'raise') -> None:
    """Scoring layer for one predictions file (Parquet or CSV) on the requests of `scope` (default: all)."""
    predictions = Path(predictions).resolve()
    values = {'predictions': source(predictions), 'scope_filter': scope_filter(scope)}
    files = sorted((SQL_DIR / 'scoring').glob('*.sql'))
    con.execute(render(files[0].read_text(encoding='utf-8'), values))
    failed = con.execute("SELECT check_name, violations FROM gold.prediction_checks WHERE status = 'FAIL'").fetchall()
    if failed and on_fail == 'raise':
        raise PredictionError(f'{predictions.name}: ' + '; '.join(f'{n} ({v:,})' for n, v in failed))
    for path in files[1:]:
        con.execute(render(path.read_text(encoding='utf-8'), values))
    digest = hashlib.sha256(predictions.read_bytes()).hexdigest()
    windows = intervals(scope)
    con.execute('CREATE OR REPLACE TABLE gold.score_run AS SELECT ? AS predictions_file, ? AS predictions_sha256, '
                '? AS scope, now() AS scored_at',
                [predictions.name, digest, json.dumps(windows) if windows else None])


def _connect(path: Path | str) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(str(path), config={'TimeZone': 'UTC'})
    con.execute('SET enable_progress_bar = false')
    return con


def _remove(path: Path) -> None:
    for p in (path, path.with_name(path.name + '.wal')):
        p.unlink(missing_ok=True)


def build(input_dir: Path, db: Path | str = ':memory:', predictions: Path | None = None, lookback_minutes: int = 4320,
          config: Config | None = None, on_fail: str = 'raise',
          scope: Scope = None) -> duckdb.DuckDBPyConnection:
    """Build the warehouse for one input directory and return the open connection.

    The build is atomic: a file database is written to `<db>.building` and replaces `<db>` only when every layer
    succeeded, so a failed build never touches an existing warehouse. When a quality check with severity 'error'
    fails, the build stops before the gold layer and raises QualityError (on_fail='raise'); on_fail='continue' builds
    everything anyway, for inspecting broken inputs. No model files are needed.
    With `predictions`, the file is scored on the requests whose issue time lies in `scope` = (start, end), UTC,
    or a list of such windows, default all requests; a file that does not cover them exactly once raises PredictionError (see run_scoring).
    """
    if on_fail not in ('raise', 'continue'):
        raise ValueError("on_fail must be 'raise' or 'continue'")
    if int(lookback_minutes) < 1440:
        raise ValueError('lookback_minutes must cover the longest rolling window (1440 minutes)')
    config = config or Config.load(verify_models=False)
    input_dir = Path(input_dir).resolve()
    final = None if str(db) == ':memory:' else Path(db)
    target: Path | str = ':memory:'
    if final is not None:
        final.parent.mkdir(parents=True, exist_ok=True)
        target = final.with_name(final.name + '.building')
        _remove(target)
    con = _connect(target)
    try:
        for schema in ('ref', 'bronze', 'silver', 'gold'):
            con.execute(f'CREATE SCHEMA IF NOT EXISTS {schema}')
        values = {'lookback_minutes': str(int(lookback_minutes))}
        for table in TABLES:
            path = locate(input_dir, table)
            if path is None and table in ('requests', 'mcc'):
                raise FileNotFoundError(f'{TABLES[table]}.csv or .parquet missing in {input_dir}')
            values[table] = source(path) if path else f'({EMPTY[table]})'
        reference_tables(con, config)
        run_layer(con, 'bronze', values)
        values['weather_columns'] = weather_columns(con)
        run_layer(con, 'silver', values)
        failed = con.execute("SELECT check_name, violations FROM silver.quality_checks WHERE status = 'FAIL'").fetchall()
        if failed and on_fail == 'raise':
            raise QualityError('data-quality checks failed: ' + '; '.join(f'{n} ({v:,} rows)' for n, v in failed))
        run_layer(con, 'gold', values)
        if predictions is not None:
            run_scoring(con, predictions, scope, on_fail)
    except BaseException:
        con.close()
        if final is not None:
            _remove(target)
        raise
    if final is None:
        return con
    con.close()
    os.replace(target, final)
    _remove(final.with_name(final.name + '.building'))
    return _connect(final)


def report(con: duckdb.DuckDBPyConnection) -> str:
    lines = ['Data-quality checks']
    for name, severity, violations, example, status in con.sql(
            'SELECT check_name, severity, violations, example, status FROM silver.quality_checks').fetchall():
        lines.append(f'  [{status:4s}] {name}: {violations:,}' + (f'  (e.g. {example})' if example else ''))
    tables = {t for (t,) in con.sql("SELECT table_name FROM information_schema.tables WHERE table_schema = 'gold'").fetchall()}
    if 'prediction_checks' in tables:
        lines.append('\nPrediction file checks')
        for name, violations, status in con.sql('SELECT check_name, violations, status FROM gold.prediction_checks').fetchall():
            lines.append(f'  [{status:4s}] {name}: {violations:,}')
    if 'coverage' in tables:
        lines.append('\nCoverage of the scope')
        for task, req, sc, nt, inv in con.sql('SELECT task, sum(requested), sum(scored), sum(excluded_no_truth), '
                                              'sum(excluded_invalid_truth) FROM gold.coverage GROUP BY task ORDER BY task').fetchall():
            lines.append(f'  Task {task}: {req:,} requested, {sc:,} scored ({sc / req:.1%}); '
                         f'excluded {nt:,} without truth, {inv:,} with invalid truth')
    if 'scoreboard' in tables:
        lines.append('\nScoreboard (pooled, challenge formula; local truth)')
        lines.append(f"  {'model':12s} {'Task A':>8s} {'Task B':>8s} {'general.':>9s} {'technical':>10s}")
        for model, a, b, g, t in con.sql('SELECT * FROM gold.scoreboard').fetchall():
            fmt = lambda v: f'{v:8.2f}' if v is not None else '       -'  # noqa: E731
            lines.append(f'  {model:12s} {fmt(a)} {fmt(b)} {fmt(g):>9s} {fmt(t):>10s}')
        lines.append('\nBy lead (model; diagnostic, not additive)')
        for task, grp, cases, rate, score in con.sql(
                "SELECT task, grp, cases, positive_rate, score FROM gold.metrics "
                "WHERE model = 'model' AND dimension = 'lead' ORDER BY task, grp").fetchall():
            lines.append(f'  {grp:14s} {score:6.2f}   cases {cases:>8,}   event rate {rate:6.1%}')
    return '\n'.join(lines)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description='DuckDB warehouse of one input directory')
    sub = p.add_subparsers(dest='command', required=True)
    b = sub.add_parser('build', help='build (or rebuild) the warehouse file')
    b.add_argument('--input-dir', type=Path, required=True)
    b.add_argument('--db', type=Path, default=Path('out/warehouse.duckdb'))
    b.add_argument('--predictions', type=Path, help='predictions.csv to score (adds the scoring tables)')
    b.add_argument('--lookback-minutes', type=int, default=4320)
    b.add_argument('--start', help='score only issues from this UTC time (e.g. 2025-06-01)')
    b.add_argument('--end', help='... up to, not including, this UTC time')
    r = sub.add_parser('report', help='print the quality checks and the scoreboard')
    r.add_argument('--db', type=Path, default=Path('out/warehouse.duckdb'))
    q = sub.add_parser('query', help='run a SQL file (e.g. sql/analysis/*.sql) against the warehouse')
    q.add_argument('sql_file', type=Path)
    q.add_argument('--db', type=Path, default=Path('out/warehouse.duckdb'))
    a = p.parse_args(argv)
    if a.command == 'query':
        with duckdb.connect(str(a.db), read_only=True, config={'TimeZone': 'UTC'}) as con:
            con.sql(a.sql_file.read_text(encoding='utf-8')).show(max_rows=60, max_width=160)
        return 0
    if a.command == 'build':
        try:
            scope = (a.start or '1900-01-01', a.end or '2200-01-01') if (a.start or a.end) else None
            con = build(a.input_dir, a.db, a.predictions, a.lookback_minutes, scope=scope)
        except QualityError as error:
            print(f'Build stopped, {a.db} left unchanged: {error}', file=sys.stderr)
            return 1
    else:
        con = duckdb.connect(str(a.db), read_only=True, config={'TimeZone': 'UTC'})
    print(report(con))
    failed = con.execute("SELECT count(*) FROM silver.quality_checks WHERE status = 'FAIL'").fetchall()[0][0]
    con.close()
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
