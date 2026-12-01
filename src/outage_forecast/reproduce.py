"""Re-fitting the frozen v1.0.0 ensemble from its recorded recipes (configs/reproduction.json).

    python -m outage_forecast.reproduce table task_a_main --year 2024 \
        --inputs data/inputs/input_2024_full --training data/training/training_2024 --out work/reproduce/tables
    python -m outage_forecast.reproduce fit task_a_joint_tree --tables work/reproduce/tables --out work/reproduce/models/run1
    python -m outage_forecast.reproduce compare task_a_joint_tree --tables work/reproduce/tables --year 2024 \
        --model work/reproduce/models/run1/task_a_joint_tree.ubj --out work/reproduce/compare/run1.json

Training tables are built with the repository's inference feature code (the white paper of the original project
records that it was checked value by value against the offline training features), applied with the training-time
semantics recovered from the archived training code: which rows exist, the truth rule, and the order of the training
filter and the path features. `fit` reads only the tables; it never opens an input directory.
"""
from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl

from . import task_a
from .config import PACKAGE_ROOT, Config
from .features.base import native_frame
from .features.history import OutageHistory, model_outage_view
from .features.radar import RX, RadarSeries
from .features.weather import add_path_features, add_process_features, with_lagavg
from .inputs import read_outages, read_radar, read_weather
from .provenance import input_manifest, manifest_sha256, sha256

PROFILE = PACKAGE_ROOT / 'configs' / 'reproduction.json'
KEY = ['county', 'issue', 'lead_minutes']


def profile() -> dict:
    return json.loads(PROFILE.read_text())


def year_bounds(year: int) -> tuple[int, int]:
    return (int(datetime(year, 1, 1, tzinfo=timezone.utc).timestamp()),
            int(datetime(year + 1, 1, 1, tzinfo=timezone.utc).timestamp()))


class TrainingTables:
    """The 40-county training inputs of one year: weather of the published input directory, outages, radar and the
    pinned denominators of the training directory."""

    def __init__(self, inputs_dir: Path, training_dir: Path, config: Config):
        self.weather = read_weather(Path(inputs_dir))
        outages = read_outages(Path(training_dir))
        self.outages = outages
        self.history = OutageHistory(model_outage_view(outages))
        self.radar = RadarSeries(read_radar(Path(training_dir)))
        mcc = pl.read_parquet(Path(training_dir) / 'mcc' / 'MCC.parquet')
        self.mcc = {str(c).zfill(5): int(v) for c, v in mcc.iter_rows()}
        if self.mcc != {c: int(v) for c, v in config.denominators.items()}:
            raise ValueError('training MCC differs from the denominators pinned in configs/inference.json')
        self.digests = {'inputs': manifest_sha256(input_manifest(inputs_dir)),
                        'training': manifest_sha256(input_manifest(training_dir))}


def legacy_truth_a(outages: pl.DataFrame, mcc: dict[str, int], keys: pl.DataFrame, offsets=(2700, 1800, 900, 0)) -> np.ndarray:
    """Truth of the archived training builder: the mean of the counts at T - offsets divided by the denominator, when
    all of them exist and are >= 0; a mean above 1 is missing. Task A: four quarter-hours; Task B (offsets (0,)): the
    count at the native 15-minute target. keys: county, target."""
    counts = (outages.filter(pl.col('count').is_not_null())
              .sort('county', 'timestamp_s', 'source_s', 'row')
              .unique(['county', 'timestamp_s'], keep='last', maintain_order=True)
              .select('county', pl.col('timestamp_s').cast(pl.Int64).alias('t'), pl.col('count').cast(pl.Float64)))
    out = keys.select('county', 'target').with_row_index('_i')
    parts = []
    for k, offset in enumerate(offsets):
        parts.append(out.with_columns((pl.col('target') - offset).alias('t'))
                     .join(counts, on=['county', 't'], how='left').sort('_i')['count'].alias(f'q{k}'))
    q = pl.DataFrame(parts).to_numpy()
    ok = np.isfinite(q).all(axis=1) & (q >= 0).all(axis=1)
    denominator = np.array([mcc[c] for c in out['county'].to_list()], np.float64)
    truth = np.where(ok, np.mean(np.where(ok[:, None], q, 0.), axis=1) / denominator, np.nan)
    truth[truth > 1] = np.nan
    return truth


# ------------------------------------------------------------------------------------------------ tables
DROPOUT_SEED = 20261006          # archived missing-input-dropout recipe: rng(DROPOUT_SEED + year) over sorted (county, issue)


def _month_frame(tables: TrainingTables, year: int, month: int, config: Config) -> pl.DataFrame:
    """All Task A rows of one month of a fit year (targets in the next year are not built): base, current weather
    (00Z run), lagavg, event and radar columns and the archived truth; no path features yet, nothing filtered."""
    _start, end = year_bounds(year)
    lo = int(datetime(year, month, 1, tzinfo=timezone.utc).timestamp())
    hi = int(datetime(year + (month == 12), month % 12 + 1, 1, tzinfo=timezone.utc).timestamp())
    groups = [(c, day) for c in sorted(config.county_order) for day in range(lo, hi, 86400)]
    frame = native_frame('A', groups, tables.history, tables.mcc, config)
    frame = frame.filter(pl.col('target') < end)
    latest, previous18 = task_a.weather_frames(frame, tables.weather, config, current='b_00z')   # current00_48h
    lagged = with_lagavg(latest, previous18)
    ev, rx, _raw = task_a.group_features(frame, tables.history, tables.radar, config)
    ev_cols, rx_cols = task_a.group_columns(frame, ev, rx)
    truth = legacy_truth_a(tables.outages, tables.mcc, frame.select('county', 'target'))
    return lagged.with_columns(*ev_cols, *rx_cols, pl.Series('truth', truth))


def _month_frame_b(tables: TrainingTables, year: int, month: int, config: Config) -> pl.DataFrame:
    """All Task B native rows (00/06/12/18Z issues, 15..360 min) of one month: base, 00Z-run interpolated weather,
    radar exposure and the archived truth; no process features yet, nothing filtered."""
    from .features.weather import task_b_weather

    _start, end = year_bounds(year)
    lo = int(datetime(year, month, 1, tzinfo=timezone.utc).timestamp())
    hi = int(datetime(year + (month == 12), month % 12 + 1, 1, tzinfo=timezone.utc).timestamp())
    groups = [(c, day + h * 3600) for c in sorted(config.county_order) for day in range(lo, hi, 86400) for h in (0, 6, 12, 18)]
    frame = native_frame('B', groups, tables.history, tables.mcc, config)
    frame = frame.filter(pl.col('target') < end)
    frame = task_b_weather(frame, tables.weather, config.county_order, config.region_of)
    rx = {(c, i): tables.radar.exposure(c, i) for c, i in frame.select('county', 'issue').unique(maintain_order=True).iter_rows()}
    keys = list(zip(frame['county'].to_list(), frame['issue'].to_list()))
    rx_cols = [pl.Series(k, np.array([rx[g][k] for g in keys], np.float64)) for k in RX]
    truth = legacy_truth_a(tables.outages, tables.mcc, frame.select('county', 'target'), offsets=(0,))
    return frame.with_columns(*rx_cols, pl.Series('truth', truth))


def _finite_rows() -> pl.Expr:
    return pl.col('truth').is_finite() & pl.col('persistence').is_finite()


def dropout_draws(year: int, config: Config) -> pl.DataFrame:
    """Per (county, issue) of a fit year: whether weather and whether history inputs are dropped (rate 0.25 each),
    drawn as in the archived recipe (keys sorted, one generator per year)."""
    start, end = year_bounds(year)
    keys = pl.DataFrame([(c, day) for c in sorted(config.county_order) for day in range(start, end, 86400)],
                        schema={'county': pl.String, 'issue': pl.Int64}, orient='row').sort('county', 'issue')
    rng = np.random.default_rng(DROPOUT_SEED + year)
    rate = profile()['members']['task_a_no_history']['input_dropout']
    return keys.with_columns(pl.Series('_drop_weather', rng.random(keys.height) < rate),
                             pl.Series('_drop_history', rng.random(keys.height) < rate))


def _apply_dropout(frame: pl.DataFrame, draws: pl.DataFrame) -> pl.DataFrame:
    from .features.weather import WEATHER_FEATURES

    f = frame.join(draws, on=['county', 'issue'], how='left', maintain_order='left')
    history = [c for c in frame.columns if c.startswith(('hist_', 'roll_', 'slope_'))]
    f = f.with_columns(*[pl.when(pl.col('_drop_weather')).then(float('nan')).otherwise(pl.col(c)).alias(c) for c in WEATHER_FEATURES],
                       *[pl.when(pl.col('_drop_history')).then(float('nan')).otherwise(pl.col(c)).alias(c) for c in history])
    f = f.with_columns(pl.when(pl.col('_drop_weather')).then(0.).otherwise(pl.col('weather_available')).alias('weather_available'),
                       pl.when(pl.col('_drop_history')).then(0.).otherwise(pl.col('hist_available')).alias('hist_available'))
    return f.drop('_drop_weather', '_drop_history')


TABLES = {
    # the archived base chunks: training filter first, then the path features (a_heads.prepare / add_features)
    'task_a_main': {'features': 'task_a_joint_tree', 'order': 'filter, then paths'},
    # the archived missing-input-dropout fit (fit_candidate): dropout, then paths on complete paths, then the filter
    'task_a_dropout': {'features': 'task_a_combined', 'order': 'dropout, then paths, then filter'},
    # the archived B matrices (b_heads.load): training filter first, then the process features
    'task_b_main': {'features': 'task_b_joint_tree', 'order': 'filter, then process features'},
}


def build_table(name: str, tables: TrainingTables, year: int, config: Config, months=range(1, 13)) -> pl.DataFrame:
    features = config.features(TABLES[name]['features'])
    draws = dropout_draws(year, config) if name == 'task_a_dropout' else None
    parts = []
    for month in months:
        f = _month_frame_b(tables, year, month, config) if name.startswith('task_b') else _month_frame(tables, year, month, config)
        if name == 'task_b_main':
            f = add_process_features(f.filter(_finite_rows()))
        elif name == 'task_a_main':
            f = add_path_features(f.filter(_finite_rows()))
        else:
            f = add_path_features(_apply_dropout(f, draws)).filter(_finite_rows())
        parts.append(f.select(*KEY, 'target', 'truth', 'persistence', *[pl.col(c).cast(pl.Float32) for c in features]))
    out = pl.concat(parts).sort(KEY)
    assert out['target'].max() < year_bounds(year)[1]
    return out


def write_table(name: str, year: int, inputs: Path, training: Path, out: Path) -> dict:
    t0 = time.time()
    config = Config.load(verify_models=False)
    tables = TrainingTables(inputs, training, config)
    frame = build_table(name, tables, year, config)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f'{name}_{year}.parquet'
    frame.write_parquet(path)
    info = {'table': name, 'year': year, 'rows': frame.height, 'counties': frame['county'].n_unique(),
            'features': TABLES[name]['features'], 'order': TABLES[name]['order'],
            'inputs_manifest_sha256': tables.digests['inputs'], 'training_manifest_sha256': tables.digests['training'],
            'table_sha256': sha256(path), 'seconds': round(time.time() - t0),
            'peak_rss_gb': round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2, 2)}
    path.with_suffix('.json').write_text(json.dumps(info, indent=2) + '\n')
    return info


# ------------------------------------------------------------------------------------------------ fit
def label(kind: str, truth: np.ndarray, persistence: np.ndarray, config: Config) -> np.ndarray:
    """Training target of a recipe kind (archived definitions)."""
    if kind.startswith('winsor_'):                       # Tweedie on 1000 x min(truth, cap)
        return (np.minimum(truth, float('0.' + kind.split('_')[1])) * 1000).astype(np.float32)
    if kind == 'binary_q95':                             # 1[truth >= Q95]
        return (truth >= config['constants']['q95']).astype(np.float32)
    if kind == 'log_ratio':
        return np.log((truth + 1e-4) / (persistence + 1e-4)).astype(np.float32)
    raise ValueError(kind)


def output(kind: str, raw: np.ndarray, persistence: np.ndarray) -> np.ndarray:
    """Booster output on the member's own scale before clipping (proportion; probability for binary_q95)."""
    if kind.startswith('winsor_'):
        return raw.astype(np.float64) / 1000
    if kind == 'log_ratio':
        return (np.nan_to_num(persistence, nan=0.) + 1e-4) * np.exp(np.clip(raw.astype(np.float64), -12, 12)) - 1e-4
    return raw.astype(np.float64)


def _iterator(paths: list[Path], features: list[str], kind: str, config: Config):
    import cupy as cp
    import xgboost as xgb

    class Chunks(xgb.DataIter):     # one chunk per fit year, on the GPU, as in the archived DataIter
        def __init__(self):
            self.i = 0
            super().__init__()

        def next(self, input_data):
            if self.i == len(paths):
                return False
            f = pl.read_parquet(paths[self.i])
            x = f.select(features).to_numpy().astype(np.float32)
            y = label(kind, f['truth'].to_numpy(), f['persistence'].to_numpy(), config)
            input_data(data=cp.asarray(x), label=cp.asarray(y), weight=cp.asarray(np.ones(len(y), np.float32)))
            self.i += 1
            return True

        def reset(self):
            self.i = 0
    return Chunks()


def fit(member: str, tables_dir: Path, out: Path, years=(2022, 2023, 2024)) -> dict:
    import xgboost as xgb

    t0 = time.time()
    p = profile()
    recipe = p['members'][member]
    config = Config.load(verify_models=False)
    features = config.features(recipe['features'])
    paths = [Path(tables_dir) / f"{recipe['table']}_{y}.parquet" for y in years]
    data = xgb.QuantileDMatrix(_iterator(paths, features, recipe['label'], config), max_bin=p['params']['max_bin'])
    data.feature_names = features
    params = p['params'] | recipe['objective']
    booster = xgb.train(params, data, num_boost_round=recipe['rounds'])
    out.mkdir(parents=True, exist_ok=True)
    path = out / f'{member}.ubj'
    booster.save_model(path)
    info = {'member': member, 'years': list(years), 'rows': data.num_row(), 'params': params, 'rounds': recipe['rounds'],
            'label': recipe['label'], 'tables_sha256': {q.name: sha256(q) for q in paths}, 'model_sha256': sha256(path),
            'xgboost': xgb.__version__, 'seconds': round(time.time() - t0),
            'peak_rss_gb': round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2, 2)}
    if recipe['label'] == 'binary_q95':                  # the mixture levels of the member, from the same rows
        t = pl.concat([pl.read_parquet(q, columns=['truth']) for q in paths])['truth'].to_numpy()
        q95, cap = config['constants']['q95'], np.minimum(t, .03)
        info['mixture'] = {'mu0': float(cap[t < q95].mean()), 'mu1': float(cap[t >= q95].mean())}
    path.with_suffix('.json').write_text(json.dumps(info, indent=2) + '\n')
    return info


# ------------------------------------------------------------------------------------------------ compare
def compare(member: str, tables_dir: Path, year: int, model: Path) -> dict:
    """Member outputs (own scale, before clipping) of a re-fitted and the frozen booster on a panel: diagnostics."""
    import xgboost as xgb

    p = profile()
    recipe = p['members'][member]
    config = Config.load(verify_models=False)
    features = config.features(recipe['features'])
    frame = pl.read_parquet(Path(tables_dir) / f"{recipe['table']}_{year}.parquet")
    x = xgb.DMatrix(frame.select(features).to_numpy().astype(np.float32), feature_names=features)
    out = {}
    for name, path in (('refit', Path(model)), ('frozen', PACKAGE_ROOT / recipe['frozen'])):
        b = xgb.Booster()
        b.load_model(path)
        out[name] = output(recipe['label'], b.predict(x), frame['persistence'].to_numpy())
    dx = np.abs(out['refit'] - out['frozen'])
    result = {'member': member, 'panel_year': year, 'rows': frame.height, 'model_sha256': sha256(model),
              'frozen_sha256': sha256(PACKAGE_ROOT / recipe['frozen']), 'scale': 'probability' if recipe['label'] == 'binary_q95' else 'proportion',
              'max_abs_d': float(dx.max()), 'p99_abs_d': float(np.quantile(dx, .99)), 'mean_abs_d': float(dx.mean()),
              'correlation': float(np.corrcoef(out['refit'], out['frozen'])[0, 1])}
    if recipe['label'] != 'binary_q95':
        risk = config['risk']
        x0 = np.array([float(v) for v in risk['x0'].values()])
        sig = lambda v: 1 / (1 + np.exp(-np.clip(risk['k'] * (np.clip(v, 0, 1)[:, None] - x0), -700, 700)))  # noqa: E731
        drisk = np.abs(sig(out['refit']) - sig(out['frozen']))
        result |= {'max_abs_drisk': float(drisk.max()), 'p99_abs_drisk': float(np.quantile(drisk, .99)),
                   'rows_risk_side_flip': int(((sig(out['refit']) >= .5) != (sig(out['frozen']) >= .5)).any(axis=1).sum())}
    gates = p['gates']['member']
    result['within_member_gates'] = bool(dx.max() <= gates['max_abs_dx'] and result.get('max_abs_drisk', 0) <= gates['max_abs_drisk'])
    return result


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = p.add_subparsers(dest='command', required=True)
    t = sub.add_parser('table')
    t.add_argument('table', choices=sorted(TABLES))
    t.add_argument('--year', type=int, required=True)
    t.add_argument('--inputs', type=Path, required=True)
    t.add_argument('--training', type=Path, required=True)
    t.add_argument('--out', type=Path, required=True)
    f = sub.add_parser('fit')
    f.add_argument('member')
    f.add_argument('--tables', type=Path, required=True)
    f.add_argument('--out', type=Path, required=True)
    c = sub.add_parser('compare')
    c.add_argument('member')
    c.add_argument('--tables', type=Path, required=True)
    c.add_argument('--year', type=int, required=True)
    c.add_argument('--model', type=Path, required=True)
    c.add_argument('--out', type=Path, required=True)
    a = p.parse_args(argv)
    if a.command == 'table':
        result = write_table(a.table, a.year, a.inputs, a.training, a.out)
    elif a.command == 'fit':
        result = fit(a.member, a.tables, a.out)
    else:
        result = compare(a.member, a.tables, a.year, a.model)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'features'}, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
