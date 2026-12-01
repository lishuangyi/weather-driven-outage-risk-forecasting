"""Re-fitting the frozen v1.0.0 ensemble from its recorded recipes (configs/reproduction.json).

    python -m outage_forecast.reproduce table task_a_joint_tree --year 2024 \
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
from .features.radar import RadarSeries
from .features.weather import add_path_features, with_lagavg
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


def legacy_truth_a(outages: pl.DataFrame, mcc: dict[str, int], keys: pl.DataFrame) -> np.ndarray:
    """Task A truth of the archived training builder: the mean of the counts at T-45, T-30, T-15 and T divided by the
    denominator, when all four exist and are >= 0; a mean above 1 is missing. keys: county, target."""
    counts = (outages.filter(pl.col('count').is_not_null())
              .sort('county', 'timestamp_s', 'source_s', 'row')
              .unique(['county', 'timestamp_s'], keep='last', maintain_order=True)
              .select('county', pl.col('timestamp_s').cast(pl.Int64).alias('t'), pl.col('count').cast(pl.Float64)))
    out = keys.select('county', 'target').with_row_index('_i')
    parts = []
    for k, offset in enumerate((2700, 1800, 900, 0)):
        parts.append(out.with_columns((pl.col('target') - offset).alias('t'))
                     .join(counts, on=['county', 't'], how='left').sort('_i')['count'].alias(f'q{k}'))
    q = pl.DataFrame(parts).to_numpy()
    ok = np.isfinite(q).all(axis=1) & (q >= 0).all(axis=1)
    denominator = np.array([mcc[c] for c in out['county'].to_list()], np.float64)
    truth = np.where(ok, np.mean(np.where(ok[:, None], q, 0.), axis=1) / denominator, np.nan)
    truth[truth > 1] = np.nan
    return truth


# ------------------------------------------------------------------------------------------------ tables
def task_a_joint_table(tables: TrainingTables, year: int, config: Config, months=range(1, 13)) -> pl.DataFrame:
    """Training rows of the Task A joint tree for one fit year (configs/reproduction.json, task_a_joint_tree)."""
    start, end = year_bounds(year)
    features = config.features('task_a_joint_tree')
    counties = sorted(config.county_order)
    parts = []
    for month in months:
        lo = int(datetime(year, month, 1, tzinfo=timezone.utc).timestamp())
        hi = int(datetime(year + (month == 12), month % 12 + 1, 1, tzinfo=timezone.utc).timestamp())
        groups = [(c, day) for c in counties for day in range(lo, hi, 86400)]
        frame = native_frame('A', groups, tables.history, tables.mcc, config)
        frame = frame.filter(pl.col('target') < end)                      # targets in the next year are not built
        latest, previous18 = task_a.weather_frames(frame, tables.weather, config, current='b_00z')   # current00_48h
        lagged = with_lagavg(latest, previous18)
        ev, rx, _raw = task_a.group_features(frame, tables.history, tables.radar, config)
        ev_cols, rx_cols = task_a.group_columns(frame, ev, rx)
        lagged = lagged.with_columns(*ev_cols, *rx_cols)
        truth = legacy_truth_a(tables.outages, tables.mcc, frame.select('county', 'target'))
        lagged = lagged.with_columns(pl.Series('truth', truth))
        kept = lagged.filter(pl.col('truth').is_finite() & pl.col('persistence').is_finite())   # training filter ...
        kept = add_path_features(kept)                                                          # ... before the paths
        parts.append(kept.select(*KEY, 'target', 'truth', 'persistence',
                                 *[pl.col(c).cast(pl.Float32) for c in features]))
    out = pl.concat(parts).sort(KEY)
    assert out['target'].max() < end
    return out


def write_table(member: str, year: int, inputs: Path, training: Path, out: Path) -> dict:
    t0 = time.time()
    config = Config.load(verify_models=False)
    tables = TrainingTables(inputs, training, config)
    if member != 'task_a_joint_tree':
        raise ValueError(member)
    frame = task_a_joint_table(tables, year, config)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f'{member}_{year}.parquet'
    frame.write_parquet(path)
    info = {'member': member, 'year': year, 'rows': frame.height, 'counties': frame['county'].n_unique(),
            'features': config.features('task_a_joint_tree'), 'inputs_manifest_sha256': tables.digests['inputs'],
            'training_manifest_sha256': tables.digests['training'], 'table_sha256': sha256(path),
            'seconds': round(time.time() - t0), 'peak_rss_gb': round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2, 2)}
    path.with_suffix('.json').write_text(json.dumps(info, indent=2) + '\n')
    return info


# ------------------------------------------------------------------------------------------------ fit
def _iterator(paths: list[Path], features: list[str]):
    import xgboost as xgb

    class Chunks(xgb.DataIter):
        def __init__(self):
            self.i = 0
            super().__init__()

        def next(self, input_data):
            if self.i == len(paths):
                return False
            f = pl.read_parquet(paths[self.i])
            x = f.select(features).to_numpy().astype(np.float32)
            y = (np.minimum(f['truth'].to_numpy(), .03) * 1000).astype(np.float32)
            input_data(data=x, label=y, weight=np.ones(len(y), np.float32))
            self.i += 1
            return True

        def reset(self):
            self.i = 0
    return Chunks()


def fit(member: str, tables_dir: Path, out: Path, years=(2022, 2023, 2024)) -> dict:
    import xgboost as xgb

    t0 = time.time()
    recipe = profile()['members'][member]
    config = Config.load(verify_models=False)
    features = config.features('task_a_joint_tree')
    paths = [Path(tables_dir) / f'{member}_{y}.parquet' for y in years]
    data = xgb.QuantileDMatrix(_iterator(paths, features), max_bin=recipe['params']['max_bin'])
    data.feature_names = features
    booster = xgb.train(dict(recipe['params']), data, num_boost_round=recipe['rounds'])
    out.mkdir(parents=True, exist_ok=True)
    path = out / f'{member}.ubj'
    booster.save_model(path)
    info = {'member': member, 'years': list(years), 'rows': data.num_row(), 'params': recipe['params'],
            'rounds': recipe['rounds'], 'tables_sha256': {p.name: sha256(p) for p in paths}, 'model_sha256': sha256(path),
            'xgboost': xgb.__version__, 'seconds': round(time.time() - t0),
            'peak_rss_gb': round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2, 2)}
    path.with_suffix('.json').write_text(json.dumps(info, indent=2) + '\n')
    return info


# ------------------------------------------------------------------------------------------------ compare
def compare(member: str, tables_dir: Path, year: int, model: Path, reference: Path | None = None) -> dict:
    """Raw member outputs (proportion scale, before clipping) of a re-fitted and the frozen booster on a panel."""
    import xgboost as xgb

    config = Config.load(verify_models=False)
    features = config.features('task_a_joint_tree')
    frame = pl.read_parquet(Path(tables_dir) / f'{member}_{year}.parquet')
    x = xgb.DMatrix(frame.select(features).to_numpy().astype(np.float32), feature_names=features)
    out = {}
    for name, path in (('refit', Path(model)), ('frozen', Path(reference or PACKAGE_ROOT / config['task_a']['members']['joint_tree']['path']))):
        b = xgb.Booster()
        b.load_model(path)
        out[name] = b.predict(x).astype(np.float64) / 1000
    dx = np.abs(out['refit'] - out['frozen'])
    risk = config['risk']
    x0 = np.array([float(v) for v in risk['x0'].values()])
    sig = lambda v: 1 / (1 + np.exp(-np.clip(risk['k'] * (np.clip(v, 0, 1)[:, None] - x0), -700, 700)))  # noqa: E731
    drisk = np.abs(sig(out['refit']) - sig(out['frozen']))
    gates = profile()['gates']['member']
    return {'member': member, 'panel_year': year, 'rows': frame.height, 'model_sha256': sha256(model),
            'max_abs_dx': float(dx.max()), 'p99_abs_dx': float(np.quantile(dx, .99)), 'mean_abs_dx': float(dx.mean()),
            'max_abs_drisk': float(drisk.max()), 'p99_abs_drisk': float(np.quantile(drisk, .99)),
            'rows_risk_side_flip': int(((sig(out['refit']) >= .5) != (sig(out['frozen']) >= .5)).any(axis=1).sum()),
            'gates': gates, 'passes': bool(dx.max() <= gates['max_abs_dx'] and drisk.max() <= gates['max_abs_drisk'])}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = p.add_subparsers(dest='command', required=True)
    t = sub.add_parser('table')
    t.add_argument('member')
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
        result = write_table(a.member, a.year, a.inputs, a.training, a.out)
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
