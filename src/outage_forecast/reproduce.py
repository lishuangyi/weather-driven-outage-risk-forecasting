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
import hashlib
import json
import resource
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl

from .config import PACKAGE_ROOT, Config
from .features import task_a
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
    # the archived GRU input (neural.pack over the whole matrix): every row, paths on complete paths, no filter; the
    # training mask (truth and persistence finite) is applied inside the sequences
    'task_a_sequence': {'features': 'task_a_combined', 'order': 'paths on complete paths, no filter'},
    # the archived fit_candidate (official_window_optimization_20261006/experiment.py) with feature_group 'combined':
    # paths on complete paths, then the training filter (the delivered no-radar event tree, a_rejudge_20261017/cap030_ev)
    'task_a_fullpath': {'features': 'task_a_event_tree', 'order': 'paths on complete paths, then filter'},
    # the archived B matrices (b_heads.load): training filter first, then the process features
    'task_b_main': {'features': 'task_b_joint_tree', 'order': 'filter, then process features'},
    # the archived B GRU input (bnn.read: the whole B matrix, base columns only), mask applied inside the sequences
    'task_b_sequence': {'features': 'task_b_base', 'order': 'no filter, no process features'},
}


def build_table(name: str, tables: TrainingTables, year: int, config: Config, months=range(1, 13)) -> pl.DataFrame:
    features = config.features(TABLES[name]['features'])
    draws = dropout_draws(year, config) if name == 'task_a_dropout' else None
    parts = []
    for month in months:
        f = _month_frame_b(tables, year, month, config) if name.startswith('task_b') else _month_frame(tables, year, month, config)
        if name == 'task_b_main':
            f = add_process_features(f.filter(_finite_rows()))
        elif name == 'task_b_sequence':
            pass
        elif name == 'task_a_sequence':
            f = add_path_features(f)
        elif name == 'task_a_fullpath':
            f = add_path_features(f).filter(_finite_rows())
        elif name == 'task_a_main':
            f = add_path_features(f.filter(_finite_rows()))
        else:
            f = add_path_features(_apply_dropout(f, draws)).filter(_finite_rows())
        parts.append(f.select(*KEY, 'target', 'truth', 'persistence', *[pl.col(c).cast(pl.Float32) for c in features]))
    out = pl.concat(parts).sort(KEY)
    assert out['target'].max() < year_bounds(year)[1]
    return out


def sequence_state(tables: TrainingTables, keys: pl.DataFrame, config: Config) -> dict:
    """GRU history (7 days, 240 x 6) and the 11 event-state values per (county, issue), as at inference."""
    from .features import history as hist

    raws = []
    for county, issue in keys.iter_rows():
        ts, counts = tables.history.at(county, int(issue))
        ts, counts = hist.whole_seconds(ts, counts)
        raws.append(hist.raw_sequence(ts, counts / config.denominators[county], int(issue)))
    h, state, x0 = hist.sequence_inputs(np.stack(raws), keys['issue'].to_numpy(), config['constants']['q95'])
    return {'county': keys['county'].to_numpy().astype(str), 'issue': keys['issue'].to_numpy(), 'hist': h,
            'state': state.astype(np.float32), 'x0': np.asarray(x0, np.float32)}


def write_table(name: str, year: int, inputs: Path, training: Path, out: Path) -> dict:
    t0 = time.time()
    config = Config.load(verify_models=False)
    tables = TrainingTables(inputs, training, config)
    frame = build_table(name, tables, year, config)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f'{name}_{year}.parquet'
    frame.write_parquet(path)
    if name.endswith('_sequence'):
        keys = frame.select('county', 'issue').unique(maintain_order=True)
        np.savez(path.with_suffix('.state.npz'), **sequence_state(tables, keys, config))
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


def training_rows(paths: list[Path], columns: list[str], row_order: str) -> pl.DataFrame:
    """The fit years concatenated in the archived row order: 'year' = year by year, each sorted by (county, issue,
    lead); 'county' = all years sorted together by (county, issue, lead), as after the archived B process features."""
    f = pl.concat([pl.read_parquet(q, columns=[*KEY, 'truth', 'persistence', *[c for c in columns if c not in KEY]]) for q in paths])
    if row_order == 'county':
        f = f.sort(KEY, maintain_order=True)
    elif row_order != 'year':
        raise ValueError(row_order)
    return f


def fit(member: str, tables_dir: Path, out: Path, years=(2022, 2023, 2024)) -> dict:
    import xgboost as xgb

    t0 = time.time()
    p = profile()
    recipe = p['members'][member]
    config = Config.load(verify_models=False)
    features = config.features(recipe['features'])
    paths = [Path(tables_dir) / f"{recipe['table']}_{y}.parquet" for y in years]
    if recipe['matrix'] == 'year_chunks':       # a_heads.prepare / run_decay.Feed: one chunk per year, unit weights
        data = xgb.QuantileDMatrix(_iterator(paths, features, recipe['label'], config), max_bin=p['params']['max_bin'])
    else:                                       # fit_candidate / b_heads.booster: one GPU array, no weights
        import cupy as cp

        f = training_rows(paths, features, recipe['row_order'])
        x = f.select(features).to_numpy().astype(np.float32)
        x[~np.isfinite(x)] = np.nan
        y = label(recipe['label'], f['truth'].to_numpy(), f['persistence'].to_numpy(), config)
        del f
        data = xgb.QuantileDMatrix(cp.asarray(x), label=cp.asarray(y), max_bin=p['params']['max_bin'])
        del x, y
    data.feature_names = features
    params = p['params'] | recipe['objective']
    booster = xgb.train(params, data, num_boost_round=recipe['rounds'])
    booster.feature_names = None          # saved like the frozen boosters; the order is the recipe's feature schema
    out.mkdir(parents=True, exist_ok=True)
    path = out / f'{member}.ubj'
    booster.save_model(path)
    info = {'member': member, 'years': list(years), 'rows': data.num_row(), 'params': params, 'rounds': recipe['rounds'],
            'label': recipe['label'], 'matrix': recipe['matrix'], 'row_order': recipe.get('row_order'), 'tables_sha256': {q.name: sha256(q) for q in paths}, 'model_sha256': sha256(path),
            'xgboost': xgb.__version__, 'seconds': round(time.time() - t0),
            'peak_rss_gb': round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2, 2)}
    if recipe['label'] == 'binary_q95':                  # the mixture levels of the member, from the same rows
        t = pl.concat([pl.read_parquet(q, columns=['truth']) for q in paths])['truth'].to_numpy()
        q95, cap = config['constants']['q95'], np.minimum(t, .03)
        info['mixture'] = {'mu0': float(cap[t < q95].mean()), 'mu1': float(cap[t >= q95].mean())}
    path.with_suffix('.json').write_text(json.dumps(info, indent=2) + '\n')
    return info


# ------------------------------------------------------------------------------------------------ GRU
def pack(frame: pl.DataFrame, features: list[str], leads: int, lead_step: int, county_order: list[str],
         denominators: dict, mean=None, std=None, dtype=np.float32) -> dict:
    """Sequences of the archived neural.pack: one per (county, issue), x standardised (mean / std over the rows with a
    training label, NaN -> 0, clipped to [-8, 8]), y, the label mask (truth and persistence finite), present."""
    frame = frame.sort('county', 'issue', 'lead_minutes')
    keys = frame.select('county', 'issue').unique(maintain_order=True).with_row_index('sequence')
    sid = frame.select('county', 'issue').join(keys, on=['county', 'issue'], maintain_order='left')['sequence'].to_numpy()
    lead = frame['lead_minutes'].to_numpy() // lead_step - 1
    raw = frame.select(features).to_numpy().astype(np.float32)
    raw[~np.isfinite(raw)] = np.nan
    label = frame['truth'].to_numpy()
    valid = np.isfinite(label) & np.isfinite(frame['persistence'].to_numpy())
    if mean is None:
        mean = np.nan_to_num(np.nanmean(raw[valid], axis=0), nan=0.)
        std = np.nanstd(raw[valid], axis=0)
        std = np.where(np.isfinite(std) & (std > 1e-6), std, 1.)
    n = keys.height
    x = np.zeros((n, leads, len(features)), dtype)
    x[sid, lead] = np.clip(np.nan_to_num((raw - mean) / std, nan=0.), -8, 8).astype(dtype)
    y = np.zeros((n, leads), np.float32)
    y[sid, lead] = np.nan_to_num(label, nan=0.)
    mask = np.zeros((n, leads), bool)
    mask[sid, lead] = valid
    present = np.zeros((n, leads), bool)
    present[sid, lead] = True
    index = {c: i for i, c in enumerate(county_order)}
    time_cols = ['issue_sin', 'issue_cos', 'day_sin', 'day_cos']
    time_features = frame.group_by('county', 'issue', maintain_order=True).agg(pl.col(c).first() for c in time_cols)
    return {'keys': keys.drop('sequence'), 'x': x, 'y': y, 'mask': mask, 'present': present,
            'county': np.array([index[c] for c in keys['county']], np.int64),
            'denominator': np.array([denominators[c] for c in keys['county']], np.float32),
            'time': time_features.select(time_cols).to_numpy().astype(np.float32), 'mean': mean, 'std': std}


def normaliser(paths: list[Path], features: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Mean and population standard deviation of each feature over the rows with a training label, from per-year sums
    (archived bnn_v.normaliser; the same quantities as neural.pack's nanmean / nanstd, without holding every year)."""
    s = np.zeros(len(features))
    ss = np.zeros(len(features))
    n = np.zeros(len(features))
    for q in paths:
        f = pl.read_parquet(q, columns=['truth', 'persistence', *features])
        raw = f.select(features).to_numpy().astype(np.float32).astype(np.float64)
        raw = raw[np.isfinite(f['truth'].to_numpy()) & np.isfinite(f['persistence'].to_numpy())]
        ok = np.isfinite(raw)
        r = np.where(ok, raw, 0.)
        s += r.sum(0)
        ss += (r * r).sum(0)
        n += ok.sum(0)
        del f, raw, ok, r
    mean = np.where(n > 0, s / np.maximum(n, 1), 0.)
    std = np.sqrt(np.maximum(ss / np.maximum(n, 1) - mean ** 2, 0.))
    return mean, np.where(np.isfinite(std) & (std > 1e-6), std, 1.)


def normaliser_nanmean(paths: list[Path], features: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """The archived neural.pack normaliser: numpy nanmean / nanstd of the float32 feature rows with a training label,
    over all fit years at once (only those rows are held). The GRU fit is sensitive to the last bits of these values:
    the per-year float64 sums of `normaliser` give a visibly different Task A network."""
    raws, keys = [], []
    for q in paths:
        f = pl.read_parquet(q, columns=[*KEY, 'truth', 'persistence', *features])
        ok = np.isfinite(f['truth'].to_numpy()) & np.isfinite(f['persistence'].to_numpy())
        raw = f.select(features).to_numpy().astype(np.float32)[ok]
        raw[~np.isfinite(raw)] = np.nan
        raws.append(raw)
        keys.append(f.filter(pl.Series(ok)).select(KEY))
        del f
    # neural.pack reduces over the frame sorted by (county, issue, lead) across the concatenated years; float32
    # reductions depend on the order (sorting moves the log_mcc mean onto the frozen value)
    order = pl.concat(keys).with_row_index('i').sort(KEY, maintain_order=True)['i'].to_numpy()
    raw = np.concatenate(raws)[order]
    del raws, keys
    mean = np.nan_to_num(np.nanmean(raw, axis=0), nan=0.)
    std = np.nanstd(raw, axis=0)
    return mean, np.where(np.isfinite(std) & (std > 1e-6), std, 1.)


def pack_years(paths: list[Path], features: list[str], recipe: dict, config: Config, norm=None, dtype=None) -> dict:
    """pack() per fit year with one normaliser, concatenated (bounded memory). dtype: of x (default: the recipe's
    training dtype; evaluation uses float32, as inference does)."""
    if norm is None:
        norm = normaliser_nanmean(paths, features) if recipe['normaliser_method'] == 'nanmean' else normaliser(paths, features)
    mean, std = norm
    if dtype is None:
        dtype = np.float16 if recipe.get('x_dtype') == 'float16' else np.float32
    parts = []
    for q in paths:
        f = pl.read_parquet(q, columns=[*KEY, 'truth', 'persistence', *features])
        parts.append(pack(f, features, recipe['leads'], recipe['lead_step_minutes'], config.county_order, config.denominators,
                          mean, std, dtype))
        del f
    d = {k: np.concatenate([p_[k] for p_ in parts]) for k in ('x', 'y', 'mask', 'present', 'county', 'denominator', 'time')}
    d['keys'] = pl.concat([p_['keys'] for p_ in parts])
    if recipe.get('sequence_order') == 'county':
        # neural.pack sorted the concatenated years by (county, issue): every year of a county together. The sampler
        # draws sequence indices, so the order decides which sequences form each batch.
        order = d['keys'].with_row_index('i').sort('county', 'issue')['i'].to_numpy()
        d = {k: v[order] if isinstance(v, np.ndarray) else v for k, v in d.items()}
        d['keys'] = d['keys'][order]
    d['mean'], d['std'] = mean, std
    return d


def fit_gru(member: str, tables_dir: Path, out: Path, years=(2022, 2023, 2024)) -> dict:
    """Re-fit a GRU history network with the archived loop (agru_formal.fit): severity-weighted sampling with
    replacement, AdamW, batch 128, fp16 autocast, gradient clipping, strict determinism."""
    import os

    import torch
    import torch.nn.functional as F

    from .models.networks import HistoryGRUForecaster

    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    torch.set_num_threads(4)
    t0 = time.time()
    p = profile()
    recipe = p['members'][member]
    config = Config.load(verify_models=False)
    features = config.features(recipe['features'])
    paths = [Path(tables_dir) / f"{recipe['table']}_{y}.parquet" for y in years]
    d = pack_years(paths, features, recipe, config)
    states = [np.load(q.with_suffix('.state.npz'), allow_pickle=False) for q in paths]
    st_keys = pl.DataFrame({'county': np.concatenate([z['county'] for z in states]), 'issue': np.concatenate([z['issue'] for z in states])})
    order = d['keys'].join(st_keys.with_row_index('i'), on=['county', 'issue'], how='left', maintain_order='left')['i'].to_numpy()
    hist_all = np.concatenate([z['hist'] for z in states])[order]
    state_all = np.concatenate([z['state'] for z in states])[order]
    s_mean, s_std = state_all.mean(0), state_all.std(0) + 1e-6
    state_all = ((state_all - s_mean) / s_std).astype(np.float32)

    seed = p['params']['seed']
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    gen = torch.Generator(device='cuda')
    gen.manual_seed(seed)
    model = HistoryGRUForecaster(features, leads=recipe['leads']).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=recipe['lr'], weight_decay=recipe['weight_decay'])
    scaler = torch.amp.GradScaler('cuda')
    t = {k: torch.as_tensor(d[k], device='cuda') for k in ('x', 'y', 'mask', 'present', 'county', 'denominator', 'time')}
    t['hist'], t['state'] = torch.as_tensor(hist_all, device='cuda'), torch.as_tensor(state_all, device='cuda')
    n = t['x'].shape[0]
    q95, q99 = config['constants']['q95'], recipe['q99']
    for _epoch in range(recipe['epochs']):
        severity = t['y'].masked_fill(~t['mask'], 0).max(1).values
        weights = (1 + 2 * (severity >= q95) + 3 * (severity >= q99)).float()
        order = torch.multinomial(weights, n, replacement=True, generator=gen)
        for o in range(0, n, recipe['batch']):
            idx = order[o:o + recipe['batch']]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda', dtype=torch.float16):
                zp, zc = model.heads(t['x'][idx].float(), t['county'][idx], t['time'][idx], t['denominator'][idx], t['present'][idx],
                                     t['hist'][idx].float(), t['state'][idx])
                y, w = t['y'][idx], t['mask'][idx].float()
                prop = F.smooth_l1_loss(zp.float(), torch.log1p(y / 1e-4), reduction='none', beta=.25)
                count = F.smooth_l1_loss(zc.float(), torch.log1p(y * t['denominator'][idx, None] / 10), reduction='none', beta=.35)
                loss = ((prop + .55 * count) * w).sum() / w.sum().clamp_min(1)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            scaler.step(optimizer)
            scaler.update()
    out.mkdir(parents=True, exist_ok=True)
    weights_path, norm_path = out / f'{member}.pt', out / f'{member}.normalizer.npz'
    torch.save(model.state_dict(), weights_path)
    # feature normaliser in its computed precision (Task A float32 nanmean, Task B float64 sums, as in the frozen files)
    np.savez(norm_path, feature_mean=d['mean'], feature_std=d['std'],
             state_mean=s_mean.astype(np.float32), state_std=s_std.astype(np.float32))
    info = {'member': member, 'years': list(years), 'sequences': int(n), 'labelled_steps': int(d['mask'].sum()),
            'recipe': {k: v for k, v in recipe.items() if k not in ('frozen', 'script')},
            'weights_sha256': sha256(weights_path), 'normalizer_sha256': sha256(norm_path), 'torch': torch.__version__,
            'seconds': round(time.time() - t0), 'peak_vram_gb': round(torch.cuda.max_memory_allocated() / 1024 ** 3, 2),
            'peak_rss_gb': round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2, 2)}
    out.joinpath(f'{member}.json').write_text(json.dumps(info, indent=2) + '\n')
    return info


# ------------------------------------------------------------------------------------------------ Task B no-radar families
UP_LADDER = [0., 1e-4, 3e-4, 8e-4, 2e-3, 5e-3]                    # archived b_heads.UP_LADDER
LEVEL_LADDER_EXTRA = [1e-4, 2e-4, 4e-4, None, 1.5e-3, 2.5e-3, 0.004836270667677818, 0.008469376245163527, 1.5e-2, 3e-2]


def level_ladder(config: Config) -> list[float]:
    return [config['constants']['q95'] if c is None else c for c in LEVEL_LADDER_EXTRA]


def family_frames(recipe: dict, region_counties, tables_dir: Path, config: Config, years) -> list[pl.DataFrame]:
    """Per fit year: the training rows of one family and region (archived b_heads.load + b_rxladder.with_rx)."""
    features = config.features(recipe['features'])
    out = []
    for y in years:
        f = pl.read_parquet(Path(tables_dir) / f'task_b_main_{y}.parquet')
        if region_counties is not None:
            f = f.filter(pl.col('county').is_in(region_counties))
        if recipe.get('lead_range'):
            lo, hi = recipe['lead_range']
            f = f.filter((pl.col('lead_minutes') > lo) & (pl.col('lead_minutes') <= hi))
        if recipe['process']:      # process features recomputed on the kept rows (the archived load filtered first)
            process = [c for c in config.features('task_b_joint_tree') if c not in config.features('task_b_base') and c not in RX]
            f = add_process_features(f.drop(process))
        if recipe['radar'] == 'summer':   # exposure only for issues of 06-01..08-31, NaN otherwise
            d = pl.from_epoch('issue', time_unit='s').dt.month()
            f = f.with_columns(*[pl.when(d.is_between(6, 8)).then(pl.col(c)).otherwise(None).alias(c) for c in RX])
        out.append(f.select(*KEY, 'truth', 'persistence', *features))
    return out


def fit_family(member: str, tables_dir: Path, out: Path, years=(2022, 2023, 2024)) -> dict:
    """One Task B no-radar family (archived b_heads.fit_family): ladder = 6 rise exceedance heads, a fall gate and a
    fall severity head and the tail constant; level = 10 level exceedance heads. Per region for regional families.
    As in b_heads, the region's rows are one GPU array (years concatenated; sorted together by (county, issue, lead)
    when the family has process features, whose archived computation sorts the whole frame), reused by every head;
    the fall severity head is fitted on the falling rows only."""
    import cupy as cp
    import xgboost as xgb

    t0 = time.time()
    p = profile()
    recipe = p['members'][member]
    config = Config.load(verify_models=False)
    features = config.features(recipe['features'])
    regions = {'shared40': None} if recipe['scope'] == 'shared40' else {r: config['regions'][r] for r in sorted(config['regions'])}
    family = recipe['family']
    info = {'member': member, 'regions': {}, 'params': p['params'], 'rounds': recipe['rounds'], 'row_order': recipe['row_order']}
    for region, counties in regions.items():
        f = pl.concat(family_frames(recipe, counties, tables_dir, config, years))
        if recipe['row_order'] == 'county':
            f = f.sort(KEY, maintain_order=True)
        x = f.select(features).to_numpy().astype(np.float32)
        x[~np.isfinite(x)] = np.nan
        truth = f['truth'].to_numpy()
        delta = truth - f['persistence'].to_numpy()
        rows = len(truth)
        del f
        gx = cp.asarray(x)
        del x
        heads = {}
        if recipe['design'] == 'ladder':
            falling = -delta > 0
            heads['down_gate'] = ('binary:logistic', falling.astype(np.float32), None)
            heads['down_severity'] = ('reg:squarederror', np.log1p(-delta[falling] * 1000).astype(np.float32), falling)
            for k, m in enumerate(UP_LADDER):
                heads[f'up_{k}'] = ('binary:logistic', (delta > m).astype(np.float32), None)
            constants = {'tail_mean': float((delta[delta > UP_LADDER[-1]] - UP_LADDER[-1]).mean())}
        else:
            constants = {}
            for k, c in enumerate(level_ladder(config)):
                heads[f'level_{k}'] = ('binary:logistic', (truth >= c).astype(np.float32), None)
        directory = out / 'fallback_no_radar' / family / region
        directory.mkdir(parents=True, exist_ok=True)
        for head, (objective, y, subset) in heads.items():
            data = xgb.QuantileDMatrix(gx if subset is None else gx[cp.asarray(subset)], label=cp.asarray(y),
                                       max_bin=p['params']['max_bin'])
            booster = xgb.train(p['params'] | {'objective': objective}, data, num_boost_round=recipe['rounds'])
            booster.save_model(directory / f'{head}.ubj')
            del data
        del gx
        cp.get_default_memory_pool().free_all_blocks()
        info['regions'][region] = {'rows': rows, 'heads': len(heads), 'constants': constants,
                                   'frozen_constants': recipe_constants(config, family, region)}
    info['seconds'] = round(time.time() - t0)
    info['peak_rss_gb'] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2, 2)
    out.joinpath(f'{member}.json').write_text(json.dumps(info, indent=2) + '\n')
    return info


def fit_climatology(member: str, tables_dir: Path, out: Path, years=(2022, 2023, 2024)) -> dict:
    """Task B no-history fallback: mean and median of the training truth per official county and target month (UTC)."""
    t0 = time.time()
    config = Config.load(verify_models=False)
    paths = [Path(tables_dir) / f'task_b_main_{y}.parquet' for y in years]
    f = pl.concat([pl.read_parquet(q, columns=['county', 'target', 'truth']) for q in paths])
    g = (f.filter(pl.col('county').is_in(list(config.counties)))
         .with_columns(pl.from_epoch('target', time_unit='s').dt.month().alias('month'))
         .group_by('county', 'month').agg(pl.col('truth').mean().alias('mean'), pl.col('truth').median().alias('median')))
    values = {}
    for county, month, mean, median in g.sort('county', 'month').iter_rows():
        values.setdefault(county, {})[str(month)] = {'mean': mean, 'median': median}
    out.mkdir(parents=True, exist_ok=True)
    path = out / 'fallback_no_history_climatology.json'
    path.write_text(json.dumps({'fit_years': list(years), 'max_training_target': int(f['target'].max()), 'public_truth_in_fit': False,
                                'training_tables_sha256': [sha256(q) for q in paths], 'unique_training_targets': f.height,
                                'values': values}, indent=1) + '\n')
    info = {'member': member, 'rows': f.height, 'sha256': sha256(path), 'seconds': round(time.time() - t0)}
    frozen_path = PACKAGE_ROOT / profile()['members'][member]['frozen']
    if frozen_path.is_file():     # diagnostic only; the fit does not need the frozen models
        frozen = json.loads(frozen_path.read_text())
        info['frozen_rows'] = frozen['unique_training_targets']
        info['max_abs_difference_to_frozen'] = max(abs(values[c][m][k] - frozen['values'][c][m][k])
                                                    for c in frozen['values'] for m in frozen['values'][c] for k in ('mean', 'median'))
    out.joinpath(f'{member}.json').write_text(json.dumps(info, indent=2) + '\n')
    return info


def recipe_constants(config: Config, family: str, region: str) -> dict:
    return config['task_b']['radar_missing']['families'][family].get('constants', {}).get(region, {})


def compare_gru(member: str, tables_dir: Path, year: int, weights: Path, normalizer: Path) -> dict:
    """Outputs of the re-fitted and the frozen network on the sequences of a panel year, each with its own normaliser."""
    import torch

    from .models.networks import HistoryGRUForecaster

    recipe = profile()['members'][member]
    config = Config.load(verify_models=False)
    features = config.features(recipe['features'])
    path = Path(tables_dir) / f"{recipe['table']}_{year}.parquet"
    st = np.load(path.with_suffix('.state.npz'), allow_pickle=False)
    if member == 'task_a_gru':
        fz = np.load(PACKAGE_ROOT / recipe['frozen_normalizer'])
        frozen = ({k: fz[k] for k in fz.files}, torch.load(PACKAGE_ROOT / recipe['frozen'], map_location='cuda', weights_only=True))
    else:
        ck = torch.load(PACKAGE_ROOT / recipe['frozen'], map_location='cuda', weights_only=True)
        frozen = ({k: ck[k].cpu().numpy() for k in ('feature_mean', 'feature_std', 'state_mean', 'state_std')}, ck['state_dict'])
    rz = np.load(normalizer)
    refit = ({k: rz[k] for k in rz.files}, torch.load(weights, map_location='cuda', weights_only=True))
    preds = {}
    for name, (norm, state_dict) in (('refit', refit), ('frozen', frozen)):
        d = pack_years([path], features, recipe, config, (norm['feature_mean'], norm['feature_std']), dtype=np.float32)
        order = d['keys'].join(pl.DataFrame({'county': st['county'], 'issue': st['issue']}).with_row_index('i'),
                               on=['county', 'issue'], how='left', maintain_order='left')['i'].to_numpy()
        state = ((st['state'][order] - norm['state_mean']) / norm['state_std']).astype(np.float32)
        model = HistoryGRUForecaster(features, leads=recipe['leads']).cuda().eval()
        model.load_state_dict(state_dict)
        out = []
        with torch.no_grad():
            for o in range(0, len(order), 256):
                s_ = slice(o, o + 256)
                out.append(model(torch.as_tensor(d['x'][s_], device='cuda').float(), torch.as_tensor(d['county'][s_], device='cuda'),
                                 torch.as_tensor(d['time'][s_], device='cuda'), torch.as_tensor(d['denominator'][s_], device='cuda'),
                                 torch.as_tensor(d['present'][s_], device='cuda'), torch.as_tensor(st['hist'][order][s_], device='cuda').float(),
                                 torch.as_tensor(state[s_], device='cuda')).float().cpu().numpy())
        preds[name] = np.concatenate(out)[d['mask']].astype(np.float64)
    dx = np.abs(preds['refit'] - preds['frozen'])
    return {'member': member, 'panel_year': year, 'labelled_steps': int(len(dx)), 'mean_abs_d': float(dx.mean()),
            'p99_abs_d': float(np.quantile(dx, .99)), 'max_abs_d': float(dx.max()),
            'correlation': float(np.corrcoef(preds['refit'], preds['frozen'])[0, 1]), 'weights_sha256': sha256(weights)}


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


# ------------------------------------------------------------------------------------------------ export
def export(models: Path, out_models: Path, out_config: Path) -> dict:
    """A runtime configuration with the same members, weights and routes as configs/inference.json, pointing at the
    re-fitted files (copied to `out_models`, inside the package) with their SHA-256 and the re-computed constants."""
    import copy
    import shutil

    import torch

    models, out_models, out_config = Path(models).resolve(), Path(out_models).resolve(), Path(out_config).resolve()
    for q in (out_models, out_config):
        if not q.is_relative_to(PACKAGE_ROOT):
            raise ValueError(f'{q} must be inside the package (configuration paths are relative to it)')
    base = json.loads((PACKAGE_ROOT / 'configs' / 'inference.json').read_text())
    cfg = copy.deepcopy(base)
    rel = lambda q: str(q.relative_to(PACKAGE_ROOT))  # noqa: E731

    def place(src: Path, name: str) -> tuple[str, str]:
        dst = out_models / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        return rel(dst), sha256(dst)

    a, b = cfg['task_a'], cfg['task_b']
    a['members']['joint_tree']['path'], a['members']['joint_tree']['sha256'] = place(models / 'task_a_joint_tree.ubj', 'task_a/joint_tree.ubj')
    a['members']['q95']['path'], a['members']['q95']['sha256'] = place(models / 'task_a_q95.ubj', 'task_a/q95_tail.ubj')
    mixture = json.loads((models / 'task_a_q95.json').read_text())['mixture']
    a['members']['q95']['mu0'], a['members']['q95']['mu1'] = mixture['mu0'], mixture['mu1']
    g = a['members']['gru']
    g['weights'], g['weights_sha256'] = place(models / 'task_a_gru.pt', 'task_a/gru/weights.pt')
    g['normalizer'], g['normalizer_sha256'] = place(models / 'task_a_gru.normalizer.npz', 'task_a/gru/normalizer.npz')
    for route, member, name in (('radar_missing', 'task_a_event_tree', 'fallback_no_radar_event_tree'),
                                ('weather_missing', 'task_a_no_weather', 'fallback_no_weather'),
                                ('history_missing', 'task_a_no_history', 'fallback_no_history')):
        a[route]['path'], a[route]['sha256'] = place(models / f'{member}.ubj', f'task_a/{name}.ubj')
    b['members']['joint_tree']['path'], b['members']['joint_tree']['sha256'] = place(models / 'task_b_joint_tree.ubj', 'task_b/joint_tree_tweedie.ubj')
    # Task B network: the checkpoint layout of the frozen file (state dict, schema and normalisers in one file)
    nz = np.load(models / 'task_b_gru.normalizer.npz')
    ck = {'state_dict': torch.load(models / 'task_b_gru.pt', map_location='cpu', weights_only=True), 'spec': {},
          'features': Config(base).features('task_b_base'), 'epoch': profile()['members']['task_b_gru']['epochs'],
          'seed': profile()['params']['seed'], 'fit_years': [2022, 2023, 2024],
          **{k: torch.as_tensor(nz[k]) for k in ('feature_mean', 'feature_std', 'state_mean', 'state_std')}}
    staged = models / 'task_b_gru.checkpoint.pt'
    torch.save(ck, staged)
    b['members']['gru']['checkpoint'], b['members']['gru']['checkpoint_sha256'] = place(staged, 'task_b/gru.pt')
    for family, spec in b['radar_missing']['families'].items():
        fitted = json.loads((models / f'task_b_{family}.json').read_text())
        for region, heads in spec['regions'].items():
            for head, h in heads.items():
                h['path'], h['sha256'] = place(models / 'fallback_no_radar' / family / region / f'{head}.ubj',
                                               f'task_b/fallback_no_radar/{family}/{region}/{head}.ubj')
            if region in spec.get('constants', {}):
                spec['constants'][region] = fitted['regions'][region]['constants']
    h = b['history_missing']
    h['path'], h['sha256'] = place(models / 'fallback_no_history_climatology.json', 'task_b/fallback_no_history_climatology.json')
    cfg['description'] = ('Runtime configuration of the v1 ensemble re-fitted from public data by outage_forecast.reproduce '
                          '(configs/reproduction.json); members, weights, routes and fixed constants as in configs/inference.json.')
    out_config.write_text(json.dumps(cfg, indent=1) + '\n')
    Config.load(out_config, verify_models=True)          # every file present with its SHA-256
    return {'config': rel(out_config), 'files': len(list(Config(cfg).artifacts()))}


# ------------------------------------------------------------------------------------------------ replay
REPLAY_WINDOWS = {'2025 full year': [('2025-01-01', '2026-01-01')],
                  'June-August 2025 (selection window of v1.0.0)': [('2025-06-01', '2025-09-01')],
                  'other 9 months of 2025': [('2025-01-01', '2025-06-01'), ('2025-09-01', '2026-01-01')]}


def segmented_difference(cohort: dict, model_a: np.ndarray, model_b: np.ndarray, windows, block: int, reps: int,
                         seed: int) -> dict:
    """Paired bootstrap of score(a) - score(b) with moving blocks of `block` consecutive issue days drawn separately
    inside each window segment (so no block joins May to September), each segment keeping its number of days; the
    challenge score is recomputed on the pooled resample."""
    from .evaluation import block_days, summarise
    from .metrics import task_score

    day = cohort['days']
    segments = []
    for start, end in windows:
        lo, hi = (int(datetime.fromisoformat(t).replace(tzinfo=timezone.utc).timestamp()) // 86400 for t in (start, end))
        segments.append(np.flatnonzero((day >= lo) & (day < hi)))
    true = cohort['true']
    point = task_score(true, model_a)['score'] - task_score(true, model_b)['score']
    rng = np.random.default_rng(seed)
    draws = np.empty(reps)
    for r in range(reps):
        picked = np.concatenate([seg[block_days(len(seg), block, rng)] for seg in segments if len(seg)])
        idx = np.concatenate([cohort['day_cases'][d] for d in picked])
        draws[r] = task_score(true[idx], model_a[idx])['score'] - task_score(true[idx], model_b[idx])['score']
    return summarise(point, draws)


def replay(input_dir: Path, refit: Path, frozen: Path, reps: int = 2000, seed: int = 0, block: int = 7) -> dict:
    """Locked comparison of the re-fitted and the frozen ensemble: same inputs, requests, truth and evaluator. Scores,
    and paired block-bootstrap intervals (blocks of `block` consecutive issue days, the challenge score recomputed on
    every resample) of re-fit - frozen, re-fit - persistence and frozen - persistence, per window."""
    from .evaluation import load_cohort
    from .metrics import task_score

    out = {'input_manifest_sha256': manifest_sha256(input_manifest(input_dir)), 'refit': {'file': Path(refit).name, 'sha256': sha256(refit)},
           'frozen': {'file': Path(frozen).name, 'sha256': sha256(frozen)}, 'bootstrap': {'block_days': block, 'reps': reps, 'seed': seed},
           'windows': {}}
    for label, windows in REPLAY_WINDOWS.items():
        entry = {}
        for task in ('A', 'B'):
            r = load_cohort(input_dir, refit, task, windows)
            f = load_cohort(input_dir, frozen, task, windows)
            # paired on the request keys, then on the truth and the persistence forecast of each key
            assert np.array_equal(r['keys'], f['keys']), 'the two files are scored on different requests'
            assert np.array_equal(r['true'], f['true']) and np.array_equal(r['base'], f['base']), 'different truth or persistence'
            cohort = hashlib.sha256(r['keys'].tobytes() + r['true'].tobytes()).hexdigest()
            entry[task] = {'cases': int(len(r['true'])), 'issue_days': r['n_days'], 'cohort_sha256': cohort,
                           'score': {'refit': task_score(r['true'], r['model'])['score'], 'frozen': task_score(f['true'], f['model'])['score'],
                                     'persistence': task_score(r['true'], r['base'])['score']},
                           'refit - frozen': segmented_difference(r, r['model'], f['model'], windows, block, reps, seed),
                           'refit - persistence': segmented_difference(r, r['model'], r['base'], windows, block, reps, seed),
                           'frozen - persistence': segmented_difference(r, f['model'], f['base'], windows, block, reps, seed)}
        out['windows'][label] = entry
    return out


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
    e = sub.add_parser('export')
    e.add_argument('--models', type=Path, required=True)
    e.add_argument('--out-models', type=Path, default=PACKAGE_ROOT / 'models' / 'refit-v1')
    e.add_argument('--config', type=Path, default=PACKAGE_ROOT / 'configs' / 'inference_refit_v1.json')
    r = sub.add_parser('replay', help='locked comparison of the re-fitted and the frozen ensemble on one input')
    r.add_argument('--input-dir', type=Path, required=True)
    r.add_argument('--refit', type=Path, required=True)
    r.add_argument('--frozen', type=Path, required=True)
    r.add_argument('--out', type=Path, required=True)
    a = p.parse_args(argv)
    if a.command == 'replay':
        result = replay(a.input_dir, a.refit, a.frozen)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps({w: {t: e[t]['score'] for t in e} for w, e in result['windows'].items()}, indent=2))
        return 0
    if a.command == 'export':
        print(json.dumps(export(a.models, a.out_models, a.config), indent=2))
        return 0
    if a.command == 'table':
        result = write_table(a.table, a.year, a.inputs, a.training, a.out)
    elif a.command == 'fit':
        kind = profile()['members'][a.member].get('kind')
        fitter = {'gru': fit_gru, 'family': fit_family, 'climatology': fit_climatology}.get(kind, fit)
        result = fitter(a.member, a.tables, a.out)
    elif profile()['members'][a.member].get('kind') == 'gru':
        result = compare_gru(a.member, a.tables, a.year, a.model, a.model.with_name(a.model.stem + '.normalizer.npz'))
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(result, indent=2) + '\n')
    else:
        result = compare(a.member, a.tables, a.year, a.model)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'features'}, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
