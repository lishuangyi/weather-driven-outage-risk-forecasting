"""Training tables of the re-fit: native rows of a training year with the inference feature code, the
training-time truth rule, the missing-input dropout and the training filter (`reproduce table`).
"""
from __future__ import annotations

import json
import resource
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl

from ...config import Config
from ...features import task_a
from ...features.base import native_frame
from ...features.history import OutageHistory, model_outage_view
from ...features.radar import RX, RadarSeries
from ...features.weather import add_path_features, add_process_features, with_lagavg
from ...inputs import read_outages, read_radar, read_weather
from ...provenance import input_manifest, manifest_sha256, sha256
from .recipes import KEY, profile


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
    from ...features.weather import task_b_weather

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
    from ...features.weather import WEATHER_FEATURES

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
    from ...features import history as hist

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
