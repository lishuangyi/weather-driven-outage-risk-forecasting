"""Task B radar-free tree families (shared / regional ladder and level heads, long-lead ladder) and the
history-free climatology of the re-fit.
"""
from __future__ import annotations

import json
import resource
import time
from pathlib import Path

import numpy as np
import polars as pl

from ...config import PACKAGE_ROOT, Config
from ...features.radar import RX
from ...features.weather import add_process_features
from ...provenance import sha256
from .recipes import KEY, profile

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
