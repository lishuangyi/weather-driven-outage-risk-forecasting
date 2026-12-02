"""XGBoost members of the re-fit: labels, output scales, the chunked GPU training iterator, `reproduce fit`
for tree members and `reproduce compare` against a frozen booster.
"""
from __future__ import annotations

import json
import resource
import time
from pathlib import Path

import numpy as np
import polars as pl

from ...config import PACKAGE_ROOT, Config
from ...provenance import sha256
from .recipes import KEY, profile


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
