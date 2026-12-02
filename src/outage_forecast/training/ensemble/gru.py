"""GRU members of the re-fit: sequence packing, normalisers, `reproduce fit` for the two networks and
`reproduce compare` against a frozen network.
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

    from ...models.networks import HistoryGRUForecaster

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

def compare_gru(member: str, tables_dir: Path, year: int, weights: Path, normalizer: Path) -> dict:
    """Outputs of the re-fitted and the frozen network on the sequences of a panel year, each with its own normaliser."""
    import torch

    from ...models.networks import HistoryGRUForecaster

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
