"""In-sample route diagnostic of the re-fitted vs the frozen v1 ensemble on one input year (default 2024, a training
year of both): the actual inference path of every request, then scores, persistence and risk-side flips per route and
lead band. It never reads 2025.

    PYTHONPATH=src python scripts/route_diagnostics.py --input-dir data/inputs/input_2024_full \
        --out artifacts/reproduction/route_diagnostics_2024.json --work out/route_2024
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from outage_forecast import diagnostics, pipeline
from outage_forecast.config import Config
from outage_forecast.evaluation import load_cohort
from outage_forecast.metrics import task_score
from outage_forecast.provenance import sha256

CONFIGS = {'frozen': 'configs/inference.json', 'refit': 'configs/inference_refit_v1.json'}
BANDS = {'A': [(60, 360), (420, 1440), (1500, 2880)], 'B': [(5, 10), (15, 60), (75, 180), (195, 360)]}


def predict(input_dir: Path, work: Path) -> tuple[dict, dict]:
    files, routes = {}, {}
    captured = {}

    class Capturing(diagnostics.Diagnostics):
        def __init__(self):
            super().__init__()
            captured['d'] = self

    original = pipeline.diagnostics.Diagnostics
    pipeline.diagnostics.Diagnostics = Capturing
    try:
        for name, cfg in CONFIGS.items():
            files[name] = work / f'{name}.csv'
            cached = {t: work / f'{name}.routes_{t}.parquet' for t in ('A', 'B')}
            if not (files[name].exists() and all(q.exists() for q in cached.values())):
                pipeline.run(input_dir, files[name], 'cuda', config=Config.load(Path(cfg)))
                for t, q in cached.items():
                    captured['d'].routes[t].write_parquet(q)
            routes[name] = {t: pl.read_parquet(q) for t, q in cached.items()}
    finally:
        pipeline.diagnostics.Diagnostics = original
    return files, routes


def summary(true, model, base, mask) -> dict:
    t, m, b = true[mask], {k: v[mask] for k, v in model.items()}, base[mask]
    out = {'cases': int(mask.sum()), 'positives': int((t >= .5).sum())}
    if out['cases'] == 0:
        return out
    out |= {f'score_{k}': task_score(t, v)['score'] for k, v in m.items()} | {'score_persistence': task_score(t, b)['score']}
    out['risk_side_flips'] = int(((m['refit'] >= .5) != (m['frozen'] >= .5)).sum())
    out['mean_abs_drisk'] = float(np.abs(m['refit'] - m['frozen']).mean())
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--input-dir', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--work', type=Path, required=True)
    p.add_argument('--drop', choices=['radar', 'weather', 'eaglei'], default=None,
                   help='predict without this input table (forces the fallback paths); scoring still uses the full input')
    a = p.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    source = a.input_dir
    if a.drop:   # a reduced copy of the input directory made of symbolic links, without the dropped table
        source = a.work / f'input_without_{a.drop}'
        source.mkdir(exist_ok=True)
        for item in a.input_dir.resolve().iterdir():
            link = source / item.name
            if item.name != a.drop and not link.exists():
                link.symlink_to(item, target_is_directory=item.is_dir())
    files, routes = predict(source, a.work)
    for name in ('A', 'B'):
        assert routes['frozen'][name]['route'].equals(routes['refit'][name]['route']), 'routes differ between configs'
    result = {'description': __doc__.split('\n')[0] + ' ' + __doc__.split('\n')[1].strip(), 'input_dir': a.input_dir.name,
              'dropped_input': a.drop,
              'predictions_sha256': {k: sha256(v) for k, v in files.items()}, 'tasks': {}}
    for task in ('A', 'B'):
        c = {k: load_cohort(a.input_dir, v, task) for k, v in files.items()}
        assert np.array_equal(c['refit']['keys'], c['frozen']['keys'])
        issue, county, _, target = (np.asarray(c['refit']['keys'][f'f{i}']) for i in range(4))   # issue_s, county, arch, target_s
        issue, target = issue.astype(np.int64), target.astype(np.int64)
        lead = (target - issue) // 60
        frame = pl.DataFrame({'county': county.astype(str), 'issue': issue, 'lead': lead})
        native = routes['frozen'][task]
        if task == 'B':   # +5/+10 min requests follow the anchor or the 15-min path; label them by the 15-min route
            frame = frame.with_columns(pl.max_horizontal(pl.col('lead') // 15 * 15, pl.lit(15)).alias('native'))
        else:
            frame = frame.with_columns(pl.col('lead').alias('native'))
        route = frame.join(native.rename({'lead_minutes': 'native'}), on=['county', 'issue', 'native'], how='left',
                           maintain_order='left')['route'].fill_null('unmatched').to_numpy()
        true, base = c['refit']['true'], c['refit']['base']
        model = {'refit': c['refit']['model'], 'frozen': c['frozen']['model']}
        entry = {'all': summary(true, model, base, np.ones(len(true), bool)), 'by_route': {}, 'by_lead_band': {}}
        for r in sorted(set(route)):
            entry['by_route'][r] = summary(true, model, base, route == r)
        for lo, hi in BANDS[task]:
            entry['by_lead_band'][f'{lo}-{hi} min'] = summary(true, model, base, (lead >= lo) & (lead <= hi))
        result['tasks'][task] = entry
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({t: {k: {kk: round(vv, 2) if isinstance(vv, float) else vv for kk, vv in v.items()}
                          for k, v in [('all', e['all'])] + list(e['by_route'].items()) + list(e['by_lead_band'].items())}
                      for t, e in result['tasks'].items()}, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
