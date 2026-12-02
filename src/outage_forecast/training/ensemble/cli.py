"""Training of the v1 ensemble from its recorded recipes (configs/reproduction.json).

    python -m outage_forecast.training.ensemble table task_a_main --year 2024 \
        --inputs data/inputs/input_2024_full --training data/training/training_2024 --out work/reproduce/tables
    python -m outage_forecast.training.ensemble fit task_a_joint_tree --tables work/reproduce/tables --out work/reproduce/models/run1
    python -m outage_forecast.training.ensemble compare task_a_joint_tree --tables work/reproduce/tables --year 2024 \
        --model work/reproduce/models/run1/task_a_joint_tree.ubj --out work/reproduce/compare/run1.json

Training tables are built with the repository's inference feature code (the white paper of the original project
records that it was checked value by value against the offline training features), applied with the training-time
semantics recovered from the archived training code: which rows exist, the truth rule, and the order of the training
filter and the path features. `fit` reads only the tables; it never opens an input directory.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ...config import PACKAGE_ROOT
from .export import export
from .families import fit_climatology, fit_family
from .gru import compare_gru, fit_gru
from .recipes import profile
from .replay import replay
from .tables import TABLES, write_table
from .trees import compare, fit


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog='python -m outage_forecast.training.ensemble', description=__doc__.split('\n')[0])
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
