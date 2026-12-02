"""Explicit training workflow: prepare -> fit -> predict -> evaluate, every step with its inputs and windows given.

    python -m outage_forecast.training.workflow prepare --input-dir data/inputs/input_2022_full --issues 2022-01-01 2023-01-01 \
        --label-cutoff 2023-01-01 --out work/prepared/2022_c2023
    python -m outage_forecast.training.workflow predict --model-dir work/models/fold1 --input-dir data/inputs/input_2023_full \
        --issues 2023-01-01 2024-01-01 --output work/predictions/fold1_2023.csv
    python -m outage_forecast.training.workflow evaluate --predictions work/predictions/fold1_2023.csv \
        --truth-dir data/inputs/input_2023_full --issues 2023-01-01 2024-01-01 --out work/eval/fold1_2023.json

prepare   point-in-time features of the issues in a window (gold.features) and, with a cut-off C, the labels as known
          at C (gold.labels_as_of(C); targets at or after C stay unlabelled). Features and labels are written to
          separate Parquet files, with a manifest: input-file digest, window, cut-off, label rule, feature order, rows.
fit       (see fit()) reads only prepared directories: it never opens an input directory, so it runs without the
          evaluation inputs or truth.
predict   reads only features (gold.features) of the issue window: no label is built into its input.
evaluate  the only step that takes a truth snapshot; scores with sql/scoring next to persistence on one cohort.

The legacy `python -m outage_forecast.training.reference train` stays as the recorded reference recipe; it loads every year,
2025 included, at the start and is not used for new experiments.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import polars as pl

from ..provenance import input_manifest, manifest_sha256, sha256
from ..warehouse import build, scope_filter
from .reference import KEYS, LABEL, fetch

LABEL_RULE = 'gold.labels_as_of v1: versions with source_record_time < C, latest by (source_record_time, delivery row), ' \
             'then the task label rule; targets >= C unlabelled'


def epoch(day: str) -> float:
    text = day if 'T' in day else day + 'T00:00:00'
    return datetime.fromisoformat(text).replace(tzinfo=timezone.utc).timestamp()


def _window_sql(issues: tuple[str, str]) -> str:
    return scope_filter(tuple(issues))


# ------------------------------------------------------------------------------------------------ prepare
def prepare(input_dir: Path, issues: tuple[str, str], out: Path, label_cutoff: str | None = None) -> dict:
    input_dir, out = Path(input_dir), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    con = build(input_dir)
    window = _window_sql(issues)
    features = fetch(con, f'SELECT * FROM gold.features WHERE {window} ORDER BY task, county, issue_s, target_s')
    manifest = {'step': 'prepare', 'input': input_dir.name,
                'input_manifest_sha256': manifest_sha256(input_manifest(input_dir)),
                'issues': list(issues), 'label_cutoff': label_cutoff, 'label_rule': LABEL_RULE if label_cutoff else None,
                'feature_order': [c for c in features.columns if c not in KEYS],
                'rows': {t: int(features.filter(pl.col('task') == t).height) for t in ('A', 'B')}}
    features.write_parquet(out / 'features.parquet')
    manifest['files'] = {'features.parquet': sha256(out / 'features.parquet')}
    if label_cutoff is not None:
        cut = epoch(label_cutoff)
        labels = fetch(con, f"""
            SELECT task, county, issue_s, target_s, any_value(truth_x) AS truth_x,
                   max(truth_published_s) AS truth_published_s
            FROM gold.labels_as_of({cut!r}::DOUBLE)
            WHERE {window} AND target_s < {cut!r}
            GROUP BY ALL ORDER BY task, county, issue_s, target_s""")
        labels.write_parquet(out / 'labels.parquet')
        manifest['files']['labels.parquet'] = sha256(out / 'labels.parquet')
        valid = labels.filter(pl.col(LABEL).is_not_null() & pl.col(LABEL).is_finite() & pl.col(LABEL).is_between(0, 1))
        manifest['labelled_rows'] = {t: int(valid.filter(pl.col('task') == t).height) for t in ('A', 'B')}
    con.close()
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest


def load_prepared(directory: Path) -> tuple[pl.DataFrame, dict]:
    """Features joined to the labels of a prepared directory, after checking the files against its manifest."""
    directory = Path(directory)
    manifest = json.loads((directory / 'manifest.json').read_text())
    for name, digest in manifest['files'].items():
        if sha256(directory / name) != digest:
            raise RuntimeError(f'{directory / name} differs from its manifest')
    frame = pl.read_parquet(directory / 'features.parquet')
    if 'labels.parquet' in manifest['files']:
        frame = frame.join(pl.read_parquet(directory / 'labels.parquet'), on=KEYS, how='left', maintain_order='left')
    return frame, manifest


# ------------------------------------------------------------------------------------------------ evaluate
def evaluate(predictions: Path, truth_dir: Path, issues: tuple[str, str] | None) -> dict:
    """Scores of a predictions file on the requests of the issue window, next to persistence, with coverage."""
    from ..run_report import evaluate as score

    con = build(Path(truth_dir))
    try:
        result = score(con, Path(predictions), [tuple(issues)] if issues else None)
    finally:
        con.close()
    return {'step': 'evaluate', 'predictions': Path(predictions).name, 'predictions_sha256': sha256(predictions),
            'truth': Path(truth_dir).name, 'truth_manifest_sha256': manifest_sha256(input_manifest(truth_dir)),
            'issues': list(issues) if issues else None, **result}


# ------------------------------------------------------------------------------------------------ command line
def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog='python -m outage_forecast.training.workflow', description=__doc__.split('\n')[0])
    sub = p.add_subparsers(dest='command', required=True)
    a = sub.add_parser('prepare', help='point-in-time features and labels as of a cut-off')
    a.add_argument('--input-dir', type=Path, required=True)
    a.add_argument('--issues', nargs=2, required=True, metavar=('START', 'END'), help='UTC issue window [START, END)')
    a.add_argument('--label-cutoff', help='build labels as known at this UTC time (omit for features only)')
    a.add_argument('--out', type=Path, required=True)
    e = sub.add_parser('evaluate', help='score a predictions file against a truth snapshot')
    e.add_argument('--predictions', type=Path, required=True)
    e.add_argument('--truth-dir', type=Path, required=True)
    e.add_argument('--issues', nargs=2, metavar=('START', 'END'))
    e.add_argument('--out', type=Path, required=True)
    args = p.parse_args(argv)
    if args.command == 'prepare':
        print(json.dumps(prepare(args.input_dir, tuple(args.issues), args.out, args.label_cutoff), indent=2))
    elif args.command == 'evaluate':
        result = evaluate(args.predictions, args.truth_dir, tuple(args.issues) if args.issues else None)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, default=str) + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
