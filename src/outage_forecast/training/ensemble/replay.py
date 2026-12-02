"""Locked 2025 replay of the re-fitted vs the frozen ensemble (`reproduce replay`)."""
from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ...provenance import input_manifest, manifest_sha256, sha256

REPLAY_WINDOWS = {'2025 full year': [('2025-01-01', '2026-01-01')],
                  'June-August 2025 (selection window of v1.0.0)': [('2025-06-01', '2025-09-01')],
                  'other 9 months of 2025': [('2025-01-01', '2025-06-01'), ('2025-09-01', '2026-01-01')]}

def cohort_sha256(keys: np.recarray, true: np.ndarray) -> str:
    """Digest of the scored cases: the keys (issue_s, county, arch, target_s) as text lines, then the true risks as
    float64 bytes. (Until 1.3.0 the raw bytes of the key records were hashed; their string fields are Python objects,
    so that digest held memory addresses and changed from run to run.)"""
    text = '\n'.join(f'{int(i)},{c},{a},{int(t)}' for i, c, a, t in keys.tolist())
    return hashlib.sha256(text.encode() + b'\0' + np.ascontiguousarray(true, np.float64).tobytes()).hexdigest()


def segmented_difference(cohort: dict, model_a: np.ndarray, model_b: np.ndarray, windows, block: int, reps: int,
                         seed: int) -> dict:
    """Paired bootstrap of score(a) - score(b) with moving blocks of `block` consecutive issue days drawn separately
    inside each window segment (so no block joins May to September), each segment keeping its number of days; the
    challenge score is recomputed on the pooled resample."""
    from ...evaluation import block_days, summarise
    from ...metrics import task_score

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
    from ...evaluation import load_cohort
    from ...metrics import task_score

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
            cohort = cohort_sha256(r['keys'], r['true'])
            entry[task] = {'cases': int(len(r['true'])), 'issue_days': r['n_days'], 'cohort_sha256': cohort,
                           'score': {'refit': task_score(r['true'], r['model'])['score'], 'frozen': task_score(f['true'], f['model'])['score'],
                                     'persistence': task_score(r['true'], r['base'])['score']},
                           'refit - frozen': segmented_difference(r, r['model'], f['model'], windows, block, reps, seed),
                           'refit - persistence': segmented_difference(r, r['model'], r['base'], windows, block, reps, seed),
                           'frozen - persistence': segmented_difference(r, f['model'], f['base'], windows, block, reps, seed)}
        out['windows'][label] = entry
    return out
