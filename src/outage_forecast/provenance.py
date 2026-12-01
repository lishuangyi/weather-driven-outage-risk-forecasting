"""Binding of an analysis result to the exact files it read.

Every analysis written to artifacts/ (bootstrap intervals, event probability, alert replay) records, at run time:

  predictions_sha256      SHA-256 of the predictions file it read
  input_manifest_sha256   SHA-256 of the input directory's manifest: sorted (relative path, SHA-256) of every data file
  window_protocol         the windows and protocol the analysis used, as passed to it

The run report (outage_forecast.run_report) recomputes the first two from the files that the benchmark spec declares
for the analysis and stops when they differ, so a predictions file replaced under the same name cannot pass silently.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def input_manifest(input_dir: Path) -> dict[str, str]:
    """Relative path -> SHA-256 of every file of an input directory (SHA256SUMS itself excluded)."""
    root = Path(input_dir)
    return {str(p.relative_to(root)): sha256(p) for p in sorted(root.rglob('*')) if p.is_file() and p.name != 'SHA256SUMS'}


def manifest_sha256(manifest: dict[str, str]) -> str:
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def binding(input_dir: Path, predictions: Path, window_protocol) -> dict:
    manifest = input_manifest(input_dir)
    return {'predictions_file': Path(predictions).name, 'predictions_sha256': sha256(predictions),
            'input_manifest_sha256': manifest_sha256(manifest), 'input_files': len(manifest),
            'window_protocol': window_protocol}


class BindingError(RuntimeError):
    """An analysis does not match the files the report declares for it."""


def verify(name: str, analysis: dict, predictions: Path | None, input_dir: Path | None) -> dict:
    """Check an analysis' binding against the declared predictions file and input directory.

    Returns the verified binding, or a 'legacy' record when the analysis predates bindings (it is then reported as
    such, never as verified). Raises BindingError on any mismatch."""
    b = analysis.get('binding')
    if b is None:
        return {'status': 'legacy record: written before analyses recorded their inputs; not verified'}
    if predictions is None or input_dir is None:
        raise BindingError(f'{name}: the spec must declare the predictions and the input this analysis used')
    problems = []
    actual = sha256(predictions)
    if b['predictions_sha256'] != actual:
        problems.append(f"predictions {Path(predictions).name}: analysis read {b['predictions_sha256'][:12]}…, "
                        f'the file is now {actual[:12]}…')
    manifest = manifest_sha256(input_manifest(input_dir))
    if b['input_manifest_sha256'] != manifest:
        problems.append(f"input {Path(input_dir).name}: manifest {b['input_manifest_sha256'][:12]}… at analysis time, "
                        f'{manifest[:12]}… now')
    if problems:
        raise BindingError(f'{name}: ' + '; '.join(problems))
    return {'status': 'verified', **b}
