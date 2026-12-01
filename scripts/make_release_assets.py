"""Build the v1.3.0 release archives reproducibly (sorted members, zero mtimes and owners) and print their entries.

    python scripts/make_release_assets.py --out data/release

training-40c-2022-2024.tar  data/training/training_{2022,2023,2024}/ + NOTICE.md (sources and licences)
refit-models-v1.tar.gz      models/refit-v1/ (written by make refit)

The printed entries (name, bytes, SHA-256) go into artifacts/release_v1.3.0.json.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _add(tar: tarfile.TarFile, path: Path, arcname: str) -> None:
    info = tar.gettarinfo(str(path), arcname=arcname)
    info.mtime, info.uid, info.gid, info.uname, info.gname, info.mode = 0, 0, 0, '', '', 0o644
    with path.open('rb') as f:
        tar.addfile(info, f)


def _tree(tar: tarfile.TarFile, root: Path, prefix: str) -> None:
    for path in sorted(p for p in root.rglob('*') if p.is_file()):
        _add(tar, path, f'{prefix}/{path.relative_to(root).as_posix()}')


def build(out: Path) -> list[dict]:
    out.mkdir(parents=True, exist_ok=True)
    training = out / 'training-40c-2022-2024.tar'
    with tarfile.open(training, 'w', format=tarfile.PAX_FORMAT) as tar:
        _add(tar, ROOT / 'data_pipeline' / 'reference' / 'TRAINING_40C_NOTICE.md', 'NOTICE.md')
        for year in (2022, 2023, 2024):
            _tree(tar, ROOT / 'data' / 'training' / f'training_{year}', f'training_{year}')
    models = out / 'refit-models-v1.tar.gz'
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w', format=tarfile.PAX_FORMAT) as tar:
        _tree(tar, ROOT / 'models' / 'refit-v1', 'models/refit-v1')
    with models.open('wb') as f, gzip.GzipFile(fileobj=f, mode='wb', mtime=0, filename='') as g:
        g.write(buf.getvalue())
    return [{'name': p.name, 'bytes': p.stat().st_size, 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}
            for p in (training, models)]


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--out', type=Path, default=ROOT / 'data' / 'release')
    print(json.dumps(build(p.parse_args().out), indent=2))
