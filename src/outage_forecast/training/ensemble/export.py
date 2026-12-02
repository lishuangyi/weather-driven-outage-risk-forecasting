"""Export of the re-fitted files as a runtime configuration (`reproduce export`)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ...config import PACKAGE_ROOT, Config
from ...provenance import sha256
from .recipes import profile


def export(models: Path, out_models: Path, out_config: Path) -> dict:
    """A runtime configuration with the same members, weights and routes as configs/inference.json, pointing at the
    re-fitted files (copied to `out_models`, inside the package) with their SHA-256 and the re-computed constants."""
    import copy
    import shutil

    import torch

    models, out_models, out_config = Path(models).resolve(), Path(out_models).resolve(), Path(out_config).resolve()
    for q in (out_models, out_config):
        if not q.is_relative_to(PACKAGE_ROOT):
            raise ValueError(f'{q} must be inside the package (configuration paths are relative to it)')
    base = json.loads((PACKAGE_ROOT / 'configs' / 'inference.json').read_text())
    cfg = copy.deepcopy(base)
    rel = lambda q: str(q.relative_to(PACKAGE_ROOT))  # noqa: E731

    def place(src: Path, name: str) -> tuple[str, str]:
        dst = out_models / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        return rel(dst), sha256(dst)

    a, b = cfg['task_a'], cfg['task_b']
    a['members']['joint_tree']['path'], a['members']['joint_tree']['sha256'] = place(models / 'task_a_joint_tree.ubj', 'task_a/joint_tree.ubj')
    a['members']['q95']['path'], a['members']['q95']['sha256'] = place(models / 'task_a_q95.ubj', 'task_a/q95_tail.ubj')
    mixture = json.loads((models / 'task_a_q95.json').read_text())['mixture']
    a['members']['q95']['mu0'], a['members']['q95']['mu1'] = mixture['mu0'], mixture['mu1']
    g = a['members']['gru']
    g['weights'], g['weights_sha256'] = place(models / 'task_a_gru.pt', 'task_a/gru/weights.pt')
    g['normalizer'], g['normalizer_sha256'] = place(models / 'task_a_gru.normalizer.npz', 'task_a/gru/normalizer.npz')
    for route, member, name in (('radar_missing', 'task_a_event_tree', 'fallback_no_radar_event_tree'),
                                ('weather_missing', 'task_a_no_weather', 'fallback_no_weather'),
                                ('history_missing', 'task_a_no_history', 'fallback_no_history')):
        a[route]['path'], a[route]['sha256'] = place(models / f'{member}.ubj', f'task_a/{name}.ubj')
    b['members']['joint_tree']['path'], b['members']['joint_tree']['sha256'] = place(models / 'task_b_joint_tree.ubj', 'task_b/joint_tree_tweedie.ubj')
    # Task B network: the checkpoint layout of the frozen file (state dict, schema and normalisers in one file)
    nz = np.load(models / 'task_b_gru.normalizer.npz')
    ck = {'state_dict': torch.load(models / 'task_b_gru.pt', map_location='cpu', weights_only=True), 'spec': {},
          'features': Config(base).features('task_b_base'), 'epoch': profile()['members']['task_b_gru']['epochs'],
          'seed': profile()['params']['seed'], 'fit_years': [2022, 2023, 2024],
          **{k: torch.as_tensor(nz[k]) for k in ('feature_mean', 'feature_std', 'state_mean', 'state_std')}}
    staged = models / 'task_b_gru.checkpoint.pt'
    torch.save(ck, staged)
    b['members']['gru']['checkpoint'], b['members']['gru']['checkpoint_sha256'] = place(staged, 'task_b/gru.pt')
    for family, spec in b['radar_missing']['families'].items():
        fitted = json.loads((models / f'task_b_{family}.json').read_text())
        for region, heads in spec['regions'].items():
            for head, h in heads.items():
                h['path'], h['sha256'] = place(models / 'fallback_no_radar' / family / region / f'{head}.ubj',
                                               f'task_b/fallback_no_radar/{family}/{region}/{head}.ubj')
            if region in spec.get('constants', {}):
                spec['constants'][region] = fitted['regions'][region]['constants']
    h = b['history_missing']
    h['path'], h['sha256'] = place(models / 'fallback_no_history_climatology.json', 'task_b/fallback_no_history_climatology.json')
    cfg['description'] = ('Runtime configuration of the v1 ensemble re-fitted from public data by outage_forecast.training.ensemble '
                          '(configs/reproduction.json); members, weights, routes and fixed constants as in configs/inference.json.')
    out_config.write_text(json.dumps(cfg, indent=1) + '\n')
    Config.load(out_config, verify_models=True)          # every file present with its SHA-256
    return {'config': rel(out_config), 'files': len(list(Config(cfg).artifacts()))}
