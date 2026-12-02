"""Loading and evaluation of the model files named in a configuration (XGBoost boosters and the two GRU networks).

ModelBackend is what the tasks call; ModelStore is the default implementation. Another backend (a stub for tests, a
different runtime, a recorder of member inputs) only needs `device`, `tree` and `gru` with the same row alignment
and precision: float32 outputs, one value per input row, in input order.
"""
from __future__ import annotations

from typing import Protocol

import numpy as np
import polars as pl
import torch
import xgboost as xgb

from ..config import Config
from . import sequence
from .matrix import feature_matrix
from .networks import HistoryGRUForecaster

__all__ = ['ModelBackend', 'ModelStore', 'feature_matrix']


class ModelBackend(Protocol):
    device: str

    def tree(self, path: str, x: np.ndarray, rounds: int | None = None) -> np.ndarray:
        """Raw output (float32) of the booster at `path` (relative to the package root) for the rows of x."""

    def gru(self, task: str, frame: pl.DataFrame, raw: dict, lead_step: int, leads: int, q95: float) -> np.ndarray:
        """Output (float32) of the Task A ('task_a') or Task B ('task_b') GRU network for the rows of frame (native
        rows sorted by county, issue, lead_minutes); raw: (county, issue) -> 672-step history."""


class ModelStore:
    """Caches boosters and networks; device is 'cuda' or 'cpu'."""

    def __init__(self, config: Config, device: str):
        self.config, self.device, self.cache = config, device, {}

    def booster(self, path: str, rounds: int | None = None) -> xgb.Booster:
        key = (path, rounds)
        if key not in self.cache:
            m = xgb.Booster()
            m.load_model(self.config.path(path))
            m.set_param({'device': self.device, 'nthread': 4})
            if rounds and m.num_boosted_rounds() > rounds:
                m = m[:rounds]
            self.cache[key] = m
        return self.cache[key]

    def tree(self, path: str, x: np.ndarray, rounds: int | None = None) -> np.ndarray:
        """Raw booster output (float32) for the rows of x."""
        m = self.booster(path, rounds)
        if not len(x):
            return np.zeros(0, np.float32)
        if self.device == 'cuda':
            return m.predict(xgb.DMatrix(x, nthread=4))
        return m.inplace_predict(x)

    def gru(self, task: str, frame: pl.DataFrame, raw: dict, lead_step: int, leads: int, q95: float) -> np.ndarray:
        model, norm = self.network(task)
        return sequence.predict(model, norm, frame, raw, lead_step, leads, self.config, self.device, q95)

    def network(self, name: str) -> tuple[HistoryGRUForecaster, dict]:
        """Task A ('task_a') or Task B ('task_b') GRU network and its fitted normalisers."""
        if name not in self.cache:
            if name == 'task_a':
                spec = self.config['task_a']['members']['gru']
                features = self.config.features(spec['features'])
                model = HistoryGRUForecaster(features, leads=spec['leads'])
                model.load_state_dict(torch.load(self.config.path(spec['weights']), map_location=self.device, weights_only=True))
                n = np.load(self.config.path(spec['normalizer']))
                norm = {k: n[k] for k in ('feature_mean', 'feature_std', 'state_mean', 'state_std')}
            else:
                spec = self.config['task_b']['members']['gru']
                ck = torch.load(self.config.path(spec['checkpoint']), map_location=self.device, weights_only=True)
                features = list(ck['features'])
                if features != self.config.features(spec['features']):
                    raise ValueError('Task B network feature schema differs from the configuration')
                model = HistoryGRUForecaster(features, leads=24)
                model.load_state_dict(ck['state_dict'])
                norm = {k: ck[k].cpu().numpy() for k in ('feature_mean', 'feature_std', 'state_mean', 'state_std')}
            model.to(self.device).eval()
            self.cache[name] = (model, {'features': features, **norm})
        return self.cache[name]
