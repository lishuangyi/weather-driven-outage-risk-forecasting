"""Model input matrices."""
from __future__ import annotations

import numpy as np
import polars as pl


def feature_matrix(frame: pl.DataFrame, features: list[str]) -> np.ndarray:
    """Model input as float32, non-finite values as NaN (the boosters' missing value)."""
    x = np.array(frame.select(features).to_numpy(), dtype=np.float32, copy=True)
    x[~np.isfinite(x)] = np.nan
    return x
