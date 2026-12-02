"""Output of a task."""
from __future__ import annotations

from dataclasses import dataclass

import polars as pl

NATIVE_SCHEMA = {'county': pl.String, 'issue': pl.Int64, 'lead_minutes': pl.Int64, 'p': pl.Float64}
ANCHOR_SCHEMA = {'county': pl.String, 'issue': pl.Int64, 'anchor': pl.Float64}


@dataclass(frozen=True)
class NativePrediction:
    """native: county, issue, lead_minutes, p (Float64 proportion), one row per native row in frame order.
    anchors: Task B only, county, issue, anchor = latest observed proportion at the issue (+5 / +10 min requests)."""
    native: pl.DataFrame
    anchors: pl.DataFrame | None = None

    @staticmethod
    def empty() -> 'NativePrediction':
        return NativePrediction(pl.DataFrame(schema=NATIVE_SCHEMA))
