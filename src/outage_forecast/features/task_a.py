"""Task A feature assembly shared by inference (tasks.task_a) and the re-fit tables (reproduce): the weather of the
current and the previous-day 18Z runs, and per (county, issue) the event columns, radar exposure and raw GRU history."""
from __future__ import annotations

import numpy as np
import polars as pl

from . import history as hist
from .radar import RX
from .weather import select_weather, with_weather


def weather_frames(frame: pl.DataFrame, weather: pl.DataFrame, config, current: str = 'latest') -> tuple[pl.DataFrame, pl.DataFrame]:
    """The native rows with the weather of the current run (48 h) and of the 00Z / previous-day 18Z choice
    ('previous18', 42 h); row order of `frame`. current: 'latest' usable run (inference), or 'b_00z', 00Z runs only
    (the training matrices of the frozen models; the two differ only on days without a usable 00Z run)."""
    keys = frame.select('county', 'issue', 'target')
    counties, region_of = config.county_order, config.region_of
    latest = with_weather(frame, select_weather(weather, keys, 48, current, counties, region_of))
    previous18 = with_weather(frame, select_weather(weather, keys, 42, 'previous18', counties, region_of))
    return latest, previous18


def group_features(frame: pl.DataFrame, history: hist.OutageHistory, radar, config) -> tuple[dict, dict, dict]:
    """Per (county, issue) of the frame: event columns, radar exposure and the raw GRU history."""
    q95 = config['constants']['q95']
    ev, rx, raw = {}, {}, {}
    for county, issue in frame.select('county', 'issue').unique(maintain_order=True).iter_rows():
        ts, counts = history.at(county, issue)
        ts, counts = hist.whole_seconds(ts, counts)
        x = counts / config.denominators[county]
        ev[county, issue] = hist.event_features(ts, x, issue, q95)
        rx[county, issue] = radar.exposure(county, issue)
        raw[county, issue] = hist.raw_sequence(ts, x, issue)
    return ev, rx, raw


def group_columns(frame: pl.DataFrame, ev: dict, rx: dict) -> tuple[list[pl.Series], list[pl.Series]]:
    """The event and radar columns of every row of the frame."""
    row_keys = list(zip(frame['county'].to_list(), frame['issue'].to_list()))
    ev_cols = [pl.Series(k, np.array([ev[g][k] for g in row_keys], np.float32)) for k in hist.EVENT_NAMES]
    rx_cols = [pl.Series(k, np.array([rx[g][k] for g in row_keys], np.float64)) for k in RX]
    return ev_cols, rx_cols
