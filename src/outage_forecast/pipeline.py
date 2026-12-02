"""End-to-end inference: inputs -> native frames -> Task A and Task B models -> seven-column predictions.

  run(input_dir, output_path, ...)    read and validate the input directory, forecast, write the CSV (infer.py)
  forecast(tables, config, ...)       the same on InputTables already in memory; returns the assembled frame

Swap points: the input tables (any source that builds a valid inputs.InputTables), the model backend
(models.store.ModelBackend; default ModelStore over the files of the configuration), the output (output.submission
gives the seven columns of the returned frame; output.write writes the CSV) and the diagnostics collector
(diagnostics.Diagnostics(keep_members=True) keeps every member output and route). See docs/ARCHITECTURE.md.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import polars as pl
import torch

from . import diagnostics, output
from .config import Config
from .features.base import native_frame
from .features.history import OutageHistory, model_outage_view
from .features.radar import RadarSeries
from .inputs import InputTables, read_inputs
from .models.store import ModelBackend, ModelStore
from .tasks import task_a, task_b
from .tasks.result import ANCHOR_SCHEMA, NativePrediction

log = logging.getLogger('outage_forecast')
TASKS = {'A': task_a, 'B': task_b}


def resolve_device(device: str) -> str:
    if device == 'auto':
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    return device


def forecast(tables: InputTables, config: Config, device: str = 'auto', models: ModelBackend | None = None,
             diag: diagnostics.Diagnostics | None = None) -> pl.DataFrame:
    """Predictions for every request of the tables: the request columns, p (float64 proportion), predicted_x and
    predicted_risk (formatted strings), sorted by issue then request row.
    models: the model backend; default ModelStore(config, device). A supplied backend runs on its own device, and
    `device` is then ignored. diag: a new Diagnostics (one per run) that collects routes, coverage and, with
    keep_members, member outputs."""
    started = time.perf_counter()
    if models is None:
        models = ModelStore(config, resolve_device(device))
    torch.set_num_threads(4)
    diag = diag if diag is not None else diagnostics.Diagnostics()
    diag.begin()
    model_outages = model_outage_view(tables.outages)
    history = OutageHistory(model_outages)
    diag.outage_view(tables.outages, model_outages)
    radar = RadarSeries(tables.radar)

    groups = tables.requests.select('task', 'county', 'issue').unique()
    native, anchors = {}, pl.DataFrame(schema=ANCHOR_SCHEMA)
    for task, module in TASKS.items():
        g = groups.filter(pl.col('task') == task)
        if not g.height:
            native[task] = NativePrediction.empty().native
            continue
        frame = native_frame(task, list(g.select('county', 'issue').iter_rows()), history, tables.mcc, config)
        diag.history(task, history, g)
        result = module.predict_native(frame, tables, history, radar, models, config, diag)
        native[task] = result.native
        if result.anchors is not None:
            anchors = result.anchors
        log.info('Task %s: %d native rows (%.1f s)', task, frame.height, time.perf_counter() - started)
    result = output.assemble(tables.requests, native, anchors, config)
    diag.record_run(anchors, {'device': models.device, 'radar_rows': 0 if tables.radar is None else tables.radar.height,
                              'weather_rows': tables.weather.height, 'outage_rows': tables.outages.height})
    return result


def run(input_dir: Path, output_path: Path, device: str = 'auto', config: Config | None = None,
        diagnostics_json: Path | None = None, diag: diagnostics.Diagnostics | None = None) -> pl.DataFrame:
    """Read the input directory, forecast, write output_path (CSV); the summary of the diagnostics goes to the log
    (and to diagnostics_json when given). Returns the assembled frame of forecast()."""
    started = time.perf_counter()
    config = config or Config.load()
    device = resolve_device(device)
    tables = read_inputs(input_dir, config)
    log.info('inputs read: %d requests (%.1f s)', tables.requests.height, time.perf_counter() - started)
    diag = diag if diag is not None else diagnostics.Diagnostics()
    result = forecast(tables, config, device, diag=diag)
    output.write(result, output_path)
    log.info('wrote %d rows to %s (%.1f s)', result.height, output_path, time.perf_counter() - started)
    diagnostics.report(diag, tables.requests, diag.anchors, diag.extra, diagnostics_json)   # observation only; never raises
    return result
