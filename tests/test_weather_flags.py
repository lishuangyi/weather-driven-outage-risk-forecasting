"""Task B weather interpolation and the weather_available flag (brief 4.5): the current semantics, pinned down.

weather_available = 1 means a 00Z run can be identified for the target (from either hourly endpoint, and the two
endpoints do not come from different runs). The interpolated values additionally need BOTH endpoints from that run,
so a target with one endpoint missing has weather_available = 1 and NULL values. The frozen models were trained with
this definition, so it is documented and tested here rather than changed.
"""
import math

import polars as pl

from outage_forecast.features.weather import WEATHER_FEATURES, task_b_weather
from outage_forecast.inputs import WEATHER_FIELDS

H = 3600
DAY = 86400
ISSUE = 10 * DAY + 6 * H          # 06Z issue; the 00Z run of the same day is usable
RUN = 10 * DAY                    # 00Z run
OTHER_RUN = 9 * DAY               # previous day's 00Z run
COUNTY = '48201'


def _weather(rows):
    """rows: (run, target hour, TMP__mean); every other field NaN; available at the run time."""
    data = {'county': [COUNTY] * len(rows), 'run': [r[0] for r in rows], 'availability': [r[0] for r in rows],
            'target': [r[1] for r in rows]}
    for f in WEATHER_FIELDS:
        data[f] = [r[2] if f == 'TMP__mean' else float('nan') for r in rows]
    return pl.DataFrame(data).with_columns(pl.col('run', 'availability', 'target').cast(pl.Int64))


def _frame(targets):
    data = {'county': [COUNTY] * len(targets), 'issue': [ISSUE] * len(targets), 'target': targets,
            'lead_minutes': [(t - ISSUE) // 60 for t in targets]}
    frame = pl.DataFrame(data).with_columns(pl.col('issue', 'target', 'lead_minutes').cast(pl.Int64))
    return frame.with_columns(*[pl.lit(None, pl.Float32).alias(c) for c in WEATHER_FEATURES])


def _run(weather_rows, targets):
    out = task_b_weather(_frame(targets), _weather(weather_rows), [COUNTY], {COUNTY: 'R'})
    return {r['target']: (r['TMP__mean'], r['weather_available']) for r in out.iter_rows(named=True)}


def _missing(v):
    return v is None or (isinstance(v, float) and math.isnan(v))


def test_both_endpoints_from_one_run_are_interpolated():
    t = ISSUE + H + 15 * 60                                   # 07:15, between 07Z and 08Z
    got = _run([(RUN, ISSUE + H, 10.0), (RUN, ISSUE + 2 * H, 14.0)], [t])
    assert got[t][0] == 11.0 and got[t][1] == 1.0


def test_missing_left_endpoint_flags_available_without_values():
    t = ISSUE + H + 15 * 60
    got = _run([(RUN, ISSUE + 2 * H, 14.0)], [t])
    assert _missing(got[t][0]) and got[t][1] == 1.0


def test_missing_right_endpoint_flags_available_without_values():
    t = ISSUE + H + 15 * 60
    got = _run([(RUN, ISSUE + H, 10.0)], [t])
    assert _missing(got[t][0]) and got[t][1] == 1.0


def test_endpoints_from_different_runs_are_not_mixed():
    """The latest-available 00Z run is chosen per hour; when the two hours resolve to different runs, nothing is used."""
    t = ISSUE + H + 15 * 60
    got = _run([(OTHER_RUN, ISSUE + H, 10.0), (RUN, ISSUE + 2 * H, 14.0)], [t])
    assert _missing(got[t][0]) and got[t][1] == 0.0


def test_target_on_the_hour_needs_one_endpoint():
    t = ISSUE + 2 * H
    got = _run([(RUN, ISSUE + 2 * H, 14.0)], [t])
    assert got[t][0] == 14.0 and got[t][1] == 1.0


def test_lead_beyond_the_last_forecast_hour_is_unavailable():
    """No run covers either endpoint (end of the forecast horizon): flag 0, values missing."""
    t = ISSUE + 6 * H + 15 * 60
    got = _run([(RUN, ISSUE + H, 10.0), (RUN, ISSUE + 2 * H, 14.0)], [t])
    assert _missing(got[t][0]) and got[t][1] == 0.0
