"""Reproduction of the frozen ensemble: the archived training-time rules re-implemented in outage_forecast.training.ensemble."""
import math

import polars as pl

from outage_forecast.training.ensemble.tables import legacy_truth_a

T = 1_700_000_100 // 900 * 900


def _outages(rows):
    return pl.DataFrame({'row': list(range(len(rows))), 'county': [r[0] for r in rows], 'timestamp_s': [float(r[1]) for r in rows],
                         'source_s': [float(r[1]) for r in rows], 'count': [r[2] for r in rows]})


def test_truth_is_the_four_point_mean_over_the_denominator():
    o = _outages([('a', T - 2700, 10.), ('a', T - 1800, 20.), ('a', T - 900, 30.), ('a', T, 40.)])
    assert legacy_truth_a(o, {'a': 100}, pl.DataFrame({'county': ['a'], 'target': [T]}))[0] == 0.25


def test_a_missing_quarter_makes_the_truth_missing():
    o = _outages([('a', T - 2700, 10.), ('a', T - 900, 30.), ('a', T, 40.)])
    assert math.isnan(legacy_truth_a(o, {'a': 100}, pl.DataFrame({'county': ['a'], 'target': [T]}))[0])


def test_only_a_mean_above_one_is_missing():
    """Archived rule: one quarter above the denominator is kept when the mean stays <= 1 (the scorer drops it)."""
    keys = pl.DataFrame({'county': ['a'], 'target': [T]})
    kept = _outages([('a', T - 2700, 150.), ('a', T - 1800, 50.), ('a', T - 900, 50.), ('a', T, 50.)])
    assert legacy_truth_a(kept, {'a': 100}, keys)[0] == 0.75
    dropped = _outages([('a', T - 2700, 150.), ('a', T - 1800, 150.), ('a', T - 900, 150.), ('a', T, 50.)])
    assert math.isnan(legacy_truth_a(dropped, {'a': 100}, keys)[0])


def test_cohort_digest_depends_on_the_key_values_not_on_their_objects():
    import numpy as np

    from outage_forecast.training.ensemble.replay import cohort_sha256

    def keys(county):
        return np.rec.fromarrays([np.array([1.0, 2.0]), np.array([county, '06037'], dtype=object),
                                  np.array(['ARC01', 'ARC02'], dtype=object), np.array([3.0, 4.0])])
    true = np.array([0.1, 0.2])
    a, b = keys(''.join(['48', '201'])), keys('48201')   # equal strings, different objects
    assert cohort_sha256(a, true) == cohort_sha256(b, true)
    assert cohort_sha256(keys('48202'), true) != cohort_sha256(a, true)
