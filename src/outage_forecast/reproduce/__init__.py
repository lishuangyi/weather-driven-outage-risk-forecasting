"""Re-fitting the frozen v1.0.0 ensemble from its recorded recipes (configs/reproduction.json).

    python -m outage_forecast.reproduce table|fit|compare|export|replay ...   (see reproduce/cli.py)

  recipes.py    the reproduction profile
  tables.py     training tables of a year (`table`)
  trees.py      XGBoost members (`fit`, `compare`)
  gru.py        the two GRU networks (`fit`, `compare`)
  families.py   Task B radar-free tree families and the history-free climatology (`fit`)
  _export.py    runtime configuration of the re-fitted files (`export`)
  _replay.py    locked 2025 replay against the frozen ensemble (`replay`)
  cli.py        command line; scripts/reproduce_v1.sh runs table -> fit -> export
"""
from ._export import export
from ._replay import replay
from .cli import main
from .families import fit_climatology, fit_family
from .gru import compare_gru, fit_gru
from .tables import build_table, legacy_truth_a, write_table
from .trees import compare, fit

__all__ = ['build_table', 'compare', 'compare_gru', 'export', 'fit', 'fit_climatology', 'fit_family', 'fit_gru',
           'legacy_truth_a', 'main', 'replay', 'write_table']
