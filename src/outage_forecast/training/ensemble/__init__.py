"""Training of the v1 ensemble from its recorded recipes (configs/reproduction.json) and the public 2022-2024 inputs.

    python -m outage_forecast.training.ensemble table|fit|compare|export|replay ...   (see cli.py)
    make refit                                                                        (scripts/refit_v1.sh)

  recipes.py    the recipe profile (configs/reproduction.json)
  tables.py     training tables of a year (`table`)
  trees.py      XGBoost members (`fit`, `compare`)
  gru.py        the two GRU networks (`fit`, `compare`)
  families.py   Task B radar-free tree families and the history-free climatology (`fit`)
  export.py     runtime configuration of the fitted files (`export`)
  replay.py     locked comparison with the frozen ensemble on one input (`replay`)
  cli.py        command line; scripts/refit_v1.sh runs table -> fit -> export
"""
