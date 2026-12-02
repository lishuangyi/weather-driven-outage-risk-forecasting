"""Training.

  ensemble/     the v1 ensemble (14 members) from the public 2022-2024 inputs and its recorded recipes
                (python -m outage_forecast.training.ensemble, make refit)
  reference.py  reference trainer: one XGBoost model per task on the DuckDB training table
                (python -m outage_forecast.training.reference, make train)
  workflow.py   point-in-time features and as-of labels for a window, and scoring of predictions
                (python -m outage_forecast.training.workflow prepare | evaluate)
"""
