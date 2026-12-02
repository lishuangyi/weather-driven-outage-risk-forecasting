"""The two forecasting tasks. Each turns its native frame (features.base.native_frame) into native predictions with
`predict_native(frame, tables, history, radar, models, config, diag=None) -> NativePrediction`: it assembles the
member inputs, calls the model backend (models.store.ModelBackend), blends the members and applies the per-row
fallback routes of the configuration.

  task_a.py   48 h, hourly: 0.4 GRU + 0.4 joint tree + 0.2 Q95; radar, weather and history fallbacks
  task_b.py   6 h, 15-minute native leads: 0.5 joint tree + 0.5 GRU; radar-free tree system, climatology
  result.py   NativePrediction
"""
