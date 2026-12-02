"""Model layer: loading the model files of a configuration and evaluating them.

  store.py       ModelStore, the default ModelBackend: XGBoost boosters and the two GRU networks, loaded once
  matrix.py      feature_matrix: frame columns -> float32 model input (non-finite values as NaN)
  sequence.py    packing of the native frame into GRU sequences and batch-of-one evaluation
  networks.py    HistoryGRUForecaster, the architecture of both GRU members
  tree_heads.py  output heads of the Task B radar-free tree families (ladder / level designs)

Kept free of imports so that `outage_forecast.models.networks` can be imported by the feature builders without
loading XGBoost.
"""
