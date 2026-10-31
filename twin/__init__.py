"""CardioTwin event-based twin package.

Layer map (build README section 1):

  L1  prior_model.py       EHR/rule scores  -> R_prior, C_prior, covariance
  L2  sensor_observation.py  ECG+PPG        -> theta_obs + obs covariance
  L3  state_transition.py + state_filter.py -> filtered state (UKF)
  L4  analysis_layer.py    state + BP sim + clinical scores -> report
  L5  edge_snapshot.py     compact state snapshot for the offline fast path

Cross-cutting:
  state_schema.py   data contracts (State + event dataclasses)
  event_store.py    ordered, per-patient event log
  uncertainty.py    shared covariance math (no duplicated formulas)
  engine.py         event dispatcher + deterministic replay (the entry point)

This __init__ stays import-light on purpose: it must not pull in MindSpore
or the backbone just because someone imports `twin.state_schema`.
"""

__all__ = [
    "state_schema",
    "event_store",
    "uncertainty",
    "prior_model",
    "sensor_observation",
    "state_transition",
    "state_filter",
    "engine",
    "analysis_layer",
    "edge_snapshot",
]

__version__ = "0.1.0-event-twin"
