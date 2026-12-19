"""Unified benchmark evaluation workflow for CardioSynx serving models.

Evaluates both production models through their canonical serving code paths:
  * ``cardiosynx_sensor`` (sensor-only ECG/PPG backbone)
  * ``cardiosynx`` (paired ECG/PPG + EHR prior-aware model)
alongside ``population_mean``, ``prior_only``, and ``bayesian_fusion`` baselines.
"""

from benchmark.schema import BenchmarkDataset, check_no_patient_leakage

__all__ = ["BenchmarkDataset", "check_no_patient_leakage"]
