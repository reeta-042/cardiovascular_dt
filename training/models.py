"""Canonical MindSpore model definitions for the sensor/backbone stack.

This module is the single home of the network classes used by training and
inference. Scripts and the runtime both import from here so there is no
risk of two divergent definitions of the same architecture.

Physiological ranges come from physiology.numerical_windkessel, the single
source of truth for the parameter box.
"""

from __future__ import annotations

import mindspore as ms
import mindspore.nn as nn
import mindspore.ops as ops
from mindspore import Tensor

from physiology.numerical_windkessel import (
    C_RANGE,
    HR_RANGE,
    R_RANGE,
    SV_RANGE,
)

IN_DIM = 12  # see sensor.feature_extraction.FEATURE_NAMES
PRIOR_IN_DIM = 12 + 4 + 4 + 1  # features + prior mean + prior std + quality
DATA_DIR = "./cardiotwin_population_data"

THETA_RANGES = [R_RANGE[1] - R_RANGE[0], C_RANGE[1] - C_RANGE[0],
                HR_RANGE[1] - HR_RANGE[0], SV_RANGE[1] - SV_RANGE[0]]
_RANGES_T = Tensor(THETA_RANGES, ms.float32)


class SurrogateNet(nn.Cell):
    """theta=[R,C,HR,SV] -> x_bar=[SBP,DBP,MAP,PP] physics surrogate."""

    def __init__(self, in_dim: int = 4, out_dim: int = 4,
                 width: int = 64, depth: int = 3):
        super().__init__()
        layers = [nn.Dense(in_dim, width, activation="tanh")]
        for _ in range(depth - 1):
            layers.append(nn.Dense(width, width, activation="tanh"))
        layers.append(nn.Dense(width, out_dim))
        self.net = nn.SequentialCell(layers)

    def construct(self, x):
        return self.net(x)


class FeatureBackbone(nn.Cell):
    """12 ECG/PPG features -> theta=[R,C,HR,SV] in physiological range."""

    def __init__(self, in_dim: int = IN_DIM, width: int = 64,
                 dropout: float = 0.2):
        super().__init__()
        self.net = nn.SequentialCell([
            nn.Dense(in_dim, width, activation="tanh"),
            nn.Dropout(p=dropout),
            nn.Dense(width, width, activation="tanh"),
            nn.Dense(width, 4),
        ])
        self.sigmoid = ops.Sigmoid()

    def construct(self, x):
        raw = self.sigmoid(self.net(x))
        r = R_RANGE[0] + (R_RANGE[1] - R_RANGE[0]) * raw[:, 0:1]
        c = C_RANGE[0] + (C_RANGE[1] - C_RANGE[0]) * raw[:, 1:2]
        hr = HR_RANGE[0] + (HR_RANGE[1] - HR_RANGE[0]) * raw[:, 2:3]
        sv = SV_RANGE[0] + (SV_RANGE[1] - SV_RANGE[0]) * raw[:, 3:4]
        return ops.concat((r, c, hr, sv), axis=1)


class Backbone(nn.Cell):
    """Raw ECG+PPG (B, 2, L) -> theta, with mean/max pooled conv features."""

    def __init__(self, dropout: float = 0.2):
        super().__init__()
        self.conv = nn.SequentialCell([
            nn.Conv1d(2, 16, kernel_size=15, stride=2, pad_mode="same"),
            nn.ReLU(),
            nn.Conv1d(16, 32, kernel_size=9, stride=2, pad_mode="same"),
            nn.ReLU(),
            nn.Conv1d(32, 32, kernel_size=5, stride=2, pad_mode="same"),
            nn.ReLU(),
        ])
        self.head = nn.SequentialCell([
            nn.Dense(64, 64, activation="tanh"),
            nn.Dropout(p=dropout),
            nn.Dense(64, 4),
        ])
        self.sigmoid = ops.Sigmoid()

    def construct(self, x):
        f = self.conv(x)
        mean = ops.reduce_mean(f, 2)
        mx = ops.reduce_max(f, 2)
        feat = ops.concat((mean, mx), axis=1)
        raw = self.sigmoid(self.head(feat))
        r = R_RANGE[0] + (R_RANGE[1] - R_RANGE[0]) * raw[:, 0:1]
        c = C_RANGE[0] + (C_RANGE[1] - C_RANGE[0]) * raw[:, 1:2]
        hr = HR_RANGE[0] + (HR_RANGE[1] - HR_RANGE[0]) * raw[:, 2:3]
        sv = SV_RANGE[0] + (SV_RANGE[1] - SV_RANGE[0]) * raw[:, 3:4]
        return ops.concat((r, c, hr, sv), axis=1)


class PriorAwareFeatureBackbone(nn.Cell):
    """12 ECG/PPG features + EHR prior -> theta (prior-aware research model).

    Input layout (per row), all normalized to a comparable scale:
        [0:12]   features (train-split z-scored by the caller)
        [12:16]  prior mean, mapped to [0, 1] over each physiological range
        [16:20]  prior std, divided by each physiological span
        [20]     prior quality in [0, 1]

    This is the LEARNED variant, kept separate from the Bayesian baseline in
    fusion/bayesian_fusion.py. It must never be described as clinically
    validated; with the current repository it is trained on synthetic data
    only (see training/train_prior_aware_model.py).
    """

    def __init__(self, in_dim: int = PRIOR_IN_DIM, width: int = 96,
                 dropout: float = 0.2):
        super().__init__()
        self.net = nn.SequentialCell([
            nn.Dense(in_dim, width, activation="tanh"),
            nn.Dropout(p=dropout),
            nn.Dense(width, width, activation="tanh"),
            nn.Dense(width, 4),
        ])
        self.sigmoid = ops.Sigmoid()

    def construct(self, x):
        raw = self.sigmoid(self.net(x))
        r = R_RANGE[0] + (R_RANGE[1] - R_RANGE[0]) * raw[:, 0:1]
        c = C_RANGE[0] + (C_RANGE[1] - C_RANGE[0]) * raw[:, 1:2]
        hr = HR_RANGE[0] + (HR_RANGE[1] - HR_RANGE[0]) * raw[:, 2:3]
        sv = SV_RANGE[0] + (SV_RANGE[1] - SV_RANGE[0]) * raw[:, 3:4]
        return ops.concat((r, c, hr, sv), axis=1)


__all__ = [
    "Backbone",
    "DATA_DIR",
    "FeatureBackbone",
    "IN_DIM",
    "PRIOR_IN_DIM",
    "PriorAwareFeatureBackbone",
    "SurrogateNet",
    "THETA_RANGES",
    "_RANGES_T",
]

# Prior-aware training provenance:
#   * train_prior_aware_model.py historically used oracle-plus-noise priors
#     (training/datasets.make_synthetic_prior) because no paired real EHR +
#     sensor cohort exists. Those results are a controlled architecture test.
#   * train_prior_aware_cohort.py now trains the same model on priors produced
#     by the real compile_ehr_record -> build_ehr_prior path over the synthetic
#     repeated-visit cohort. Both artifacts are synthetic_only; neither is
#     clinical validation.
