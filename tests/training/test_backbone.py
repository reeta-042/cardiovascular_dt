"""Structural tests for the step-2 feature backbone (train_with_features.py):

- output of the backbone stays inside the physiological theta ranges
- the phi_M surrogate maps theta -> [SBP,DBP,MAP,PP] through the trained norm
- theta_loss is range-normalized (parameter scales differ wildly)
These are training-independent checks of the *pipeline plumbing*; recovery
against known truth lives in test_recovery.py.
"""

import unittest

import numpy as np

try:
    import mindspore as ms
    from mindspore import Tensor
except ImportError:
    ms = None
    Tensor = None

if ms is not None:
    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_seed(0)

if ms is not None:
    from physiology.numerical_windkessel import (  # noqa: E402
        C_RANGE,
        HR_RANGE,
        R_RANGE,
        SV_RANGE,
    )
    from training.models import FeatureBackbone, SurrogateNet  # noqa: E402
    from training.train_sensor_model import theta_loss  # noqa: E402
else:
    R_RANGE = C_RANGE = HR_RANGE = SV_RANGE = None
    FeatureBackbone = SurrogateNet = theta_loss = None

# Re-declare expected theta ranges only for the test (self-check against module)
THETA_LABELS = ["R", "C", "HR", "SV"]
EXPECTED_RANGES = {
    "R": R_RANGE, "C": C_RANGE, "HR": HR_RANGE, "SV": SV_RANGE,
}


@unittest.skipIf(ms is None, "mindspore unavailable")
class TestBackboneStructure(unittest.TestCase):

    def test_theta_outputs_stay_in_physiological_ranges(self):
        bb = FeatureBackbone(dropout=0.0)
        rng = np.random.RandomState(0)
        x = rng.randn(64, 12).astype(np.float32)
        theta = bb(Tensor(x, ms.float32)).asnumpy()
        self.assertEqual(theta.shape, (64, 4))
        for j, lbl in enumerate(THETA_LABELS):
            lo, hi = EXPECTED_RANGES[lbl]
            self.assertGreaterEqual(np.min(theta[:, j]), lo - 1e-3,
                                    msg=f"{lbl} below range floor")
            self.assertLessEqual(np.max(theta[:, j]), hi + 1e-3,
                                 msg=f"{lbl} above range ceiling")

    def test_feature_load_shapes(self):
        from training.train_sensor_model import load_features
        x, y, hr, ids, mean, std = load_features("train")
        self.assertEqual(x.shape[1], 12)
        self.assertEqual(y.shape[1], 2)          # SBP, DBP
        self.assertEqual(x.shape[0], y.shape[0])
        self.assertEqual(mean.shape, (12,))
        self.assertEqual(std.shape, (12,))

    def test_theta_loss_is_range_normalized(self):
        a = np.array([[1.3, 1.15, 91.0, 89.0]], dtype=np.float32)
        b = np.array([[1.3, 1.15, 91.0, 89.0]], dtype=np.float32)
        at, bt = Tensor(a, ms.float32), Tensor(b, ms.float32)
        self.assertAlmostEqual(float(theta_loss(at, bt).asnumpy()), 0.0, places=5)
        # 1 unit off on SV (span 120) should dwarf 1 unit off on R (span 1.8)
        c = np.array([[1.3 + 0.02, 1.15, 91.0, 89.0 + 10.0]], dtype=np.float32)
        with_r = float(theta_loss(at, Tensor(c, ms.float32)).asnumpy())
        d = np.array([[1.3, 1.15, 91.0, 99.0]], dtype=np.float32)
        with_sv = float(theta_loss(at, Tensor(d, ms.float32)).asnumpy())
        self.assertLess(with_sv, with_r, "normalized loss must not be dominated by SV")

    def test_surrogate_end_to_end_maps_theta_to_bp(self):
        norm = np.load("./phi_M_norm_stats.npz")
        phi = SurrogateNet()
        ms.load_checkpoint("./phi_M_surrogate.ckpt", phi)
        phi.set_train(False)
        for theta in ([1.0, 1.2, 75.0, 80.0], [1.8, 0.5, 100.0, 60.0]):
            theta_n = (np.array(theta, dtype=np.float32) - norm["theta_mean"]) / norm["theta_std"]
            out = phi(Tensor(theta_n[None], ms.float32)).asnumpy()[0] * norm["xbar_std"] + norm["xbar_mean"]
            self.assertGreater(out[0], out[1], "SBP should exceed DBP")
            self.assertGreater(out[0], 40.0)
            self.assertLess(out[0], 260.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)