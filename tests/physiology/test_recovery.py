"""Recovery regression test: the backbone must NOT collapse R/C/SV/HR to
constants on synthetic known-truth data (see planc_readme.md and
_common.py for why SV is given a loose floor).

Checks only artifacts that actually exist -- the suite depends on which
training stage has been run, but every present checkpoint must be sane.
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _recovery_common import AVAILABLE, CORR_FLOORS, SPREAD_RATIO_FLOORS, evaluate_ckpt

CANDIDATES = [
    ("backbone_pretrained.ckpt", "pretrained"),
    ("backbone_features_best.ckpt", "fine-tuned (canonical deploy artifact)"),
]


@unittest.skipIf(not AVAILABLE, "mindspore unavailable")
class TestRecovery(unittest.TestCase):

    def test_all_present_checkpoints_recover(self):
        checked = 0
        failures = []
        for ckpt, label in CANDIDATES:
            res = evaluate_ckpt(ckpt)
            if res is None:
                continue
            checked += 1
            for param in ("R", "C", "HR", "SV"):
                d = res[param]
                corr_ok = d["corr"] >= CORR_FLOORS[param]
                spread_ok = (d["pred_std"] / d["true_std"]) >= SPREAD_RATIO_FLOORS[param]
                if not (corr_ok and spread_ok):
                    failures.append(
                        f"{label} {param}: corr={d['corr']:.3f} "
                        f"spread_ratio={d['pred_std']/d['true_std']:.2f} "
                        f"(floor corr {CORR_FLOORS[param]}, ratio {SPREAD_RATIO_FLOORS[param]})")
        self.assertGreater(checked, 0, "No checkpoint artifacts found to test")
        self.assertEqual(failures, [], "\n" + "\n".join(failures))


if __name__ == "__main__":
    unittest.main(verbosity=2)