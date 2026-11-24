"""Tests for the 0D Windkessel solver (zerod_model.py). Physics correctness."""

import unittest

import numpy as np

from physiology.numerical_windkessel import (
    C_RANGE,
    R_RANGE,
    inflow_waveform,
    is_plausible,
    simulate,
    simulate_to_trace,
    validate_theta,
)


class TestWindkesselSteadyState(unittest.TestCase):
    def test_deterministic(self):
        a = simulate(1.0, 1.2, 75.0, 80.0)
        b = simulate(1.0, 1.2, 75.0, 80.0)
        np.testing.assert_array_equal(a, b)

    def test_bridge_variable_shapes_and_ordering(self):
        for R, C, HR, SV in [(1.0, 1.2, 75, 80), (0.5, 0.4, 120, 60), (1.8, 1.6, 50, 120)]:
            x = simulate(R, C, HR, SV)
            self.assertEqual(x.shape, (4,))
            self.assertTrue(x[0] > x[1], f"SBP must exceed DBP, got {x}")
            map_ = (x[0] + 2 * x[1]) / 3.0
            self.assertAlmostEqual(x[2], map_, places=4)
            self.assertAlmostEqual(x[3], x[0] - x[1], places=4)

    def test_dbp_never_above_sbp_many_samples(self):
        rng = np.random.RandomState(7)
        for _ in range(200):
            R = rng.uniform(*R_RANGE)
            C = rng.uniform(*C_RANGE)
            HR = rng.uniform(45, 140)
            SV = rng.uniform(30, 150)
            x = simulate(R, C, HR, SV)
            self.assertLess(x[1], x[0])
            self.assertGreater(x[1], 0)

    def test_mean_pressure_equals_r_co(self):
        """mean(P) = R * CO = R * HR * SV / 60 (exact Windkessel identity)."""
        HR, SV, R = 75.0, 80.0, 1.2
        C = 1.2
        t, P, Q, _ = simulate_to_trace(R, C, HR, SV)
        co_mhg = R * HR * SV / 60.0
        self.assertAlmostEqual(float(P.mean()), co_mhg, delta=co_mhg * 0.04)

    def test_startup_transient_discarded(self):
        """Steady-state should be periodic: every beat identical after discard."""
        t, P, Q, period = simulate_to_trace(1.0, 1.2, 75.0, 80.0)
        n_period = int(round(period / 0.004))
        # Compare last full period vs the one before it
        p_last = P[-n_period:]
        p_prev = P[-2 * n_period:-n_period]
        np.testing.assert_allclose(p_last, p_prev, rtol=1e-3, atol=1e-2)

    def test_map_between_dbp_sbp(self):
        """MAP = (SBP + 2*DBP)/3 must lie between DBP and SBP."""
        for R, C, HR, SV in [(1.0,1.2,75,80),(0.6,0.5,100,50),(2.0,1.8,50,150)]:
            x = simulate(R, C, HR, SV)
            self.assertGreater(x[2], x[1])  # MAP > DBP
            self.assertLess(x[2], x[0])     # MAP < SBP

    def test_plausibility_filter(self):
        self.assertTrue(is_plausible(simulate(1.0, 1.2, 75.0, 80.0)))
        # extreme corner: max R * min C * max SV * max HR -> implausible
        x = simulate(R_RANGE[1], C_RANGE[0], 140.0, 150.0)
        self.assertFalse(is_plausible(x))

    def test_inflow_area_is_stroke_volume(self):
        """Integral of Q(t) over one period equals SV."""
        t, Q, period = inflow_waveform(1.0, 1.2, 72.0, 60.0)
        n_period = int(round(period / 0.004))
        q_last = Q[-n_period:]
        sv_integral = float(np.trapz(q_last, dx=0.004))  # mL
        self.assertAlmostEqual(sv_integral, 60.0, delta=1.0)

    def test_sv_bridge_sensitivity(self):
        """Increasing SV must raise pulse pressure (for fixed R,C,HR)."""
        a = simulate(1.0, 1.2, 75.0, 60.0)
        b = simulate(1.0, 1.2, 75.0, 120.0)
        self.assertGreater(b[3], a[3])   # pulse pressure
        self.assertGreater(b[0], a[0])   # SBP

    def test_r_sensitivity(self):
        """MAP must rise with R at fixed flow."""
        a = simulate(1.0, 1.2, 75.0, 80.0)
        b = simulate(1.8, 1.2, 75.0, 80.0)
        self.assertGreater(b[2], a[2])

    def test_c_sensitivity(self):
        """Higher compliance -> lower pulse pressure for fixed flow."""
        a = simulate(1.2, 0.4, 75.0, 80.0)
        b = simulate(1.2, 1.8, 75.0, 80.0)
        self.assertLess(b[3], a[3])


class TestThetaValidation(unittest.TestCase):
    """Gate 7: the production solver must reject invalid theta, not invent."""

    def test_valid_endpoints_are_accepted(self):
        for theta in ((0.40, 0.30, 45.0, 30.0),
                      (2.20, 2.00, 140.0, 150.0)):
            with self.subTest(theta=theta):
                out = validate_theta(*theta)
                self.assertEqual(len(out), 4)

    def test_out_of_box_values_raise(self):
        bad = [
            (-1.0, 1.0, 70.0, 80.0),     # negative resistance
            (1.0, -1.0, 70.0, 80.0),     # negative compliance
            (1.0, 1.0, 0.0, 80.0),       # zero heart rate
            (1.0, 1.0, 70.0, -5.0),      # negative stroke volume
            (3.0, 1.0, 70.0, 80.0),      # R above box
            (1.0, 1.0, 300.0, 80.0),     # HR above box
        ]
        for theta in bad:
            with self.subTest(theta=theta):
                with self.assertRaises(ValueError):
                    simulate(*theta)

    def test_non_finite_values_raise(self):
        for bad in ((float("nan"), 1.0, 70.0, 80.0),
                    (1.0, float("inf"), 70.0, 80.0),
                    (1.0, 1.0, 70.0, float("nan"))):
            with self.subTest(theta=bad):
                with self.assertRaises(ValueError):
                    simulate(*bad)

    def test_non_numeric_values_raise(self):
        with self.assertRaises(ValueError):
            validate_theta("not-a-number", 1.0, 70.0, 80.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)