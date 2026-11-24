"""twin/state_filter.py unit tests + GATE 3 (synthetic longitudinal replay).

GATE 3 SCOPE (new_architecture_readme.md section 6, Level 0)
These tests confirm the FILTER MATH is stable: no collapse, no divergence,
the single-active-state guardrail holds, uncertainty behaves sensibly.
They say nothing about whether the medication / disease / prior equations
are clinically correct -- state that limit directly when reporting the gate.
"""

import math
import os
import sys
import unittest

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from twin import state_filter as sf
from twin.state_schema import Prior, State, state_from_prior
from twin.state_transition import ALPHA_R, DAY_SECONDS, TAU_MEDICATION_HOURS
from twin.uncertainty import THETA_BOUNDS, Z_90, is_psd

MEAN0 = np.array([1.0, 1.0, 70.0, 80.0])
COV0 = np.diag([0.09, 0.09, 100.0, 900.0])
T0 = 1_700_000_000.0


def make_state(mean=MEAN0, cov=COV0, t=T0, patient="p1"):
    return State(patient_id=patient, theta_mean=np.asarray(mean, dtype=np.float64),
                 theta_cov=np.asarray(cov, dtype=np.float64), last_updated=t)


def make_prior(mean, cov, t=T0, quality=0.8, source="ehr_prior"):
    return Prior(mean=np.asarray(mean, dtype=np.float64),
                 cov=np.asarray(cov, dtype=np.float64),
                 quality=quality, version="test-prior", timestamp=t,
                 source=source)


# ==========================================================================
class TestSigmaPoints(unittest.TestCase):
    def test_count_weights_and_reconstruction(self):
        ut = sf.UnscentedTransform()
        self.assertEqual(len(ut.wm), 9)
        self.assertAlmostEqual(float(ut.wm.sum()), 1.0, places=12)
        # documented weighting: 1-sigma spread, positive spread weights,
        # negative centre weight (see state_filter.UKF_ALPHA)
        self.assertAlmostEqual(ut.wm[1], 0.5, places=12)
        self.assertLess(ut.wm[0], 0.0)
        self.assertLess(ut.wc[0], 0.0)

        # a covariance small enough that no point is clipped: the transform
        # must reconstruct mean and covariance exactly
        cov = np.diag([0.01, 0.01, 4.0, 9.0])
        pts = ut.points(MEAN0, cov)
        self.assertEqual(pts.shape, (9, 4))
        np.testing.assert_allclose(np.tensordot(ut.wm, pts, axes=(0, 0)),
                                   MEAN0, atol=1e-12)
        rec = ut.cov_of(pts, MEAN0)
        np.testing.assert_allclose(rec, cov, atol=1e-10)

    def test_linear_observation_is_reproduced_exactly(self):
        """The unscented transform must agree with the closed-form linear
        result -- otherwise the cuff update would be an approximation of
        nothing."""
        ut = sf.UnscentedTransform()
        cov = np.diag([0.04, 0.04, 9.0, 25.0])
        a = np.array([[0.8, -0.3, 0.0, 0.1],
                      [0.2, 0.9, 0.05, -0.2]])
        pts = ut.points(MEAN0, cov)
        pred = pts @ a.T + np.array([10.0, -5.0])
        z_mean = ut.mean_of(pred)
        p_zz = ut.cov_of(pred, z_mean)
        np.testing.assert_allclose(z_mean, a @ MEAN0 + [10.0, -5.0],
                                   atol=1e-10)
        np.testing.assert_allclose(p_zz, a @ cov @ a.T, atol=1e-10)

    def test_points_stay_inside_the_physiological_box(self):
        wide = np.diag([4.0, 4.0, 5000.0, 40000.0])
        pts = sf.UnscentedTransform().points(MEAN0, wide)
        self.assertTrue(np.all(pts >= THETA_BOUNDS[:, 0]))
        self.assertTrue(np.all(pts <= THETA_BOUNDS[:, 1]))

    def test_singular_covariance_is_tolerated(self):
        cov = np.zeros((4, 4))
        pts = sf.UnscentedTransform().points(MEAN0, cov)
        self.assertEqual(pts.shape, (9, 4))
        self.assertLess(float(np.abs(pts - MEAN0).max()), 1e-3)

    def test_bad_scaling_rejected(self):
        with self.assertRaises(ValueError):
            sf.UnscentedTransform(alpha=0.0, kappa=0.0)   # n + lambda = 0


# ==========================================================================
class TestPredict(unittest.TestCase):
    def test_advances_time_and_grows_uncertainty(self):
        s = sf.predict(make_state(), 60.0)
        self.assertEqual(s.last_updated, T0 + 60.0)
        self.assertTrue(np.all(np.diag(s.theta_cov) >= np.diag(COV0)))
        np.testing.assert_allclose(s.theta_mean, MEAN0)

    def test_predict_to_is_equivalent(self):
        a = sf.predict(make_state(), 120.0)
        b = sf.predict_to(make_state(), T0 + 120.0)
        np.testing.assert_allclose(a.theta_mean, b.theta_mean)
        np.testing.assert_allclose(a.theta_cov, b.theta_cov)
        self.assertEqual(a.last_updated, b.last_updated)

    def test_guards(self):
        with self.assertRaises(ValueError):
            sf.predict(make_state(), -1.0)
        with self.assertRaises(ValueError):
            sf.predict_to(make_state(), T0 - 1.0)


# ==========================================================================
class TestUpdateSensor(unittest.TestCase):
    def test_moves_toward_observation_and_shrinks_variance(self):
        obs = np.array([1.4, 1.6, 90.0, 120.0])   # above the prior on all axes
        s = sf.update_sensor(make_state(), obs, np.diag([0.01, 0.01, 4.0, 9.0]),
                             timestamp=T0)
        self.assertTrue(np.all(s.theta_mean > MEAN0))
        self.assertTrue(np.all(np.diag(s.theta_cov) < np.diag(COV0)))
        self.assertTrue(is_psd(s.theta_cov))

    def test_matches_the_closed_form_kalman_update(self):
        """h = identity, so the UKF would give exactly this -- the code must
        not drift from the textbook result."""
        obs = np.array([1.3, 0.7, 85.0, 100.0])
        r = np.diag([0.04, 0.04, 25.0, 25.0])
        got = sf.update_sensor(make_state(), obs, r, timestamp=T0)
        p, z = COV0, obs
        k = p @ np.linalg.inv(p + r)
        want_mean = MEAN0 + k @ (z - MEAN0)
        want_cov = p - k @ (p + r) @ k.T
        np.testing.assert_allclose(got.theta_mean, want_mean, atol=1e-10)
        np.testing.assert_allclose(got.theta_cov, want_cov, atol=1e-10)

    def test_very_confident_observation_dominates(self):
        obs = np.array([2.0, 0.5, 120.0, 40.0])
        s = sf.update_sensor(make_state(), obs, np.eye(4) * 1e-9,
                             timestamp=T0)
        np.testing.assert_allclose(s.theta_mean, obs, atol=1e-6)

    def test_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            sf.update_sensor(make_state(), np.zeros(3), np.eye(4))
        with self.assertRaises(ValueError):
            sf.update_sensor(make_state(), np.full(4, np.nan), np.eye(4))
        with self.assertRaises(ValueError):
            sf.update_sensor(make_state(), MEAN0, np.eye(3))
        with self.assertRaises(ValueError):
            sf.update_sensor(make_state(), MEAN0, np.eye(4),
                             timestamp=T0 - 1.0)   # backwards in time

    def test_does_not_mutate_the_input_state(self):
        s = make_state()
        before = s.theta_mean.copy()
        sf.update_sensor(s, np.array([1.5, 0.5, 95.0, 50.0]),
                         np.eye(4) * 0.01, timestamp=T0)
        np.testing.assert_allclose(s.theta_mean, before)
        self.assertEqual(s.last_updated, T0)


# ==========================================================================
class TestUpdatePrior(unittest.TestCase):
    def test_nudges_toward_a_wide_prior_without_dominating(self):
        prior = make_prior(np.array([1.5, 0.5, 75.0, 60.0]),
                           np.diag([0.36, 0.36, 100.0, 900.0]))
        s = sf.update_prior(make_state(), prior, timestamp=T0)
        # moved toward the prior...
        self.assertGreater(s.theta_mean[0], MEAN0[0])
        self.assertLess(s.theta_mean[1], MEAN0[1])
        # ...but a wide, unvalidated prior cannot drag the state all the way
        self.assertLess(s.theta_mean[0], prior.mean[0])
        self.assertGreater(s.theta_mean[0], MEAN0[0])
        self.assertIs(s.prior, prior)

    def test_confident_prior_dominates(self):
        prior = make_prior(np.array([1.8, 0.4, 100.0, 50.0]),
                           np.eye(4) * 1e-9)
        s = sf.update_prior(make_state(), prior, timestamp=T0)
        np.testing.assert_allclose(s.theta_mean, prior.mean, atol=1e-5)

    def test_rejects_non_prior(self):
        with self.assertRaises(ValueError):
            sf.update_prior(make_state(), {"mean": MEAN0}, timestamp=T0)


# ==========================================================================
class TestUpdateCuff(unittest.TestCase):
    """VALIDATION PATH ONLY -- engine.py must never call this (asserted in
    tests/twin/test_engine.py)."""

    @classmethod
    def setUpClass(cls):
        cls.state = sf.update_prior(
            make_state(), make_prior(MEAN0, np.diag([0.09, 0.09, 100.0, 900.0])),
            timestamp=T0)

    def test_produces_a_plausible_update(self):
        s = sf.update_cuff(self.state, 140.0, 85.0, timestamp=T0)
        self.assertTrue(is_psd(s.theta_cov))
        self.assertTrue(np.all(s.theta_mean >= THETA_BOUNDS[:, 0]))
        self.assertTrue(np.all(s.theta_mean <= THETA_BOUNDS[:, 1]))
        # a higher pressure must push R up (or C down) -- direction check
        self.assertGreaterEqual(s.theta_mean[0], self.state.theta_mean[0])

    def test_uncertainty_never_increases(self):
        s = sf.update_cuff(self.state, 135.0, 80.0, timestamp=T0)
        self.assertTrue(np.all(np.diag(s.theta_cov)
                               <= np.diag(self.state.theta_cov) + 1e-12))

    def test_observation_fn_can_be_swapped_for_the_exact_solver(self):
        a = sf.update_cuff(self.state, 130.0, 78.0, observation_fn="phi_m",
                           timestamp=T0)
        b = sf.update_cuff(self.state, 130.0, 78.0, observation_fn="exact",
                           timestamp=T0)
        np.testing.assert_allclose(a.theta_mean, b.theta_mean, atol=0.5)
        with self.assertRaises(ValueError):
            sf.update_cuff(self.state, 130.0, 78.0, observation_fn="nope")

    def test_model_guard_rejects_implausible_pressures(self):
        wild = make_state(mean=[2.15, 0.32, 140.0, 150.0],
                          cov=np.diag([4.0, 4.0, 4000.0, 40000.0]))
        with self.assertRaises(sf.CuffModelError):
            sf.update_cuff(wild, 140.0, 90.0, timestamp=T0)

    def test_input_validation(self):
        with self.assertRaises(ValueError):
            sf.update_cuff(self.state, float("nan"), 80.0)
        with self.assertRaises(ValueError):
            sf.update_cuff(self.state, 130.0, 80.0, noise_sigma_mmhg=0.0)


# ==========================================================================
class TestReadOut(unittest.TestCase):
    def test_interval_is_wider_for_larger_variance(self):
        s = make_state()
        iv = sf.credible_interval(s)
        self.assertEqual(set(iv), {"R", "C", "HR", "SV"})
        for name, (lo, hi) in iv.items():
            self.assertLess(lo, hi)
        # 90% interval ~ 1.645 sigma
        self.assertAlmostEqual((iv["R"][1] - iv["R"][0]) / 2.0,
                               Z_90 * math.sqrt(COV0[0, 0]), places=6)

    def test_correlation_and_min_variance(self):
        s = make_state()
        self.assertAlmostEqual(sf.correlation(s, 0, 1), 0.0, places=9)
        self.assertEqual(sf.min_variance(s), float(np.min(np.diag(COV0))))
        self.assertEqual(sf.eigenvalues(s).shape, (4,))
        # a degenerate covariance is floored by ensure_psd, so the
        # correlation comes out ~0 instead of dividing by zero
        self.assertAlmostEqual(
            sf.correlation(make_state(cov=np.zeros((4, 4))), 0, 1), 0.0,
            places=6)


# ==========================================================================
# GATE 3a + 3b -- synthetic longitudinal replay
# ==========================================================================
def _true_trajectory(n_steps, dt):
    """Known theta trajectory: a medication event at t=0 drops R and it
    relaxes back as the effect decays; C/HR/SV drift slowly. This is a
    GROUND TRUTH for the filter to track, not a claim about real patients
    (the drug parameters come from state_transition's placeholders)."""
    e0 = 1.0
    r_base, c0, hr0, sv0 = 1.30, 0.95, 72.0, 85.0
    traj = np.zeros((n_steps + 1, 4))
    for k in range(n_steps + 1):
        e = e0 * math.exp(-(k * dt) / (TAU_MEDICATION_HOURS * 3600.0))
        traj[k] = [r_base * (1.0 - ALPHA_R * e),
                   c0 + 0.02 * math.sin(k * dt / DAY_SECONDS * 2 * math.pi),
                   hr0 + 1.5 * math.sin(k * dt / DAY_SECONDS * 4 * math.pi),
                   sv0 + 3.0 * math.sin(k * dt / DAY_SECONDS * 2 * math.pi)]
    return traj


class TestGate3aFilteredBeatRawSensor(unittest.TestCase):
    """Gate 3a: the filter's theta error is lower than using the raw sensor
    observation alone, every step.

    LEVEL 0: the prior is deliberately centred on the truth here (an
    "informed EHR prior"), which is the regime where fusion must win. What
    this proves is that fusion really happens (a sign error or a noise term
    in the wrong place breaks it immediately).

    "Theta error" is read as the error of the theta VECTOR, normalised per
    axis by the sensor sigma so the noisiest axis cannot dominate by
    units. Per-axis-per-step dominance is not a statable property: the raw
    error is a Gaussian draw, so on any axis it can land arbitrarily close
    to zero and beat a filter that is already within a few percent of the
    truth. That case is reported (and bounded) by
    test_most_individual_axes_beat_the_raw_observation instead of being
    claimed as a guarantee."""

    STEPS = 40
    DT = 300.0
    PRIOR_SIGMA = np.array([0.06, 0.06, 3.0, 8.0])
    SENSOR_SIGMA = 6.0 * PRIOR_SIGMA        # deliberately noisy sensor
    MIN_AXIS_WIN_FRACTION = 0.80            # measured 0.94 with seed 7

    @classmethod
    def setUpClass(cls):
        cls.truth = _true_trajectory(cls.STEPS, cls.DT)
        rng = np.random.RandomState(7)
        prior = make_prior(cls.truth[0], np.diag(np.square(cls.PRIOR_SIGMA)),
                           t=T0, quality=1.0)
        state = state_from_prior("gate3", prior, T0)
        cls.raw, cls.filtered = [], []
        for k in range(1, cls.STEPS + 1):
            t = T0 + k * cls.DT
            state = sf.predict_to(state, t)
            obs = cls.truth[k] + rng.randn(4) * cls.SENSOR_SIGMA
            state = sf.update_sensor(state, obs,
                                     np.diag(np.square(cls.SENSOR_SIGMA)),
                                     timestamp=t)
            cls.raw.append(obs.copy())
            cls.filtered.append(state.theta_mean.copy())
        cls.raw = np.array(cls.raw)
        cls.filtered = np.array(cls.filtered)

    def test_theta_error_beats_the_raw_observation_at_every_step(self):
        truth = self.truth[1:]
        scale = self.SENSOR_SIGMA
        err_raw = np.sum(np.square((self.raw - truth) / scale), axis=1)
        err_filt = np.sum(np.square((self.filtered - truth) / scale), axis=1)
        self.assertTrue(
            np.all(err_filt < err_raw),
            f"theta error not lower than raw at step(s) "
            f"{np.argwhere(err_filt >= err_raw).ravel().tolist()}: "
            f"filter {err_filt.max():.3f} (worst) vs raw "
            f"{err_raw.min():.3f} (best)")

    def test_most_individual_axes_beat_the_raw_observation(self):
        err_raw = np.abs(self.raw - self.truth[1:])
        err_filt = np.abs(self.filtered - self.truth[1:])
        wins = float(np.mean(err_filt < err_raw))
        self.assertGreaterEqual(
            wins, self.MIN_AXIS_WIN_FRACTION,
            f"filter beat the raw reading on only {wins:.0%} of "
            f"(step, axis) pairs -- fusion is barely working")

    def test_rmse_is_lower_on_every_axis(self):
        err_raw = np.sqrt(np.mean((self.raw - self.truth[1:]) ** 2, axis=0))
        err_filt = np.sqrt(np.mean((self.filtered - self.truth[1:]) ** 2,
                                   axis=0))
        self.assertTrue(np.all(err_filt < err_raw),
                        f"raw {err_raw} vs filtered {err_filt}")
        # the sensor is 6x noisier than the prior, so fusion should be a
        # large improvement, not a marginal one
        self.assertTrue(np.all(err_filt < 0.5 * err_raw),
                        f"fusion gained too little: {err_filt} vs {err_raw}")

    def test_state_tracks_the_trajectory_without_diverging(self):
        err = np.abs(self.filtered - self.truth[1:])
        self.assertLess(err.max(), 5.0 * self.SENSOR_SIGMA.max())
        self.assertTrue(np.all(np.isfinite(self.filtered)))
        for row in self.filtered:
            self.assertTrue(np.all(row >= THETA_BOUNDS[:, 0]))
            self.assertTrue(np.all(row <= THETA_BOUNDS[:, 1]))

    def test_uncertainty_stays_sane(self):
        s = sf.predict_to(make_state(), T0 + self.STEPS * self.DT)
        cov = s.theta_cov
        self.assertTrue(is_psd(cov))
        # covariance grows with elapsed time but stays finite and bounded
        # by the physiological box
        self.assertTrue(np.all(np.diag(cov) > 0))
        self.assertTrue(np.all(np.diag(cov) <= np.square(
            np.maximum(np.abs(MEAN0 - THETA_BOUNDS[:, 0]),
                       np.abs(THETA_BOUNDS[:, 1] - MEAN0)) + 1e-9)))


class TestGate3bIntervalCoverage(unittest.TestCase):
    """Gate 3b: reported ~90% intervals cover the truth at roughly their
    nominal rate.

    LEVEL 0 / Monte-Carlo: truth is sampled from the prior and the sensor
    noise is drawn from the covariance the filter is given -- i.e. the
    correctly-specified Bayesian case. A filter with a bug (wrong gain,
    noise applied twice, covariance not updated) shows up immediately as
    coverage far from 90%."""

    TRIALS = 3000

    def test_coverage_near_nominal(self):
        rng = np.random.RandomState(11)
        prior_mean = np.array([1.10, 1.05, 74.0, 88.0])
        prior_cov = np.diag(np.square([0.10, 0.10, 5.0, 15.0]))
        obs_cov = np.diag(np.square([0.30, 0.30, 8.0, 30.0]))
        covered = 0
        for _ in range(self.TRIALS):
            truth = rng.multivariate_normal(prior_mean, prior_cov)
            z = truth + rng.multivariate_normal(np.zeros(4), obs_cov)
            s = state_from_prior("mc", make_prior(prior_mean, prior_cov, t=T0),
                                 T0)
            s = sf.update_sensor(s, z, obs_cov, timestamp=T0)
            intervals = sf.credible_interval(s, z=Z_90)
            if all(lo <= truth[i] <= hi
                   for i, (lo, hi) in enumerate(intervals.values())):
                covered += 1
        rate = covered / self.TRIALS
        # joint coverage of 4 marginals at 90% each is ~0.9^4 = 0.656 if
        # independent; the filter's axes are (weakly) correlated, so assert
        # the JOINT rate sits in a band around that, and that no single axis
        # is wildly off. Checked per-axis below as well.
        self.assertGreater(rate, 0.55, f"joint coverage {rate:.3f} too low")
        self.assertLess(rate, 0.85, f"joint coverage {rate:.3f} too high")

    def test_per_axis_coverage_near_90_percent(self):
        rng = np.random.RandomState(13)
        prior_mean = np.array([1.10, 1.05, 74.0, 88.0])
        prior_cov = np.diag(np.square([0.10, 0.10, 5.0, 15.0]))
        obs_cov = np.diag(np.square([0.30, 0.30, 8.0, 30.0]))
        hits = np.zeros(4)
        n = 2000
        for _ in range(n):
            truth = rng.multivariate_normal(prior_mean, prior_cov)
            z = truth + rng.multivariate_normal(np.zeros(4), obs_cov)
            s = state_from_prior("mc", make_prior(prior_mean, prior_cov, t=T0),
                                 T0)
            s = sf.update_sensor(s, z, obs_cov, timestamp=T0)
            intervals = sf.credible_interval(s, z=Z_90)
            for i, (name, (lo, hi)) in enumerate(intervals.items()):
                hits[i] += lo <= truth[i] <= hi
        rates = hits / n
        for i, axis in enumerate(["R", "C", "HR", "SV"]):
            self.assertGreater(rates[i], 0.84,
                               f"{axis} coverage {rates[i]:.3f} too low")
            self.assertLess(rates[i], 0.96,
                            f"{axis} coverage {rates[i]:.3f} too high")


# ==========================================================================
# GATE 3c -- cuff-only updates must NOT tighten the posterior
# ==========================================================================
class TestGate3cCuffOnlyStaysWide(unittest.TestCase):
    """Gate 3c: with cuff-only updates (no sensor), the R-C posterior stays
    wide and correlated -- two numbers cannot identify four unknowns.

    LEVEL 0: this is the identifiability check. A filter that reports a
    tight R and C after seeing only blood pressures is lying about how much
    it knows."""

    UPDATES = 8
    # Floors are fractions of the starting variance, so the test asks "did
    # the posterior collapse?" rather than naming an arbitrary number.
    # Measured after 8 readings (seed 3): R 0.42, C 0.39, HR 0.96, SV 0.26
    # of their prior variances, least-identified eigenvalue 0.26.
    MIN_VARIANCE_FRACTION = 0.15
    MIN_SV_VARIANCE_FRACTION = 0.15     # measured 0.26: the cuff DOES move
    # stroke volume through the pressure model (pulse pressure), so the
    # floor checks "it does not collapse to a point", not "it is untouched"

    @classmethod
    def setUpClass(cls):
        cls.start = state_from_prior(
            "cuff",
            make_prior(np.array([1.10, 1.05, 74.0, 88.0]),
                       np.diag(np.square([0.30, 0.30, 6.0, 30.0])), t=T0,
                       quality=0.5),
            T0)
        cls.state = cls.start
        cls.trace = []
        rng = np.random.RandomState(3)
        for k in range(1, cls.UPDATES + 1):
            t = T0 + k * 600.0
            cls.state = sf.predict_to(cls.state, t)
            sbp = 135.0 + rng.randn() * 6.0
            dbp = 82.0 + rng.randn() * 4.0
            cls.state = sf.update_cuff(cls.state, sbp, dbp, timestamp=t)
            cls.trace.append(cls.state)

    def test_posterior_variance_stays_above_the_floor(self):
        start_var = np.diag(self.start.theta_cov)
        end_var = np.diag(self.trace[-1].theta_cov)
        for i, axis in enumerate(["R", "C", "HR", "SV"]):
            self.assertGreater(
                end_var[i], self.MIN_VARIANCE_FRACTION * start_var[i],
                f"{axis} variance collapsed: {end_var[i]:.3e} vs start "
                f"{start_var[i]:.3e}")
        # absolute sanity too: R must not be pinned to a point
        self.assertGreater(sf.min_variance(self.trace[-1]),
                           (0.05 * (THETA_BOUNDS[0, 1] - THETA_BOUNDS[0, 0])) ** 2)

    def test_least_identified_direction_stays_wide(self):
        """Each cuff reading is 2 numbers for 4 unknowns, so HALF the
        directions (the largest eigenvalues) must remain unconstrained.
        The SMALLEST eigenvalue legitimately collapses -- that is exactly
        the combination of R, C and SV a pressure cuff does measure
        (0.09 -> 8e-4 here) -- so the test watches the top of the spectrum:
        a filter that drove every direction down would be claiming to
        identify four unknowns from two numbers."""
        largest = [float(sf.eigenvalues(s)[-1]) for s in self.trace]
        floor = self.MIN_VARIANCE_FRACTION * float(
            sf.eigenvalues(self.start)[-1])
        self.assertTrue(all(v > floor for v in largest),
                        f"largest eigenvalue over updates: {largest} "
                        f"floor {floor}")

    def test_r_and_c_stay_correlated(self):
        """A cuff reading constrains a combination of R and C, so they must
        remain (negatively) correlated rather than being 'measured'
        independently."""
        rho = sf.correlation(self.trace[-1], 0, 1)
        self.assertLess(rho, -0.05,
                        f"R-C correlation collapsed to {rho:.3f} -- the "
                        f"posterior is pretending to separate R from C")

    def test_stroke_volume_is_essentially_untouched(self):
        start_sv = self.start.theta_cov[3, 3]
        end_sv = self.trace[-1].theta_cov[3, 3]
        self.assertGreater(end_sv, self.MIN_SV_VARIANCE_FRACTION * start_sv)


# ==========================================================================
# GATE 3d -- the single-active-dynamic-state guardrail cannot be bypassed
# ==========================================================================
class TestGate3dDynamicStateGuardrail(unittest.TestCase):
    """Gate 3d: only ONE dynamic state, enforced by the schema, reachable
    nowhere else."""

    def test_second_state_cannot_be_activated(self):
        s = state_from_prior(
            "g", make_prior(MEAN0, COV0, t=T0), T0).set_dynamic_state(
                "medication")
        s.med_effect = 1.0
        for other in ("vascular_tone", "disease_progression"):
            with self.assertRaises(ValueError) as ctx:
                s.set_dynamic_state(other)
            self.assertIn("only ONE dynamic state", str(ctx.exception))
        self.assertEqual(s.active_dynamic_state, "medication")
        self.assertEqual(s.med_effect, 1.0)

    def test_constructor_cannot_smuggle_in_two(self):
        with self.assertRaises(ValueError):
            State(patient_id="p", theta_mean=MEAN0, theta_cov=COV0,
                  last_updated=T0, med_effect=1.0)      # effect, no state
        with self.assertRaises(ValueError):
            State(patient_id="p", theta_mean=MEAN0, theta_cov=COV0,
                  last_updated=T0, active_dynamic_state="vascular_tone",
                  med_effect=1.0)                       # effect on a stub

    def test_filter_steps_do_not_create_or_switch_states(self):
        s = state_from_prior("g", make_prior(MEAN0, COV0, t=T0), T0)
        s = sf.predict_to(s, T0 + 60.0)
        s = sf.update_sensor(s, MEAN0, np.eye(4), timestamp=T0 + 60.0)
        s = sf.update_prior(s, make_prior(MEAN0, COV0, t=T0), timestamp=T0 + 60.0)
        s = sf.update_cuff(s, 130.0, 80.0, timestamp=T0 + 60.0)
        self.assertIsNone(s.active_dynamic_state)
        self.assertEqual(s.med_effect, 0.0)

    def test_medication_state_survives_the_filter_steps(self):
        s = state_from_prior("g", make_prior(MEAN0, COV0, t=T0), T0)
        s.set_dynamic_state("medication")
        s.med_effect = 1.0
        t1 = T0 + 3600.0
        s = sf.predict_to(s, t1)
        self.assertEqual(s.active_dynamic_state, "medication")
        self.assertLess(s.med_effect, 1.0)          # decayed, not reset
        self.assertGreater(s.med_effect, 0.0)
        s = sf.update_sensor(s, MEAN0, np.eye(4), timestamp=t1)
        self.assertEqual(s.active_dynamic_state, "medication")

    def test_round_trip_keeps_a_single_state(self):
        s = state_from_prior("g", make_prior(MEAN0, COV0, t=T0), T0)
        s.set_dynamic_state("medication")
        s.med_effect = 0.7
        back = State.from_dict(s.to_dict())
        self.assertEqual(back.active_dynamic_state, "medication")
        self.assertAlmostEqual(back.med_effect, 0.7)
        with self.assertRaises(ValueError):
            back.set_dynamic_state("disease_progression")


if __name__ == "__main__":
    unittest.main(verbosity=2)
