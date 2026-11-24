"""Gate 2 -- twin/prior_model.py sanity tests (build README section 7, gate 2).

LEVEL 0 CHECK: these tests assert structural properties only (bounds,
monotonicity, staleness behaviour). They do NOT establish that the
placeholder severity->R/C mapping is clinically correct; no data in this
repo could. Same limit as stated in new_architecture_readme.md section 6.
"""

import os
import sys
import unittest

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from twin.prior_model import (
    NEUTRAL_SEVERITY,
    PRIOR_MODEL_VERSION,
    age_widened,
    age_years,
    compute_prior,
    merge_cuff,
    prior_base_cov,
    prior_mean,
    prior_quality,
    refresh_bp_derived,
    severity_score,
)
from twin.state_schema import Prior
from twin.uncertainty import THETA_BOUNDS, is_psd

T0 = 1_700_000_000.0
DAY = 86_400.0
YEAR = 31_557_600.0

HEALTHY = {
    "static": {"age": 35.0, "sbp": 112.0, "dbp": 70.0, "heart_rate": 62.0},
    "rule_derived": {"bp_category": "Normal", "ascvd_10yr_risk_pct": 2.0,
                     "egfr": 105.0, "pulse_pressure": 42.0},
}
SICK = {
    "static": {"age": 78.0, "sbp": 168.0, "dbp": 95.0, "heart_rate": 88.0},
    "rule_derived": {"bp_category": "Hypertension Stage 2",
                     "ascvd_10yr_risk_pct": 24.0, "egfr": 38.0,
                     "pulse_pressure": 73.0},
}


def prior_of(record, **kw):
    kw.setdefault("timestamp", T0)
    return compute_prior(record["static"], record["rule_derived"],
                         record.get("context"), **kw)


class TestGate2Bounds(unittest.TestCase):
    """Gate 2, first half: output always inside the Step-1 bounds."""

    def test_prior_mean_inside_box_for_many_records(self):
        for age in (18.0, 45.0, 70.0, 95.0):
            for sbp, dbp in ((95, 55), (120, 75), (145, 88), (185, 122)):
                for hr in (None, 40.0, 70.0, 141.0, 300.0):
                    static = {"age": age, "sbp": sbp, "dbp": dbp}
                    if hr is not None:
                        static["heart_rate"] = hr
                    m = prior_mean(static, {"bp_category": "Unclassified",
                                            "ascvd_10yr_risk_pct": 0.0,
                                            "egfr": 200.0,
                                            "pulse_pressure": sbp - dbp})
                    self.assertTrue(np.all(m >= THETA_BOUNDS[:, 0]),
                                    f"below box: {m}")
                    self.assertTrue(np.all(m <= THETA_BOUNDS[:, 1]),
                                    f"above box: {m}")

    def test_never_takes_a_cha2ds2_shortcut(self):
        """Hypertension scope: stroke scores must not reach the prior."""
        a = prior_of(HEALTHY)
        b_record = dict(HEALTHY)
        b_record["rule_derived"] = dict(HEALTHY["rule_derived"])
        b_record["rule_derived"].update({
            "cha2ds2_vasc_score": 6, "cha2ds2_vasc_label": "high",
            "cha2ds2_vasc_detail": {"age": 2, "sex": 1, "stroke": 1},
        })
        b = compute_prior(b_record["static"], b_record["rule_derived"],
                          timestamp=T0)
        np.testing.assert_allclose(a.mean, b.mean)
        np.testing.assert_allclose(a.cov, b.cov)
        self.assertIn("cha2ds2", str(b_record["rule_derived"]))
        self.assertNotIn("cha2ds2", " ".join(
            f"{k}" for k in prior_of(HEALTHY).to_dict()))

    def test_empty_record_is_neutral_and_widest(self):
        p = compute_prior({}, {}, timestamp=T0)
        # neutral severity sits on the train-calibrated population centre
        # (R/C baselines in twin/prior_model.py), not on round numbers
        np.testing.assert_allclose(p.mean[:2], [0.69, 0.99])
        self.assertEqual(p.quality, 0.0)
        self.assertEqual(severity_score({}, {})[0], NEUTRAL_SEVERITY)
        # quality 0 -> sigma doubled relative to a full-quality record
        full = prior_base_cov(SICK["static"], SICK["rule_derived"])
        empty = prior_base_cov({}, {})
        self.assertAlmostEqual(float(np.sqrt(empty[0, 0])),
                               2.0 * float(np.sqrt(full[0, 0])))

    def test_covariance_is_psd_and_wide(self):
        for rec in (HEALTHY, SICK):
            p = prior_of(rec)
            self.assertTrue(is_psd(p.cov))
            self.assertTrue(is_psd(p.base_cov))
            # R std at least 10% of the physiological span: a prior must
            # never look more certain than the data behind it.
            self.assertGreaterEqual(np.sqrt(p.cov[0, 0]),
                                    0.10 * (THETA_BOUNDS[0, 1] - THETA_BOUNDS[0, 0]))
            # SV is essentially unknown to the EHR
            self.assertGreaterEqual(np.sqrt(p.cov[3, 3]),
                                    0.30 * (THETA_BOUNDS[3, 1] - THETA_BOUNDS[3, 0]))
        # R and C are anti-correlated (stiff vessels: high R, low C)
        rho = prior_of(SICK).cov[0, 1] / np.sqrt(
            prior_of(SICK).cov[0, 0] * prior_of(SICK).cov[1, 1])
        self.assertLess(rho, -0.3)

    def test_version_and_round_trip(self):
        p = prior_of(SICK)
        self.assertEqual(p.version, PRIOR_MODEL_VERSION)
        back = Prior.from_dict(p.to_dict())
        np.testing.assert_allclose(back.mean, p.mean)
        np.testing.assert_allclose(back.cov, p.cov)
        np.testing.assert_allclose(back.base_cov, p.base_cov)
        self.assertEqual(back.quality, p.quality)


class TestGate2Monotonicity(unittest.TestCase):
    """Gate 2, second half: output moves in the documented direction as
    each input risk score worsens (direction check, not accuracy)."""

    def severity_worsens(self, mutate, expected_r_up=True):
        """Build a family of records where `mutate(record, level)` makes the
        record strictly sicker at higher `level`."""
        family = []
        for level in (0.0, 0.25, 0.5, 0.75, 1.0):
            rec = {"static": dict(HEALTHY["static"]),
                   "rule_derived": dict(HEALTHY["rule_derived"])}
            mutate(rec, level)
            family.append(prior_of(rec))
        r = [p.mean[0] for p in family]
        c = [p.mean[1] for p in family]
        if expected_r_up:
            self.assertTrue(all(b >= a - 1e-12 for a, b in zip(r, r[1:])),
                            f"R did not rise with severity: {r}")
            self.assertTrue(all(b <= a + 1e-12 for a, b in zip(c, c[1:])),
                            f"C did not fall with severity: {c}")
        else:
            self.assertTrue(all(b <= a + 1e-12 for a, b in zip(r, r[1:])),
                            f"R did not fall with severity: {r}")
            self.assertTrue(all(b >= a - 1e-12 for a, b in zip(c, c[1:])),
                            f"C did not rise with severity: {c}")
        return family

    def test_bp_category_worsening(self):
        order = ["Normal", "Elevated", "Hypertension Stage 1",
                 "Hypertension Stage 2", "Hypertensive Crisis"]
        self.severity_worsens(
            lambda rec, lvl: rec["rule_derived"].__setitem__(
                "bp_category", order[int(round(lvl * 4))]))

    def test_ascvd_risk_worsening(self):
        self.severity_worsens(
            lambda rec, lvl: rec["rule_derived"].__setitem__(
                "ascvd_10yr_risk_pct", 1.0 + lvl * 34.0))

    def test_egfr_falling(self):
        self.severity_worsens(
            lambda rec, lvl: rec["rule_derived"].__setitem__(
                "egfr", 110.0 - lvl * 80.0))

    def test_pulse_pressure_widening(self):
        self.severity_worsens(
            lambda rec, lvl: rec["rule_derived"].__setitem__(
                "pulse_pressure", 35.0 + lvl * 55.0))

    def test_age_rising(self):
        self.severity_worsens(
            lambda rec, lvl: rec["static"].__setitem__(
                "age", 20.0 + lvl * 75.0))

    def test_severity_is_a_convex_combination(self):
        """A record sitting at 0.5 in every component lands exactly on the
        baseline prior means -- no component is over-weighted by accident."""
        neutral = {
            "static": {"age": 65.0},                  # (65-40)/50 = 0.5
            "rule_derived": {"bp_category": "Hypertension Stage 1",  # 0.5
                             "ascvd_10yr_risk_pct": 15.0,   # 15/30 = 0.5
                             "egfr": 60.0,                  # (90-60)/60
                             "pulse_pressure": 60.0},       # (60-40)/40
        }
        sev, coverage, parts = severity_score(neutral["static"],
                                              neutral["rule_derived"])
        self.assertAlmostEqual(sev, 0.5, places=6)
        self.assertAlmostEqual(coverage, 1.0)
        self.assertEqual(set(parts), {"bp", "ascvd", "egfr", "pp", "age"})
        np.testing.assert_allclose(prior_mean(neutral["static"],
                                              neutral["rule_derived"])[:2],
                                   [0.69, 0.99])
        # the two extremes of the same family (R clips at the box floor)
        np.testing.assert_allclose(
            prior_mean({"age": 15.0},
                       {"bp_category": "Normal"})[:2], [0.40, 1.39])

    def test_missing_components_renormalise_rather_than_default_to_zero(self):
        """A record with only a BP category must be judged on BP alone --
        dropping the missing pieces must not silently mean 'healthy'."""
        sev, coverage, parts = severity_score({}, {"bp_category": "Hypertensive Crisis"})
        self.assertAlmostEqual(sev, 1.0)
        self.assertAlmostEqual(coverage, 0.40)      # only W_BP is present
        self.assertEqual(parts, {"bp": 1.0})
        p = compute_prior({}, {"bp_category": "Hypertensive Crisis"}, timestamp=T0)
        self.assertGreater(p.mean[0], 1.0)
        self.assertLess(p.mean[1], 1.0)


class TestPriorQuality(unittest.TestCase):
    def test_quality_is_coverage_times_confidence(self):
        full = prior_quality(HEALTHY["static"], HEALTHY["rule_derived"])
        self.assertAlmostEqual(full, 1.0)
        half = prior_quality({}, {}, {"ocr_confidence": 0.5})
        self.assertEqual(half, 0.0)
        partial = prior_quality({"age": 60.0, "sbp": 140.0, "dbp": 90.0}, {})
        self.assertGreater(partial, 0.0)
        self.assertLess(partial, 1.0)
        degraded = prior_quality(HEALTHY["static"], HEALTHY["rule_derived"],
                                 {"ocr_confidence": 0.4})
        self.assertAlmostEqual(degraded, 0.4)

    def test_lower_quality_means_a_wider_prior(self):
        confident = prior_base_cov(HEALTHY["static"], HEALTHY["rule_derived"],
                                   {"ocr_confidence": 1.0})
        blurry = prior_base_cov(HEALTHY["static"], HEALTHY["rule_derived"],
                                {"ocr_confidence": 0.0})
        self.assertGreater(blurry[0, 0], confident[0, 0])
        self.assertTrue(is_psd(blurry))


class TestStaleness(unittest.TestCase):
    """The prior must widen with time since the last cuff/EHR measurement."""

    def test_widening_is_monotone_in_age(self):
        p = compute_prior(SICK["static"], SICK["rule_derived"], timestamp=T0)
        widths = []
        for years in (0.0, 0.25, 1.0, 2.0, 4.0, 5.0):
            aged = age_widened(p, T0 + years * YEAR)
            widths.append(float(np.sqrt(aged.cov[0, 0])))
        self.assertTrue(all(b > a for a, b in zip(widths, widths[1:])),
                        f"R std did not widen with age: {widths}")
        # beyond MAX_AGE_YEARS the widening is capped: an ancient record is
        # not treated as infinitely uncertain, just as untrustworthy as the
        # oldest one we modelled.
        capped = age_widened(p, T0 + 40 * YEAR)
        np.testing.assert_allclose(
            capped.cov, age_widened(p, T0 + 5.0 * YEAR).cov)
        self.assertTrue(is_psd(capped.cov))

    def test_means_do_not_change_with_age(self):
        p = compute_prior(SICK["static"], SICK["rule_derived"], timestamp=T0)
        aged = age_widened(p, T0 + 3 * YEAR)
        np.testing.assert_allclose(aged.mean, p.mean)
        self.assertEqual(aged.timestamp, p.timestamp)
        self.assertEqual(aged.quality, p.quality)
        self.assertGreater(age_years(aged, T0 + 3 * YEAR), 2.9)

    def test_idempotent_never_compounds(self):
        """Ageing twice must equal ageing once -- the widening always comes
        from base_cov, otherwise replaying the same patient would drift the
        covariance to infinity."""
        p = compute_prior(SICK["static"], SICK["rule_derived"], timestamp=T0)
        once = age_widened(p, T0 + YEAR)
        twice = age_widened(age_widened(p, T0 + 0.5 * YEAR), T0 + YEAR)
        again = age_widened(once, T0 + YEAR)
        np.testing.assert_allclose(twice.cov, once.cov)
        np.testing.assert_allclose(again.cov, once.cov)
        self.assertTrue(is_psd(once.cov))

    def test_ageing_backward_or_now_is_a_no_op(self):
        p = compute_prior(SICK["static"], SICK["rule_derived"], timestamp=T0)
        self.assertIs(age_widened(p, T0), p)
        self.assertIs(age_widened(p, T0 - 10 * DAY), p)

    def test_compute_prior_applies_age_from_timestamp_to_as_of(self):
        fresh = compute_prior(SICK["static"], SICK["rule_derived"],
                              timestamp=T0, as_of=T0)
        stale = compute_prior(SICK["static"], SICK["rule_derived"],
                              timestamp=T0, as_of=T0 + 2 * YEAR)
        np.testing.assert_allclose(fresh.cov, fresh.base_cov)
        self.assertGreater(stale.cov[0, 0], fresh.cov[0, 0])
        np.testing.assert_allclose(stale.mean, fresh.mean)

    def test_widened_prior_survives_serialisation(self):
        aged = age_widened(prior_of(SICK), T0 + YEAR)
        back = Prior.from_dict(aged.to_dict())
        np.testing.assert_allclose(back.cov, aged.cov)
        np.testing.assert_allclose(back.base_cov, aged.base_cov)


class TestCuffMerge(unittest.TestCase):
    """Cuff -> Layer 1 only. The merged record must refresh the BP scores so
    a stale category cannot shadow the new measurement."""

    def test_merge_replaces_bp_and_rescores(self):
        static = {"age": 60.0, "sbp": 120.0, "dbp": 75.0, "heart_rate": 70.0}
        rd = {"bp_category": "Normal", "map": 90.0, "pulse_pressure": 45.0,
              "egfr": 80.0}
        ms, mr = merge_cuff(static, rd, 168.0, 92.0)
        self.assertEqual(ms["sbp"], 168.0)
        self.assertEqual(ms["dbp"], 92.0)
        self.assertEqual(mr["bp_category"], "Hypertension Stage 2")
        self.assertAlmostEqual(mr["pulse_pressure"], 76.0)
        self.assertEqual(mr["egfr"], 80.0)          # untouched
        # inputs never mutated
        self.assertEqual(static["sbp"], 120.0)
        self.assertEqual(rd["bp_category"], "Normal")

    def test_merge_moves_the_prior_toward_sicker(self):
        static = {"age": 60.0, "sbp": 120.0, "dbp": 75.0, "heart_rate": 70.0}
        rd = {"bp_category": "Normal", "pulse_pressure": 45.0}
        before = compute_prior(static, rd, timestamp=T0)
        ms, mr = merge_cuff(static, rd, 170.0, 100.0)
        after = compute_prior(ms, mr, timestamp=T0 + 60.0)
        self.assertGreater(after.mean[0], before.mean[0])
        self.assertLess(after.mean[1], before.mean[1])
        self.assertEqual(after.timestamp, T0 + 60.0)

    def test_refresh_without_bp_leaves_record_alone(self):
        rd = {"egfr": 70.0}
        self.assertEqual(refresh_bp_derived({}, rd), rd)
        out = refresh_bp_derived({"sbp": 120.0}, rd)   # dbp missing
        self.assertEqual(out, rd)

    def test_refresh_never_fails_on_garbage_bp(self):
        """An unparseable blood pressure cannot be rescored -- the previous
        derived values are kept rather than replaced by nothing."""
        rd = {"bp_category": "Normal", "egfr": 70.0}
        out = refresh_bp_derived({"sbp": "abc", "dbp": None}, rd)
        self.assertEqual(out, rd)
        self.assertNotIn("map", out)

    def test_no_cuff_field_reaches_the_filter_contract(self):
        """Design guard: Layer 1's output is a Prior, never a raw BP number.
        Nothing in prior_model exposes sbp/dbp as an observation."""
        p = compute_prior(SICK["static"], SICK["rule_derived"], timestamp=T0)
        d = p.to_dict()
        self.assertNotIn("sbp", d)
        self.assertNotIn("dbp", d)


if __name__ == "__main__":
    unittest.main(verbosity=2)
