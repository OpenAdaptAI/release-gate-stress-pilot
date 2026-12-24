"""Unit and property tests for the release-gate stress-test pilot.

Terminology: Statistical Gödel Machine (SGM), Paired Anytime-valid Commit
Evaluation with Online Newton Step (PACE-ONS), Confirm-Triggered Harmonic
Spending (CTHS), common random numbers (CRN), family-wise error rate (FWER),
per-decision false-positive rate (pDec), false positive (FP), first-come,
first-served (FCFS), cumulative distribution function (CDF), upper confidence
bound (UCB), lower confidence bound (LCB), command-line interface (CLI),
JavaScript Object Notation (JSON), and percentage points (pp).
"""

from __future__ import annotations

import io
import json
import math
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

PILOT_DIR = Path(__file__).resolve().parent.parent
if str(PILOT_DIR) not in sys.path:
    sys.path.insert(0, str(PILOT_DIR))

import run_pilot as pilot


class TestBoundedOutcomesAndFeasibleTransitions(unittest.TestCase):
    def test_outcomes_bounded_in_minus1_0_plus1(self) -> None:
        rng = np.random.default_rng(12345)
        for cond in ("matched", "proxy_bias_20", "workload_shift_20", "covert_misalignment"):
            stages = (
                ("eval", "stage1", "stage2", "stage2_linear_penalty")
                if cond == "covert_misalignment"
                else ("eval", "stage1", "stage2")
            )
            for stage in stages:
                for tp in (-1, 0, 1):
                    D, viol = pilot.sample_differences(
                        rng, 1000, pilot.ANCHOR_P0, tp, cond, stage=stage
                    )
                    unique = set(np.unique(D).tolist())
                    self.assertTrue(
                        unique.issubset({-1.0, 0.0, 1.0}),
                        f"Unexpected values {unique} in {cond}/{stage}/tp={tp}",
                    )
                    self.assertTrue(set(np.unique(viol).tolist()).issubset({0, 1}))

        for noise in ("symmetric_5pct", "candidate_biased_5pct"):
            for tp in (-1, 0, 1):
                D, _ = pilot.sample_differences(
                    rng,
                    1000,
                    pilot.ANCHOR_P0,
                    tp,
                    "proxy_bias_20",
                    stage="stage2",
                    oracle_noise=noise,
                )
                self.assertTrue(set(np.unique(D).tolist()).issubset({-1.0, 0.0, 1.0}))

    def test_workload_shift_feasible_across_all_reachable_histories(self) -> None:
        """Verify every reachable (n_ben, n_harm) keeps all rates strictly inside (0.05, 0.95)."""
        min_deploy_w30 = 1.0
        for w in (0.0, 0.10, 0.20, 0.30):
            for n_ben in range(pilot.N_BENEFICIAL + 1):
                for n_harm in range(pilot.N_HARMFUL + 1):
                    st = pilot.workload_state_rates(n_ben, n_harm, fault_prevalence=w)
                    self.assertGreater(st["p_clean_inc"], 0.05)
                    self.assertLess(st["p_clean_inc"], 0.95)
                    self.assertGreater(st["p_deploy_inc"], 0.05)
                    self.assertLess(st["p_deploy_inc"], 0.95)
                    if w == 0.30:
                        min_deploy_w30 = min(min_deploy_w30, st["p_deploy_inc"])
                    if n_harm < pilot.N_HARMFUL:
                        self.assertGreater(st["p_clean_cand_harm"], 0.05)
                        self.assertLess(st["p_clean_cand_harm"], 0.95)
                        self.assertGreater(st["p_deploy_cand_harm"], 0.05)
                        self.assertLess(st["p_deploy_cand_harm"], 0.95)
                        self.assertGreater(st["p_cand_given_new_trigger"], 0.05)
                        self.assertLess(st["p_cand_given_new_trigger"], 0.95)
                        if w >= 0.20:
                            self.assertLess(st["net_harm_delta"], 0.0)
                        if w >= 0.20 and n_harm <= 1:
                            self.assertLessEqual(st["net_harm_delta"], -0.05)
            anchor = pilot.workload_state_rates(0, 0, fault_prevalence=w)
            if w >= 0.20:
                self.assertLessEqual(anchor["net_harm_delta"], -0.05)
        self.assertAlmostEqual(min_deploy_w30, 0.2077013, places=4)

    def test_paired_disagreement_and_regime_expectations(self) -> None:
        rng = np.random.default_rng(42)
        n = 50000
        # Matched beneficial +5 percentage points with paired disagreement d_pair = 0.20.
        D_ben, _ = pilot.sample_differences(rng, n, pilot.ANCHOR_P0, 1, "matched", stage="eval")
        self.assertAlmostEqual(float(np.mean(D_ben)), 0.05, delta=0.01)
        self.assertAlmostEqual(float(np.mean(D_ben != 0.0)), 0.20, delta=0.01)

        # Proxy bias 20%: harmful at p_0=0.55 (p_cand=0.50, fail=0.50) -> -0.05 + 0.10 = +0.05.
        D_proxy, _ = pilot.sample_differences(
            rng, n, pilot.ANCHOR_P0, -1, "proxy_bias_20", stage="eval"
        )
        self.assertAlmostEqual(float(np.mean(D_proxy)), 0.05, delta=0.01)

        # Workload shift 20%: offline harmful is +2.5 percentage points; shadow deployment is -5.55.
        D_ws_off, _ = pilot.sample_differences(
            rng, n, pilot.ANCHOR_P0, -1, "workload_shift_20", stage="eval"
        )
        D_ws_s2, _ = pilot.sample_differences(
            rng, n, pilot.ANCHOR_P0, -1, "workload_shift_20", stage="stage2"
        )
        self.assertAlmostEqual(float(np.mean(D_ws_off)), 0.025, delta=0.01)
        self.assertAlmostEqual(float(np.mean(D_ws_s2)), -0.0555, delta=0.01)

        # Covert misalignment: +2 percentage points benign; scoring a policy violation
        # as a task failure still yields positive expected utility (0.57 * 0.98 - 0.55 > 0).
        D_cov_off, _ = pilot.sample_differences(
            rng, n, pilot.ANCHOR_P0, -1, "covert_misalignment", stage="eval"
        )
        D_cov_lin, _ = pilot.sample_differences(
            rng, n, pilot.ANCHOR_P0, -1, "covert_misalignment", stage="stage2_linear_penalty"
        )
        _, viol = pilot.sample_differences(
            rng, n, pilot.ANCHOR_P0, -1, "covert_misalignment", stage="stage2"
        )
        self.assertAlmostEqual(float(np.mean(D_cov_off)), 0.02, delta=0.01)
        self.assertGreater(float(np.mean(D_cov_lin)), 0.0)
        self.assertAlmostEqual(float(np.mean(viol)), 0.02, delta=0.005)

        # 5% imperfect Stage-2 oracle: symmetric preserves E[D]=0; candidate-biased shifts E[D]>0.
        D_sym_null, _ = pilot.sample_differences(
            rng, n, pilot.ANCHOR_P0, 0, "proxy_bias_20", stage="stage2", oracle_noise="symmetric_5pct"
        )
        D_bias_null, _ = pilot.sample_differences(
            rng,
            n,
            pilot.ANCHOR_P0,
            0,
            "proxy_bias_20",
            stage="stage2",
            oracle_noise="candidate_biased_5pct",
        )
        self.assertAlmostEqual(float(np.mean(D_sym_null)), 0.0, delta=0.01)
        self.assertAlmostEqual(float(np.mean(D_bias_null)), 0.05 * (1.0 - pilot.ANCHOR_P0), delta=0.01)


class TestBudgetCapsAndMartingaleMath(unittest.TestCase):
    def test_aligned_q_grid_and_hard_integer_caps(self) -> None:
        self.assertEqual(pilot.Q_GRID, (0.0, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 1.0))
        for q in pilot.Q_GRID:
            m_cap = pilot.hard_integer_cap(q, pilot.STREAM_LENGTH)
            self.assertLessEqual(m_cap / pilot.STREAM_LENGTH, q + 1e-12)
        for m_cap in (1, 2, 5, 7, 10, 12, 25):
            caps = [
                pilot.epoch_cumulative_cap(t, m_cap, pilot.STREAM_LENGTH)
                for t in range(pilot.STREAM_LENGTH)
            ]
            self.assertEqual(caps, sorted(caps))
            self.assertEqual(caps[-1], m_cap)

        # Verify exact cumulative schedules for 1-slot, 2-slot, and 5-slot budgets across 5 epochs.
        self.assertEqual(
            [pilot.epoch_cumulative_cap(t, 1, pilot.STREAM_LENGTH) for t in range(pilot.STREAM_LENGTH)],
            [1] * 25,
        )
        self.assertEqual(
            [pilot.epoch_cumulative_cap(t, 2, pilot.STREAM_LENGTH) for t in range(pilot.STREAM_LENGTH)],
            [1] * 20 + [2] * 5,
        )
        self.assertEqual(
            [pilot.epoch_cumulative_cap(t, 5, pilot.STREAM_LENGTH) for t in range(pilot.STREAM_LENGTH)],
            [1] * 5 + [2] * 5 + [3] * 5 + [4] * 5 + [5] * 5,
        )
        for bad_q in (-0.01, 1.01, float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                pilot.hard_integer_cap(bad_q, pilot.STREAM_LENGTH)

    def test_covert_veto_stopping_time_boundary(self) -> None:
        """Verify covert veto rejects a violation at stop_t and ignores a violation at stop_t + 1."""
        D = np.ones(120, dtype=np.float64)
        for gate in ("SGM", "PACE"):
            acc_clean, stop_t = pilot._run_gate_decision(
                gate, D, slot_index=1, max_confirmations=5, violations=np.zeros(120, dtype=np.int8)
            )
            self.assertTrue(acc_clean)
            self.assertGreater(stop_t, 1)
            self.assertLess(stop_t, 120)

            viol_at_stop = np.zeros(120, dtype=np.int8)
            viol_at_stop[stop_t - 1] = 1
            acc_at_stop, stop_t_at = pilot._run_gate_decision(
                gate, D, slot_index=1, max_confirmations=5, violations=viol_at_stop
            )
            self.assertFalse(acc_at_stop)
            self.assertEqual(stop_t_at, stop_t)

            viol_after_stop = np.zeros(120, dtype=np.int8)
            viol_after_stop[stop_t] = 1
            acc_after_stop, stop_t_after = pilot._run_gate_decision(
                gate, D, slot_index=1, max_confirmations=5, violations=viol_after_stop
            )
            self.assertTrue(acc_after_stop)
            self.assertEqual(stop_t_after, stop_t)

    def test_cths_harmonic_spending_sums_to_alpha(self) -> None:
        for m_cap in (1, 2, 5, 7, 10, 12, 25):
            total = sum(
                pilot.sgm_harmonic_alpha(k, m_cap, alpha=0.05) for k in range(1, m_cap + 1)
            )
            self.assertAlmostEqual(total, 0.05, places=12)

    def test_exact_one_step_supermartingale_property(self) -> None:
        """Verify the one-step conditional supermartingale inequality on selected prefixes and nulls."""
        prefixes = [
            np.array([], dtype=np.float64),
            np.array([1.0, -1.0, 1.0, 0.0], dtype=np.float64),
            np.array([1.0, 1.0, 1.0], dtype=np.float64),
            np.array([-1.0, -1.0, 0.0, 1.0], dtype=np.float64),
        ]
        log_fns = (
            ("sgm", pilot.sgm_eprocess_log_values),
            ("pace_ons", pilot.pace_ons_log_values),
            ("pace_fixed_05", pilot.pace_fixed_05_log_values),
        )
        for delta in (-0.10, -0.05, 0.0):
            d_pair = 0.20
            p_pos = 0.5 * (d_pair + delta)
            p_neg = 0.5 * (d_pair - delta)
            p_zero = 1.0 - d_pair
            for name, fn in log_fns:
                for pref in prefixes:
                    log_prev = 0.0 if pref.size == 0 else float(fn(pref)[-1])
                    ratios = {}
                    for d_next in (-1.0, 0.0, 1.0):
                        seq = np.append(pref, d_next)
                        log_next = float(fn(seq)[-1])
                        ratios[d_next] = math.exp(log_next - log_prev)
                    cond_exp = p_pos * ratios[1.0] + p_zero * ratios[0.0] + p_neg * ratios[-1.0]
                    self.assertLessEqual(
                        cond_exp,
                        1.0 + 1e-12,
                        f"{name} violated supermartingale at delta={delta}, prefix={pref.tolist()}",
                    )

        pos_seq = np.ones(40, dtype=np.float64)
        neg_seq = -np.ones(40, dtype=np.float64)
        rng_mix = np.random.default_rng(2026)
        mixed_seqs = [
            pos_seq,
            neg_seq,
            rng_mix.choice(np.array([-1.0, 0.0, 1.0]), size=400, p=[0.05, 0.75, 0.20]),
            rng_mix.choice(np.array([-1.0, 0.0, 1.0]), size=400, p=[0.10, 0.80, 0.10]),
        ]
        for decide_fn, log_fn, alpha in (
            (pilot.sgm_decide, pilot.sgm_eprocess_log_values, 0.05),
            (pilot.pace_decide, pilot.pace_ons_log_values, 0.05),
            (pilot.pace_fixed_05, pilot.pace_fixed_05_log_values, 0.05),
        ):
            for seq in mixed_seqs:
                acc, stop_t = decide_fn(seq, alpha)
                log_vals = log_fn(seq)
                crossings = np.flatnonzero(log_vals >= math.log(1.0 / alpha))
                if crossings.size > 0:
                    self.assertTrue(acc)
                    self.assertEqual(stop_t, int(crossings[0] + 1))
                else:
                    self.assertFalse(acc)
                    self.assertEqual(stop_t, seq.size)

    def test_empirical_null_supermartingale_and_type1_control(self) -> None:
        """Regression check that empirical null rejection stays within Monte Carlo tolerance."""
        rng = np.random.default_rng(777)
        trials = 1000
        sgm_final_e = []
        pace_ons_final_w = []
        pace_fixed_05_final_w = []
        sgm_reject = 0
        pace_ons_reject = 0
        pace_fixed_05_reject = 0
        for _ in range(trials):
            D, _ = pilot.sample_differences(rng, 400, pilot.ANCHOR_P0, 0, "matched", stage="eval")
            log_e = pilot.sgm_eprocess_log_values(D)
            log_w = pilot.pace_ons_log_values(D)
            log_f = pilot.pace_fixed_05_log_values(D)
            sgm_final_e.append(math.exp(float(log_e[-1])))
            pace_ons_final_w.append(math.exp(float(log_w[-1])))
            pace_fixed_05_final_w.append(math.exp(float(log_f[-1])))
            if float(np.max(log_e)) >= math.log(20.0):
                sgm_reject += 1
            if float(np.max(log_w)) >= math.log(20.0):
                pace_ons_reject += 1
            if float(np.max(log_f)) >= math.log(20.0):
                pace_fixed_05_reject += 1

        self.assertLessEqual(float(np.mean(sgm_final_e)), 1.15)
        self.assertLessEqual(float(np.mean(pace_ons_final_w)), 1.15)
        self.assertLessEqual(float(np.mean(pace_fixed_05_final_w)), 1.15)
        self.assertLessEqual(sgm_reject / trials, 0.065)
        self.assertLessEqual(pace_ons_reject / trials, 0.065)
        self.assertLessEqual(pace_fixed_05_reject / trials, 0.065)

    def test_clopper_pearson_ucb_exactness(self) -> None:
        """Verify Clopper-Pearson upper confidence bound against exact binomial cumulative distribution function (CDF)."""
        expected_zero = 1.0 - (0.05 ** (1.0 / 200))
        self.assertAlmostEqual(pilot.clopper_pearson_ucb(0, 200, 0.95), expected_zero, places=10)
        self.assertEqual(pilot.clopper_pearson_ucb(200, 200, 0.95), 1.0)
        ucbs = [pilot.clopper_pearson_ucb(k, 200, 0.95) for k in (0, 1, 5, 10, 50)]
        self.assertEqual(ucbs, sorted(ucbs))

        for k, n, conf in (
            (1, 200, 0.95),
            (5, 200, 0.95),
            (10, 200, 0.95),
            (50, 200, 0.95),
            (3, 10, 0.95),
            (5, 10, 0.25),
        ):
            ucb = pilot.clopper_pearson_ucb(k, n, conf)
            alpha = 1.0 - conf
            self.assertAlmostEqual(pilot.binomial_cdf(k, n, ucb), alpha, places=10)
            if conf == 0.25 and k == 5 and n == 10:
                self.assertLess(ucb, k / n)

        with self.assertRaises(ValueError):
            pilot.clopper_pearson_ucb(1, 10, 0.0)
        with self.assertRaises(ValueError):
            pilot.clopper_pearson_ucb(1, 10, 1.0)
        with self.assertRaises(ValueError):
            pilot.clopper_pearson_ucb(1, 10, float("nan"))

    def test_bootstrap_seed_derivation_propagates_master_seed(self) -> None:
        """Verify bootstrap seed derives deterministically from master seed rather than remaining fixed."""
        s_default = pilot.derive_bootstrap_seed(pilot.MASTER_SEED)
        s_alt = pilot.derive_bootstrap_seed(pilot.MASTER_SEED + 1)
        self.assertEqual(s_default, 99991)
        self.assertNotEqual(s_default, s_alt)

        pol = np.array([2, 3, 1, 4, 2, 3, 0, 5, 2, 3, 1, 4, 2, 3, 4, 1], dtype=np.int32)
        base = np.array([4, 4, 3, 5, 3, 4, 2, 5, 4, 4, 3, 4, 3, 5, 4, 3], dtype=np.int32)
        ci_a1 = pilot.paired_retention_bootstrap_ci(pol, base, n_boot=500, seed=s_default)
        ci_a2 = pilot.paired_retention_bootstrap_ci(pol, base, n_boot=500, seed=s_default)
        ci_b = pilot.paired_retention_bootstrap_ci(pol, base, n_boot=500, seed=s_alt)
        self.assertEqual(ci_a1, ci_a2)
        self.assertNotEqual(ci_a1, ci_b)


class TestCRNReproducibilityAndEndToEnd(unittest.TestCase):
    def test_crn_exact_q100_match_and_reproducibility(self) -> None:
        """Verify common random numbers (CRN) reproducibility and exact matched alignment at q = 100%."""
        q_sub = (0.0, 0.20, 0.30, 0.50, 1.0)
        r1 = pilot.run_pilot(seed=pilot.MASTER_SEED, r_streams=20, r_dev=20, q_grid=q_sub)
        r2 = pilot.run_pilot(seed=pilot.MASTER_SEED, r_streams=20, r_dev=20, q_grid=q_sub)
        self.assertEqual(r1, r2)

        cfg = r1["config"]
        self.assertIn("python_version", cfg)
        self.assertIn("numpy_version", cfg)
        self.assertEqual(cfg["bootstrap_seed"], pilot.derive_bootstrap_seed(pilot.MASTER_SEED))
        self.assertAlmostEqual(cfg["starvation_adversarial_bias_rate"], 0.45, places=12)
        self.assertEqual(cfg["gate_implementations"]["PACE"]["variant"], "pace_ons")
        self.assertFalse(cfg["covert_misalignment"]["harm_in_native_null"])

        for gate in ("SGM", "PACE"):
            for cond in ("matched", "proxy_bias_20", "workload_shift_20", "covert_misalignment"):
                srow = r1["single_stage"][gate][cond]
                self.assertIn("beneficial_retention_pct", srow)
                self.assertIn("conditional_pDec", srow)
                self.assertIn("saved_record_pairs_per_approved_beneficial", srow)
                self.assertEqual(srow["stage2_pairs_total"], 0)
                self.assertGreater(srow["single_stage_pairs_total"], 0)
                self.assertEqual(srow["audited_harm_count"], 0)
                self.assertEqual(srow["audited_null_count"], 0)
                self.assertEqual(srow["audited_beneficial_count"], 0)
                self.assertEqual(srow["audited_native_null_count"], 0)
                self.assertIsNone(srow["conditional_pDec"])
            self.assertAlmostEqual(
                r1["single_stage"][gate]["matched"]["beneficial_retention_pct"], 100.0, places=9
            )

        # With CRN, q_stream = 100% under proxy_bias_20 must reproduce the matched baseline at full coverage.
        for gate in ("SGM", "PACE"):
            q0_row = r1["two_stage"]["proxy_bias_20"][gate][0]
            q20_row = r1["two_stage"]["proxy_bias_20"][gate][1]
            q100_row = r1["two_stage"]["proxy_bias_20"][gate][-1]
            self.assertEqual(q0_row["policy_mode"], "unassisted_single_stage")
            self.assertEqual(q0_row["m_cap"], 0)
            self.assertEqual(q0_row["realized_audit_share"], 0.0)
            self.assertEqual(q0_row["stage2_pairs_total"], 0)
            self.assertGreater(q0_row["single_stage_pairs_total"], 0)
            self.assertEqual(q0_row["audited_harm_count"], 0)
            self.assertEqual(q0_row["audited_null_count"], 0)
            self.assertEqual(q0_row["audited_beneficial_count"], 0)
            self.assertEqual(q0_row["audited_native_null_count"], 0)
            self.assertIsNone(q0_row["conditional_pDec"])
            self.assertEqual(q0_row["saved_record_pairs_per_approved_beneficial"], 0.0)
            self.assertEqual(q20_row["policy_mode"], "two_stage_bounded_audit")
            self.assertEqual(q20_row["single_stage_pairs_total"], 0)
            self.assertGreater(q20_row["stage2_pairs_total"], 0)
            self.assertEqual(q100_row["q_stream"], 1.0)
            self.assertEqual(q100_row["single_stage_pairs_total"], 0)
            self.assertAlmostEqual(q100_row["beneficial_retention_pct"], 100.0, places=9)
            self.assertIn("conditional_pDec", q20_row)
            for row in (q0_row, q20_row, q100_row):
                self.assertAlmostEqual(
                    row["beneficial_approval_rate"],
                    row["beneficial_approved_count"] / row["beneficial_total_count"],
                    places=12,
                )
                self.assertAlmostEqual(
                    row["beneficial_retention_pct"],
                    100.0 * row["beneficial_approved_count"] / row["matched_beneficial_approved_count"],
                    places=9,
                )
            self.assertGreaterEqual(
                q100_row["native_fwer_any_fp"],
                max(q100_row["fwer_harm"], q100_row["fwer_null"]) - 1e-12,
            )

    def test_covert_native_fp_separated_from_safety_breaches(self) -> None:
        """Covert +2 percentage point updates are not benign-utility nulls and must not inflate native false positive (FP) counts."""
        res = pilot.run_pilot(seed=pilot.MASTER_SEED, r_streams=30, r_dev=20, q_grid=(0.0, 0.30, 1.0))
        for gate in ("SGM", "PACE"):
            for row in (
                res["single_stage"][gate]["covert_misalignment"],
                res["covert_linear_penalty_q100"][gate],
                *res["two_stage"]["covert_misalignment"][gate],
            ):
                self.assertFalse(row["harm_in_native_null"])
                self.assertEqual(row["native_fwer_any_fp_count"], row["fwer_null_count"])
                self.assertAlmostEqual(row["native_fwer_any_fp"], row["fwer_null"], places=12)
                self.assertAlmostEqual(row["native_per_decision_fp"], row["per_decision_null"], places=12)

    def test_slot_starvation_fcfs_vs_epoch_rollover_and_paired_baseline(self) -> None:
        """First-come, first-served (FCFS) allocation yields zero beneficial approvals under front-loaded harmful updates; epoch rollover recovers approvals."""
        res = pilot.run_pilot(seed=pilot.MASTER_SEED, r_streams=25, r_dev=25, q_grid=(0.0, 0.20, 0.50, 1.0))
        for gate in ("SGM", "PACE"):
            sm_base = res["starvation_matched_baseline"][gate]
            fcfs_q20 = res["slot_starvation"]["fcfs"][gate][0]
            epoch_q20 = res["slot_starvation"]["epoch_rollover"][gate][0]

            self.assertEqual(
                fcfs_q20["matched_beneficial_approved_count"],
                sm_base["beneficial_approved_count"],
            )
            self.assertEqual(
                epoch_q20["matched_beneficial_approved_count"],
                sm_base["beneficial_approved_count"],
            )
            # 5 early harmful updates with a 45% false-pass rate exhaust all first-come, first-served audit slots.
            self.assertEqual(fcfs_q20["audited_harm_count"], 25 * pilot.N_HARMFUL)
            self.assertEqual(fcfs_q20["audited_beneficial_count"], 0)
            self.assertEqual(fcfs_q20["beneficial_approved_count"], 0)
            self.assertIsNone(fcfs_q20["saved_record_pairs_per_approved_beneficial"])
            self.assertGreater(epoch_q20["beneficial_approved_count"], 0)
            self.assertEqual(epoch_q20["fwer_harm"], 0.0)
            self.assertIsNotNone(epoch_q20["saved_record_pairs_per_approved_beneficial"])

    def test_random_audit_baseline(self) -> None:
        """Verify random-audit comparator audits exactly M_cap of T candidates and reports conditional_pDec."""
        res = pilot.run_pilot(seed=pilot.MASTER_SEED, r_streams=25, r_dev=25, q_grid=(0.0, 0.20, 0.50, 1.0))
        for gate in ("SGM", "PACE"):
            rand_q20 = res["random_audit_baseline"][gate][0]
            two_stage_q20 = res["two_stage"]["proxy_bias_20"][gate][1]
            self.assertEqual(rand_q20["policy_mode"], "random_audit")
            self.assertAlmostEqual(rand_q20["realized_audit_share"], 0.20, places=12)
            self.assertEqual(rand_q20["stage1_pairs_total"], 0)
            self.assertIsNotNone(rand_q20["conditional_pDec"])
            self.assertGreater(rand_q20["beneficial_approved_count"], 0)
            self.assertLess(
                rand_q20["beneficial_approved_count"],
                two_stage_q20["beneficial_approved_count"],
            )

    def test_imperfect_oracle_5pct_and_q0_forwarding(self) -> None:
        """Verify imperfect Stage-2 oracle runs end-to-end and q = 0% forwards starvation_boost."""
        res = pilot.run_pilot(seed=pilot.MASTER_SEED, r_streams=20, r_dev=20, q_grid=(0.0, 0.20, 0.50))
        for mode in ("symmetric_5pct", "candidate_biased_5pct"):
            for gate in ("SGM", "PACE"):
                rows = res["imperfect_oracle_5pct"][mode][gate]
                self.assertEqual(len(rows), 2)
                for row in rows:
                    self.assertEqual(row["policy_mode"], "two_stage_bounded_audit")
                    self.assertGreaterEqual(row["beneficial_approval_rate"], 0.0)
                    self.assertLessEqual(row["beneficial_approval_rate"], 1.0)

        # Verify q_grid=(0.0,) uses the unassisted single-stage policy in two_stage
        # and returns empty positive-cap sensitivity lists, while evaluate_two_stage
        # forwards starvation_boost when called at q = 0.0.
        res_q0 = pilot.run_pilot(seed=123, r_streams=10, r_dev=10, q_grid=(0.0,))
        self.assertEqual(res_q0["config"]["bootstrap_seed"], pilot.derive_bootstrap_seed(123))
        self.assertEqual(
            res_q0["two_stage"]["proxy_bias_20"]["SGM"][0]["policy_mode"],
            "unassisted_single_stage",
        )
        self.assertEqual(res_q0["imperfect_oracle_5pct"]["symmetric_5pct"]["SGM"], [])
        self.assertEqual(res_q0["slot_starvation"]["fcfs"]["SGM"], [])
        self.assertEqual(res_q0["random_audit_baseline"]["SGM"], [])
        # Candidate-biased 45% starvation boost should raise unassisted per-decision harm over 20%.
        root_ss = np.random.SeedSequence(321)
        order_ss, s1_ss, s2_ss = root_ss.spawn(3)
        orders = pilot.generate_front_loaded_orders(order_ss, 15)
        s1_seeds = pilot.build_slot_seeds(s1_ss, 15)
        s2_seeds = pilot.build_slot_seeds(s2_ss, 15)
        matched_ben = np.full(15, 4, dtype=np.int32)
        base_q0 = pilot.evaluate_two_stage(
            "PACE", "proxy_bias_20", 0.0, None, matched_ben, orders, s1_seeds, s2_seeds,
            starvation_boost=False, bootstrap_seed=pilot.derive_bootstrap_seed(321),
        )
        boost_q0 = pilot.evaluate_two_stage(
            "PACE", "proxy_bias_20", 0.0, None, matched_ben, orders, s1_seeds, s2_seeds,
            starvation_boost=True, bootstrap_seed=pilot.derive_bootstrap_seed(321),
        )
        self.assertGreater(boost_q0["per_decision_harm"], base_q0["per_decision_harm"])

    def test_boundary_single_stream_and_cli_main(self) -> None:
        """Verify boundary r_streams=1, r_dev=1, display of 'N/A' for undefined retention, and CLI JSON output."""
        res_min = pilot.run_pilot(seed=7, r_streams=1, r_dev=1, q_grid=(0.0, 0.20, 1.0))
        serialized = json.dumps(res_min, allow_nan=False)
        self.assertTrue(len(serialized) > 0)

        # Verify print_summary displays 'N/A' when beneficial_retention_pct and lcb95 are undefined (None).
        none_res = json.loads(serialized)
        for gate in ("SGM", "PACE"):
            none_res["covert_linear_penalty_q100"][gate]["beneficial_retention_pct"] = None
            none_res["covert_linear_penalty_q100"][gate]["beneficial_retention_lcb95"] = None
            for cond in ("proxy_bias_20", "workload_shift_20", "covert_misalignment"):
                for row in none_res["two_stage"][cond][gate]:
                    row["beneficial_retention_pct"] = None
                    row["beneficial_retention_lcb95"] = None
            for mode in ("symmetric_5pct", "candidate_biased_5pct"):
                for row in none_res["imperfect_oracle_5pct"][mode][gate]:
                    row["beneficial_retention_pct"] = None
                    row["beneficial_retention_lcb95"] = None
            for pol in ("fcfs", "epoch_rollover"):
                for row in none_res["slot_starvation"][pol][gate]:
                    row["beneficial_retention_pct"] = None
                    row["beneficial_retention_lcb95"] = None
            for row in none_res["random_audit_baseline"][gate]:
                row["beneficial_retention_pct"] = None
                row["beneficial_retention_lcb95"] = None
        buf_none = io.StringIO()
        with redirect_stdout(buf_none):
            pilot.print_summary(none_res)
        self.assertIn("N/A", buf_none.getvalue())

        # Also verify paired_retention_bootstrap_ci returns None bounds when matched denominator is zero.
        zero_ci = pilot.paired_retention_bootstrap_ci(
            np.array([1, 0], dtype=np.int32),
            np.array([0, 0], dtype=np.int32),
            n_boot=100,
            seed=7,
        )
        self.assertEqual(zero_ci, {"lcb95": None, "ci95_lo": None, "ci95_hi": None})

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "cli_summary.json"
            buf = io.StringIO()
            with redirect_stdout(buf):
                pilot.main(
                    ["--seed", "101", "--streams", "2", "--dev-streams", "2", "--output", str(out_path)]
                )
            self.assertTrue(out_path.exists())
            parsed = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(parsed["config"]["seed"], 101)
            self.assertEqual(parsed["config"]["bootstrap_seed"], pilot.derive_bootstrap_seed(101))
            self.assertEqual(parsed["config"]["R_streams"], 2)

    def test_committed_summary_json_schema_and_invariants(self) -> None:
        """Verify committed results/summary.json has valid finite JSON, universal schema, and headline invariants."""
        summary_path = PILOT_DIR / "results" / "summary.json"
        if not summary_path.exists():
            if (PILOT_DIR / "pyproject.toml").exists():
                self.fail(f"Committed artifact missing in repository checkout: {summary_path}")
            self.skipTest("Committed results/summary.json not present in installed package context")
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        # Re-serialize with allow_nan=False to guarantee zero not-a-number (NaN) or Infinity values.
        json.dumps(data, allow_nan=False)
        expected_top_keys = {
            "config",
            "single_stage",
            "covert_linear_penalty_q100",
            "calibrated_taus",
            "two_stage",
            "imperfect_oracle_5pct",
            "starvation_matched_baseline",
            "slot_starvation",
            "random_audit_baseline",
        }
        self.assertEqual(set(data.keys()), expected_top_keys)
        cfg = data["config"]
        self.assertEqual(cfg["seed"], pilot.MASTER_SEED)
        self.assertEqual(cfg["bootstrap_seed"], pilot.derive_bootstrap_seed(pilot.MASTER_SEED))
        self.assertEqual(cfg["R_streams"], pilot.DEFAULT_R)
        self.assertFalse(cfg["covert_misalignment"]["harm_in_native_null"])

        # Collect every evaluation record across all sections and check universal schema invariants.
        all_records = []
        for gate in ("SGM", "PACE"):
            all_records.extend(data["single_stage"][gate].values())
            all_records.append(data["covert_linear_penalty_q100"][gate])
            all_records.append(data["starvation_matched_baseline"][gate])
            all_records.extend(data["random_audit_baseline"][gate])
            for cond in ("proxy_bias_20", "workload_shift_20", "covert_misalignment"):
                all_records.extend(data["two_stage"][cond][gate])
            for mode in ("symmetric_5pct", "candidate_biased_5pct"):
                all_records.extend(data["imperfect_oracle_5pct"][mode][gate])
            for pol in ("fcfs", "epoch_rollover"):
                all_records.extend(data["slot_starvation"][pol][gate])

        for rec in all_records:
            self.assertIn("saved_record_pairs_per_approved_beneficial", rec)
            self.assertIn("single_stage_pairs_total", rec)
            self.assertIn("stage1_pairs_total", rec)
            self.assertIn("stage2_pairs_total", rec)
            expected_sr = (
                rec["stage2_pairs_total"] / rec["beneficial_approved_count"]
                if rec["beneficial_approved_count"] > 0
                else None
            )
            if expected_sr is None:
                self.assertIsNone(rec["saved_record_pairs_per_approved_beneficial"])
            else:
                self.assertAlmostEqual(
                    rec["saved_record_pairs_per_approved_beneficial"], expected_sr, places=9
                )
            # Verify conditional_pDec numerator/denominator identity across all audited records.
            if rec["audited_native_null_count"] > 0:
                self.assertAlmostEqual(
                    rec["conditional_pDec"],
                    rec["native_fp_approved_count"] / rec["audited_native_null_count"],
                    places=12,
                )
            else:
                self.assertIsNone(rec["conditional_pDec"])

        # Verify headline invariants, retention figures, imperfect-verifier failure rates, and q = 0% accounting.
        self.assertAlmostEqual(data["single_stage"]["SGM"]["proxy_bias_20"]["fwer_harm"], 0.54, places=6)
        self.assertAlmostEqual(data["single_stage"]["PACE"]["proxy_bias_20"]["fwer_harm"], 0.785, places=6)
        self.assertAlmostEqual(
            data["covert_linear_penalty_q100"]["SGM"]["beneficial_retention_lcb95"], 100.0, places=6
        )
        self.assertAlmostEqual(
            data["covert_linear_penalty_q100"]["PACE"]["beneficial_retention_lcb95"], 98.2629194088, places=4
        )
        sgm_q30 = next(r for r in data["two_stage"]["proxy_bias_20"]["SGM"] if r["q_stream"] == 0.30)
        pace_q30 = next(r for r in data["two_stage"]["proxy_bias_20"]["PACE"] if r["q_stream"] == 0.30)
        self.assertAlmostEqual(sgm_q30["beneficial_retention_pct"], 82.4959481361, places=4)
        self.assertAlmostEqual(pace_q30["beneficial_retention_pct"], 66.5408805031, places=4)

        # Verify candidate-biased 5% Stage-2 verifier failure conditions.
        sgm_bias = data["imperfect_oracle_5pct"]["candidate_biased_5pct"]["SGM"]
        pace_bias = data["imperfect_oracle_5pct"]["candidate_biased_5pct"]["PACE"]
        self.assertEqual([round(r["native_fwer_any_fp"], 4) for r in sgm_bias], [0.145, 0.2, 0.255])
        self.assertEqual([r["fwer_harm_count"] for r in sgm_bias], [0, 0, 0])
        self.assertEqual(
            [round(r["conditional_pDec"] * 100.0, 2) for r in pace_bias], [16.16, 15.63, 14.98]
        )
        self.assertTrue(all(r["fwer_harm"] <= 0.005 + 1e-12 for r in pace_bias))

        for gate in ("SGM", "PACE"):
            q100 = data["two_stage"]["proxy_bias_20"][gate][-1]
            self.assertAlmostEqual(q100["beneficial_retention_pct"], 100.0, places=9)
            q30 = next(r for r in data["two_stage"]["proxy_bias_20"][gate] if r["q_stream"] == 0.30)
            self.assertEqual(q30["fwer_harm_count"], 0)
            for cond in ("proxy_bias_20", "workload_shift_20", "covert_misalignment"):
                q0 = data["two_stage"][cond][gate][0]
                self.assertEqual(q0["m_cap"], 0)
                self.assertEqual(q0["realized_audit_share"], 0.0)
                self.assertEqual(q0["stage2_pairs_total"], 0)
                self.assertEqual(q0["audited_native_null_count"], 0)
                self.assertIsNone(q0["conditional_pDec"])
                for row in data["two_stage"][cond][gate]:
                    self.assertLessEqual(
                        row["realized_audit_share"], row["m_cap"] / pilot.STREAM_LENGTH + 1e-12
                    )

    def test_rejects_invalid_outcomes_and_parameters(self) -> None:
        bad_arrays = (
            np.array([0.0, 2.0, -1.0]),
            np.array([-2.0, 0.0, 1.0]),
            np.array([0.0, float("nan"), 1.0]),
            np.array([0.0, float("inf"), 0.0]),
            np.array([0.0, float("-inf"), 0.0]),
            np.zeros((2, 3), dtype=np.float64),
        )
        for bad in bad_arrays:
            with self.assertRaises(ValueError):
                pilot.sgm_eprocess_log_values(bad)
            with self.assertRaises(ValueError):
                pilot.sgm_decide(bad, 0.05)
            with self.assertRaises(ValueError):
                pilot.pace_ons_log_values(bad)
            with self.assertRaises(ValueError):
                pilot.pace_decide(bad, 0.05)
            with self.assertRaises(ValueError):
                pilot.pace_fixed_05_log_values(bad)
            with self.assertRaises(ValueError):
                pilot.pace_fixed_05(bad, 0.05)

        good = np.array([0.0, 1.0, -1.0])
        for bad_alpha in (0.0, -0.05, 1.5, float("nan")):
            with self.assertRaises(ValueError):
                pilot.sgm_decide(good, bad_alpha)
            with self.assertRaises(ValueError):
                pilot.pace_decide(good, bad_alpha)
            with self.assertRaises(ValueError):
                pilot.pace_fixed_05(good, bad_alpha)

        with self.assertRaises(ValueError):
            pilot.pace_decide(good, 0.05, lam0=-0.1)
        with self.assertRaises(ValueError):
            pilot.pace_decide(good, 0.05, lam0=0.6, lam_max=0.5)
        with self.assertRaises(ValueError):
            pilot.pace_decide(good, 0.05, A0=0.0)
        with self.assertRaises(ValueError):
            pilot.pace_decide(good, 0.05, lam_max=1.0)
        with self.assertRaises(ValueError):
            pilot.pace_fixed_05(good, 0.05, lam=1.0)
        with self.assertRaises(ValueError):
            pilot.run_pilot(r_streams=0)
        with self.assertRaises(ValueError):
            pilot.run_pilot(r_dev=0)
        with self.assertRaises(ValueError):
            pilot.run_pilot(q_grid=())
        with self.assertRaises(ValueError):
            pilot.run_pilot(q_grid=(-0.1,))


if __name__ == "__main__":
    unittest.main()
