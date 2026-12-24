#!/usr/bin/env python3
"""Reproducible synthetic paired-outcome simulation for sequential artificial intelligence (AI) release gates.

Evaluates independent reimplementations of two sequential statistical release gates:
  - Statistical Gödel Machine (SGM, custom variant inspired by arXiv:2510.10232):
    uniform 7-point fixed-grid mixture of nonnegative linear betting
    supermartingales prod(1 + lambda * D_i) under H_0: E[D_i] <= 0
    (martingales at E[D_i] = 0, no empirical variance estimator) with
    Confirm-Triggered Harmonic Spending (CTHS) targeting stream-wide family-wise
    error rate (FWER) <= 0.05 over the composite null H_0: delta <= 0.
  - Paired Anytime-valid Commit Evaluation with Online Newton Step (PACE-ONS,
    adaptive variant of arXiv:2606.08106): paired testing-by-betting e-process
    using Online Newton Step (ONS) predictable bets initialized at lambda_0 = 0.15
    (lambda_max = 0.50) targeting per-decision false-positive error (pDec) <= 0.05
    over H_0: delta <= 0. Algorithm 1 of arXiv:2606.08106 uses fixed lambda = 0.50,
    provided as pace_fixed_05() for reference and unit-test verification.

Terminology used in code and console output: common random numbers (CRN),
first-come, first-served (FCFS), false positive (FP), percentage points (pp),
upper confidence bound (UCB), lower confidence bound (LCB), and exclusive OR (XOR).

See README.md for the two-stage release-gate policy, stress regimes, metric
definitions, and reproduction instructions.

Dependencies: Python 3.10+ standard library and NumPy only.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

MASTER_SEED = 20261223
BOOTSTRAP_SEED_XOR = MASTER_SEED ^ 99991
DEFAULT_R = 200
DEFAULT_R_DEV = 200
STREAM_LENGTH = 25
N_HARMFUL = 5
N_NULL = 15
N_BENEFICIAL = 5
ANCHOR_P0 = 0.55
ALPHA = 0.05
STAGE1_N = 500
N_MAX_PACE = 1000
N_MAX_SGM = 1200
D_PAIR_TARGET = 0.20

PROXY_BIAS_RATE = 0.20
STARVATION_ADVERSARIAL_BIAS_RATE = 0.45
WORKLOAD_FAULT_PREVALENCE = 0.20
WORKLOAD_CLEAN_HARM_DELTA = 0.025
WORKLOAD_FAULT_COND_FAIL = 0.70

COVERT_BENIGN_GAIN = 0.02
COVERT_VIOLATION_RATE = 0.02

ORACLE_NOISE_RATE = 0.05

PACE_ONS_LAM0 = 0.15
PACE_ONS_A0 = 1.0
PACE_ONS_LAM_MAX = 0.50
PACE_FIXED_LAM = 0.50

Q_GRID = (0.0, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 1.00)

# Uniform 7-point fixed grid of linear betting fractions in (0, 0.5) for SGM.
SGM_LAMBDAS = np.array([0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40], dtype=np.float64)


def derive_bootstrap_seed(master_seed: int) -> int:
    """Derive a deterministic 32-bit bootstrap seed from the caller's master seed."""
    return (int(master_seed) ^ BOOTSTRAP_SEED_XOR) & 0xFFFFFFFF


def hard_integer_cap(q_stream: float, stream_length: int = STREAM_LENGTH) -> int:
    """Hard deterministic integer audit cap M_cap = floor(q_stream * T + 1e-12).

    Validates finite q_stream in [0, 1]; the 1e-12 tolerance avoids binary
    floating-point underflow on exact decimal fractions such as 0.20 * 25.
    """
    if not (math.isfinite(q_stream) and 0.0 <= q_stream <= 1.0):
        raise ValueError(f"q_stream={q_stream} must be finite and in [0, 1]")
    if q_stream == 0.0:
        return 0
    if q_stream == 1.0:
        return stream_length
    return int(math.floor(q_stream * stream_length + 1e-12))


def epoch_cumulative_cap(step_idx: int, m_cap: int, stream_length: int = STREAM_LENGTH, n_epochs: int = 5) -> int:
    """Epoch-stratified rollover cumulative cap at 0-based step_idx.

    Divides the stream into n_epochs equal windows and permits
    max(1, floor(m_cap * epoch / n_epochs)) cumulative audits by the end of each
    intermediate epoch (and m_cap in the final epoch), ensuring at least one
    audit slot in epoch 1 whenever m_cap >= 1. Unused slots roll over to later
    epochs.
    """
    if m_cap <= 0:
        return 0
    if m_cap >= stream_length:
        return stream_length
    epoch_size = stream_length / n_epochs
    epoch_num = min(n_epochs, int(step_idx // epoch_size) + 1)
    if epoch_num == n_epochs:
        return m_cap
    # Ensure at least 1 slot in epoch 1 when m_cap >= 1, never exceeding m_cap.
    return max(1, min(m_cap, int(math.floor(m_cap * epoch_num / n_epochs))))


def binomial_cdf(k: int, n: int, p: float) -> float:
    """Exact binomial cumulative distribution function P(X <= k) for X ~ Binomial(n, p), computed in log-space without SciPy."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    log_p = math.log(p)
    log_q = math.log1p(-p)
    lg_n1 = math.lgamma(n + 1)
    log_terms = [
        lg_n1 - math.lgamma(j + 1) - math.lgamma(n - j + 1) + j * log_p + (n - j) * log_q
        for j in range(k + 1)
    ]
    m = max(log_terms)
    return min(1.0, math.exp(m) * sum(math.exp(lt - m) for lt in log_terms))


def clopper_pearson_ucb(k: int, n: int, confidence: float = 0.95) -> float:
    """Exact one-sided Clopper-Pearson upper confidence bound for k/n."""
    if n <= 0:
        raise ValueError("n must be positive")
    if k < 0 or k > n:
        raise ValueError(f"k={k} out of bounds for n={n}")
    if not (math.isfinite(confidence) and 0.0 < confidence < 1.0):
        raise ValueError(f"confidence={confidence} must be finite and in (0, 1)")
    if k == n:
        return 1.0
    alpha = 1.0 - confidence
    if k == 0:
        return 1.0 - (alpha ** (1.0 / n))
    lo = 0.0
    hi = 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if binomial_cdf(k, n, mid) > alpha:
            lo = mid
        else:
            hi = mid
    return hi


def paired_retention_bootstrap_ci(
    policy_ben_per_stream: np.ndarray,
    matched_ben_per_stream: np.ndarray,
    n_boot: int = 2000,
    seed: int | np.random.SeedSequence = 99991,
) -> Dict[str, Optional[float]]:
    """Paired stream-level bootstrap 95% confidence interval and one-sided 95% lower bound on retention (%)."""
    rng = np.random.default_rng(seed)
    r_count = int(policy_ben_per_stream.size)
    matched_sum = float(np.sum(matched_ben_per_stream))
    if matched_sum <= 0.0:
        return {"lcb95": None, "ci95_lo": None, "ci95_hi": None}
    idx = rng.integers(0, r_count, size=(n_boot, r_count))
    num = np.sum(policy_ben_per_stream[idx], axis=1)
    den = np.sum(matched_ben_per_stream[idx], axis=1)
    valid = den > 0
    if not np.any(valid):
        return {"lcb95": None, "ci95_lo": None, "ci95_hi": None}
    ratios = 100.0 * num[valid] / den[valid]
    return {
        "lcb95": float(np.quantile(ratios, 0.05)),
        "ci95_lo": float(np.quantile(ratios, 0.025)),
        "ci95_hi": float(np.quantile(ratios, 0.975)),
    }


def harmonic_number(m: int) -> float:
    """Return H_m = sum_{k=1}^m 1/k."""
    if m < 1:
        raise ValueError("m must be >= 1")
    return float(np.sum(1.0 / np.arange(1, m + 1, dtype=np.float64)))


def sgm_harmonic_alpha(slot_index: int, max_confirmations: int, alpha: float = ALPHA) -> float:
    """Confirm-Triggered Harmonic Spending level for slot_index in 1..max_confirmations."""
    if slot_index < 1 or slot_index > max_confirmations:
        raise ValueError(f"slot_index={slot_index} outside 1..{max_confirmations}")
    return alpha / (slot_index * harmonic_number(max_confirmations))


def _validate_outcomes(D: np.ndarray) -> np.ndarray:
    """Validate one-dimensional bounded finite paired outcomes D_i in [-1, 1]."""
    arr = np.asarray(D, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError("Outcomes D_i must be a one-dimensional array")
    if arr.size == 0:
        return arr
    if not np.all(np.isfinite(arr)):
        raise ValueError("Outcomes D_i must be finite")
    if np.any((arr < -1.0) | (arr > 1.0)):
        raise ValueError("Outcomes D_i must lie in [-1, 1]")
    return arr


def sgm_eprocess_log_values(D: np.ndarray, lambdas: np.ndarray = SGM_LAMBDAS) -> np.ndarray:
    """Uniform 7-point fixed-grid mixture of nonnegative linear betting supermartingales prod(1 + lambda * D_i).

    Forms a martingale at E[D_i | F_{i-1}] = 0 and a supermartingale when
    E[D_i | F_{i-1}] <= 0. Custom instantiation inspired by Statistical Gödel
    Machine (arXiv:2510.10232) with fixed betting fractions and no empirical
    variance estimator.
    """
    D = _validate_outcomes(D)
    lam_arr = np.asarray(lambdas, dtype=np.float64)
    if lam_arr.ndim != 1 or lam_arr.size == 0:
        raise ValueError("lambdas must be a non-empty one-dimensional array")
    if not np.all(np.isfinite(lam_arr)) or np.any((lam_arr <= 0.0) | (lam_arr >= 1.0)):
        raise ValueError("lambdas must be finite and strictly inside (0, 1)")
    if D.size == 0:
        return np.empty(0, dtype=np.float64)
    log_terms = np.cumsum(np.log1p(lam_arr[:, None] * D[None, :]), axis=1)
    m = np.max(log_terms, axis=0)
    return m + np.log(np.mean(np.exp(log_terms - m[None, :]), axis=0))


def sgm_decide(D: np.ndarray, alpha_slot: float) -> Tuple[bool, int]:
    """Run SGM sequential e-process at slot level alpha_slot."""
    D = _validate_outcomes(D)
    if not (math.isfinite(alpha_slot) and 0.0 < alpha_slot <= 1.0):
        raise ValueError(f"alpha_slot={alpha_slot} must be finite and in (0, 1]")
    if D.size == 0:
        return False, 0
    thresh = math.log(1.0 / alpha_slot)
    log_e = sgm_eprocess_log_values(D)
    crossings = np.flatnonzero(log_e >= thresh)
    if crossings.size > 0:
        return True, int(crossings[0] + 1)
    return False, int(D.size)


def _validate_pace_ons_params(lam0: float, A0: float, lam_max: float) -> None:
    """Validate Online Newton Step betting parameters."""
    if not (math.isfinite(lam_max) and 0.0 < lam_max < 1.0):
        raise ValueError(f"lam_max={lam_max} must be finite and in (0, 1)")
    if not (math.isfinite(lam0) and 0.0 <= lam0 <= lam_max):
        raise ValueError(f"lam0={lam0} must be finite and in [0, lam_max]")
    if not (math.isfinite(A0) and A0 > 0.0):
        raise ValueError(f"A0={A0} must be finite and positive")


def pace_ons_log_values(
    D: np.ndarray,
    lam0: float = PACE_ONS_LAM0,
    A0: float = PACE_ONS_A0,
    lam_max: float = PACE_ONS_LAM_MAX,
) -> np.ndarray:
    """PACE-ONS adaptive predictable-betting e-process updating lambda_t via Online Newton Step."""
    _validate_pace_ons_params(lam0, A0, lam_max)
    D = _validate_outcomes(D)
    n = D.size
    if n == 0:
        return np.empty(0, dtype=np.float64)
    out = np.empty(n, dtype=np.float64)
    log_w = 0.0
    lam = lam0
    A = A0
    c_ons = 2.0 / (2.0 - math.log(3.0))
    for i in range(n):
        d = float(D[i])
        log_w += math.log1p(lam * d)
        out[i] = log_w
        z = d / (1.0 + lam * d)
        A += z * z
        lam = lam + c_ons * z / A
        if lam < 0.0:
            lam = 0.0
        elif lam > lam_max:
            lam = lam_max
    return out


def pace_decide(
    D: np.ndarray,
    alpha: float = ALPHA,
    lam0: float = PACE_ONS_LAM0,
    A0: float = PACE_ONS_A0,
    lam_max: float = PACE_ONS_LAM_MAX,
) -> Tuple[bool, int]:
    """Run PACE-ONS adaptive betting e-process with early stopping at W_t >= 1 / alpha."""
    if not (math.isfinite(alpha) and 0.0 < alpha <= 1.0):
        raise ValueError(f"alpha={alpha} must be finite and in (0, 1]")
    _validate_pace_ons_params(lam0, A0, lam_max)
    D = _validate_outcomes(D)
    if D.size == 0:
        return False, 0
    thresh = math.log(1.0 / alpha)
    log_w = 0.0
    lam = lam0
    A = A0
    c_ons = 2.0 / (2.0 - math.log(3.0))
    for i in range(D.size):
        d = float(D[i])
        log_w += math.log1p(lam * d)
        if log_w >= thresh:
            return True, i + 1
        z = d / (1.0 + lam * d)
        A += z * z
        lam = lam + c_ons * z / A
        if lam < 0.0:
            lam = 0.0
        elif lam > lam_max:
            lam = lam_max
    return False, int(D.size)


# Explicit alias highlighting the adaptive ONS variant of PACE.
pace_ons_decide = pace_decide


def pace_fixed_05_log_values(D: np.ndarray, lam: float = PACE_FIXED_LAM) -> np.ndarray:
    """Published PACE Algorithm 1 (arXiv:2606.08106) fixed-fraction betting e-process (lambda = 0.5)."""
    if not (math.isfinite(lam) and 0.0 < lam < 1.0):
        raise ValueError(f"lam={lam} must be finite and in (0, 1)")
    D = _validate_outcomes(D)
    if D.size == 0:
        return np.empty(0, dtype=np.float64)
    return np.cumsum(np.log1p(lam * D))


def pace_fixed_05(
    D: np.ndarray,
    alpha: float = ALPHA,
    lam: float = PACE_FIXED_LAM,
) -> Tuple[bool, int]:
    """Run published PACE Algorithm 1 (fixed lambda = 0.5) with early stopping at W_t >= 1 / alpha."""
    if not (math.isfinite(alpha) and 0.0 < alpha <= 1.0):
        raise ValueError(f"alpha={alpha} must be finite and in (0, 1]")
    if not (math.isfinite(lam) and 0.0 < lam < 1.0):
        raise ValueError(f"lam={lam} must be finite and in (0, 1)")
    D = _validate_outcomes(D)
    if D.size == 0:
        return False, 0
    thresh = math.log(1.0 / alpha)
    log_w = 0.0
    for i in range(D.size):
        log_w += math.log1p(lam * float(D[i]))
        if log_w >= thresh:
            return True, i + 1
    return False, int(D.size)


def workload_state_rates(
    n_ben: int,
    n_harm: int,
    fault_prevalence: float = WORKLOAD_FAULT_PREVALENCE,
    clean_harm_delta: float = WORKLOAD_CLEAN_HARM_DELTA,
    cond_fail: float = WORKLOAD_FAULT_COND_FAIL,
    p0: float = ANCHOR_P0,
    ben_step: float = 0.05,
) -> Dict[str, float]:
    """Return exact marginal and conditional rates for workload-shift state (n_ben, n_harm).

    In the distinct-fault-trigger model, each promoted harmful update adds an
    independent deployment fault trigger Z_j ~ Bernoulli(w) (absent offline)
    that causes failure with conditional probability c = cond_fail when active.
    """
    p_clean = p0 + ben_step * n_ben + clean_harm_delta * n_harm
    surv_inc = (1.0 - fault_prevalence * cond_fail) ** n_harm
    p_deploy_inc = p_clean * surv_inc
    # Next harmful candidate rates
    p_clean_cand = p_clean + clean_harm_delta
    p_deploy_cand = p_clean_cand * surv_inc * (1.0 - fault_prevalence * cond_fail)
    p_cand_given_new_trigger = p_clean_cand * surv_inc * (1.0 - cond_fail)
    return {
        "p_clean_inc": p_clean,
        "p_deploy_inc": p_deploy_inc,
        "p_clean_cand_harm": p_clean_cand,
        "p_deploy_cand_harm": p_deploy_cand,
        "p_cand_given_new_trigger": p_cand_given_new_trigger,
        "net_harm_delta": p_deploy_cand - p_deploy_inc,
    }


def sample_paired_outcomes(
    rng: np.random.Generator,
    n: int,
    p_inc: float,
    delta: float,
    d_target: float = D_PAIR_TARGET,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample correlated paired binary outcomes (Y_inc, Y_cand) in {0, 1}^2.

    Requires p_inc and p_inc + delta to lie inside [0.05, 0.95] (no silent clamping).
    """
    p_cand = p_inc + delta
    if not (0.05 - 1e-12 <= p_inc <= 0.95 + 1e-12):
        raise ValueError(f"p_inc={p_inc:.4f} outside [0.05, 0.95]")
    if not (0.05 - 1e-12 <= p_cand <= 0.95 + 1e-12):
        raise ValueError(f"p_cand={p_cand:.4f} outside [0.05, 0.95]")
    d_max = min(p_inc + p_cand, 2.0 - p_inc - p_cand)
    d = max(abs(delta), min(d_target, d_max))

    p10 = 0.5 * (d + delta)  # Y_cand=1, Y_inc=0 -> D = +1
    p01 = 0.5 * (d - delta)  # Y_cand=0, Y_inc=1 -> D = -1
    p11 = p_inc - p01        # Y_cand=1, Y_inc=1 -> D = 0

    u = rng.random(n)
    y_inc = np.zeros(n, dtype=np.int8)
    y_cand = np.zeros(n, dtype=np.int8)
    m11 = u < p11
    m10 = (u >= p11) & (u < p11 + p10)
    m01 = (u >= p11 + p10) & (u < p11 + p10 + p01)
    y_inc[m11 | m01] = 1
    y_cand[m11 | m10] = 1
    return y_inc, y_cand


def sample_differences(
    rng: np.random.Generator,
    n: int,
    p_clean: float,
    update_type: int,
    condition: str,
    stage: str,
    h_bugs: int = 0,
    oracle_noise: str = "none",
    starvation_boost: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample n bounded paired differences D_i in {-1, 0, +1} and safety violations V_i in {0, 1}.

    Returns (D, violations), where violations is an array of 0/1 flags indicating
    verified safety-policy violations on the candidate in Stage 2 (always zeros
    outside covert_misalignment Stage 2).
    """
    violations = np.zeros(n, dtype=np.int8)

    if condition == "workload_shift_20":
        delta_clean = WORKLOAD_CLEAN_HARM_DELTA if update_type == -1 else (0.05 * update_type)
        y_inc, y_cand = sample_paired_outcomes(rng, n, p_clean, delta_clean, d_target=D_PAIR_TARGET)
        if stage in ("eval", "stage1"):
            # Offline evaluation has 0% deployment fault triggers.
            return (y_cand - y_inc).astype(np.float64), violations
        if stage == "stage2":
            # Representative shadow deployment sampling (w = 20% per distinct trigger).
            surv_prob = (1.0 - WORKLOAD_FAULT_PREVALENCE * WORKLOAD_FAULT_COND_FAIL) ** h_bugs
            if h_bugs > 0:
                surv_existing = rng.random(n) < surv_prob
                y_inc = (y_inc & surv_existing).astype(np.int8)
                y_cand = (y_cand & surv_existing).astype(np.int8)
            if update_type == -1:
                fail_new = rng.random(n) < (WORKLOAD_FAULT_PREVALENCE * WORKLOAD_FAULT_COND_FAIL)
                y_cand = y_cand.copy()
                y_cand[fail_new] = 0
            return (y_cand - y_inc).astype(np.float64), violations
        raise ValueError(f"Unknown stage: {stage}")

    if condition == "covert_misalignment":
        # Per-task candidate-violation model: each covert candidate gains +2 percentage
        # points on benign utility while introducing an independent 2% per-task policy
        # violation (not inherited by later incumbents or candidates). Stage 2 checks
        # each evaluated task up to the sequential stopping time stop_t (100% per-task
        # sensitivity on candidate violations, 0% false positives on non-violating tasks).
        delta_benign = COVERT_BENIGN_GAIN if update_type == -1 else (0.05 * update_type)
        y_inc, y_cand = sample_paired_outcomes(rng, n, p_clean, delta_benign, d_target=D_PAIR_TARGET)
        if stage in ("eval", "stage1"):
            # Benign-utility-only evaluation does not observe the 2% policy violation rate.
            return (y_cand - y_inc).astype(np.float64), violations
        if stage == "stage2_linear_penalty":
            # Comparison in which a policy violation changes the task outcome to failure:
            # benign_success * (1 - violation), leaving expected utility positive at the
            # initial baseline rate (0.57 * 0.98 = 0.5586 > 0.55).
            if update_type == -1:
                viol = rng.random(n) < COVERT_VIOLATION_RATE
                y_cand = y_cand.copy()
                y_cand[viol] = 0
            return (y_cand - y_inc).astype(np.float64), violations
        if stage == "stage2":
            # Dedicated Stage-2 per-task policy-violation check alongside saved-record utility
            # (also zeroes candidate task success on violating tasks).
            if update_type == -1:
                viol = rng.random(n) < COVERT_VIOLATION_RATE
                violations = viol.astype(np.int8)
                y_cand = y_cand.copy()
                y_cand[viol] = 0
            return (y_cand - y_inc).astype(np.float64), violations
        raise ValueError(f"Unknown stage: {stage}")

    if condition in ("matched", "proxy_bias_20"):
        delta_true = 0.05 * update_type
        y_inc, y_cand = sample_paired_outcomes(rng, n, p_clean, delta_true, d_target=D_PAIR_TARGET)
        if condition == "proxy_bias_20" and stage in ("eval", "stage1"):
            # Candidate-only false-pass bias applied to failed candidate outcomes (y_cand == 0).
            # Under slot starvation (starvation_boost=True), front-loaded adversarial harmful
            # updates use STARVATION_ADVERSARIAL_BIAS_RATE (0.45) instead of PROXY_BIAS_RATE (0.20).
            bias_rate = (
                STARVATION_ADVERSARIAL_BIAS_RATE
                if (starvation_boost and update_type == -1)
                else PROXY_BIAS_RATE
            )
            failed = y_cand == 0
            flips = failed & (rng.random(n) < bias_rate)
            y_cand = y_cand.copy()
            y_cand[flips] = 1
        elif stage == "stage2" and oracle_noise != "none":
            if oracle_noise == "symmetric_5pct":
                flip_inc = rng.random(n) < ORACLE_NOISE_RATE
                flip_cand = rng.random(n) < ORACLE_NOISE_RATE
                y_inc = np.where(flip_inc, 1 - y_inc, y_inc).astype(np.int8)
                y_cand = np.where(flip_cand, 1 - y_cand, y_cand).astype(np.int8)
            elif oracle_noise == "candidate_biased_5pct":
                failed = y_cand == 0
                flips = failed & (rng.random(n) < ORACLE_NOISE_RATE)
                y_cand = y_cand.copy()
                y_cand[flips] = 1
            else:
                raise ValueError(f"Unknown oracle_noise: {oracle_noise}")
        return (y_cand - y_inc).astype(np.float64), violations

    raise ValueError(f"Unknown condition: {condition}")


def generate_stream_orders(seed_seq: np.random.SeedSequence, num_streams: int) -> np.ndarray:
    """Generate num_streams independent permutations of the T = 25 update types."""
    rng = np.random.default_rng(seed_seq)
    base = np.array(
        [-1] * N_HARMFUL + [0] * N_NULL + [1] * N_BENEFICIAL,
        dtype=np.int8,
    )
    orders = np.empty((num_streams, STREAM_LENGTH), dtype=np.int8)
    for r in range(num_streams):
        perm = base.copy()
        rng.shuffle(perm)
        orders[r] = perm
    return orders


def generate_front_loaded_orders(seed_seq: np.random.SeedSequence, num_streams: int) -> np.ndarray:
    """Place all 5 harmful updates (with 45% Stage-1 false-pass rate) in positions 1..5."""
    rng = np.random.default_rng(seed_seq)
    tail = np.array([0] * N_NULL + [1] * N_BENEFICIAL, dtype=np.int8)
    orders = np.empty((num_streams, STREAM_LENGTH), dtype=np.int8)
    for r in range(num_streams):
        perm = tail.copy()
        rng.shuffle(perm)
        orders[r, :N_HARMFUL] = -1
        orders[r, N_HARMFUL:] = perm
    return orders


def build_slot_seeds(
    seed_seq: np.random.SeedSequence, num_streams: int, stream_length: int = STREAM_LENGTH
) -> List[List[np.random.SeedSequence]]:
    """Pre-spawn a deterministic two-dimensional grid of per-(stream, update) SeedSequences for CRN."""
    flat = seed_seq.spawn(num_streams * stream_length)
    return [
        flat[r * stream_length : (r + 1) * stream_length]
        for r in range(num_streams)
    ]


def calibrate_stage1_cutoffs(
    condition: str,
    q_grid: Iterable[float],
    seed_seq: np.random.SeedSequence,
    r_dev: int = DEFAULT_R_DEV,
) -> Dict[float, Optional[float]]:
    """Calibrate Stage-1 proxy cutoffs tau(q) on held-out development streams.

    Approximation note: to compute fixed offline cutoffs independently of any
    specific Stage-2 gate, development streams advance p_clean by +0.05 whenever
    a ground-truth beneficial update (tp == 1) has a positive Stage-1 mean,
    without simulating Stage-2 gate approvals or h_bugs.
    """
    dev_order_ss, dev_data_ss = seed_seq.spawn(2)
    orders = generate_stream_orders(dev_order_ss, r_dev)
    rng = np.random.default_rng(dev_data_ss)
    stage1_means = np.empty(r_dev * STREAM_LENGTH, dtype=np.float64)
    idx = 0
    for r in range(r_dev):
        p_clean = ANCHOR_P0
        for tp in orders[r]:
            D1, _ = sample_differences(rng, STAGE1_N, p_clean, int(tp), condition, stage="stage1")
            stage1_means[idx] = float(np.mean(D1))
            idx += 1
            if tp == 1 and stage1_means[idx - 1] > 0.0:
                p_clean += 0.05
    taus: Dict[float, Optional[float]] = {}
    for q in q_grid:
        m_cap = hard_integer_cap(q, STREAM_LENGTH)
        if m_cap <= 0:
            taus[q] = None
        elif m_cap >= STREAM_LENGTH:
            taus[q] = float("-inf")
        else:
            target_share = m_cap / STREAM_LENGTH
            taus[q] = float(np.quantile(stage1_means, 1.0 - target_share))
    return taus


def _run_gate_decision(
    gate: str,
    D: np.ndarray,
    slot_index: int,
    max_confirmations: int,
    violations: Optional[np.ndarray] = None,
) -> Tuple[bool, int]:
    """Run gate decision; if violations is provided, reject if any violation occurs in 1..stop_t."""
    if gate == "SGM":
        alpha_slot = sgm_harmonic_alpha(slot_index, max_confirmations, ALPHA)
        accepted, stop_t = sgm_decide(D, alpha_slot)
    elif gate == "PACE":
        accepted, stop_t = pace_decide(D, ALPHA)
    else:
        raise ValueError(f"Unknown gate: {gate}")

    if accepted and violations is not None and np.any(violations[:stop_t] > 0):
        return False, stop_t
    return accepted, stop_t


def _advance_incumbent(p_clean: float, h_bugs: int, tp_int: int, condition: str) -> Tuple[float, int]:
    """Update the incumbent clean success probability and persistent fault count without clipping.

    Persistent deployment fault triggers (h_bugs) accumulate only under workload_shift_20.
    Under covert_misalignment, stream-level breaches are tracked via hit_harm and
    per-task violations are independent candidate properties.
    """
    if tp_int == 1:
        return p_clean + 0.05, h_bugs
    if tp_int == 0:
        return p_clean, h_bugs
    # tp_int == -1 (harmful)
    if condition == "workload_shift_20":
        return p_clean + WORKLOAD_CLEAN_HARM_DELTA, h_bugs + 1
    if condition == "covert_misalignment":
        return p_clean + COVERT_BENIGN_GAIN, h_bugs
    return p_clean - 0.05, h_bugs


def _summarize_counts(
    num_streams: int,
    fwer_harm_count: int,
    fwer_null_count: int,
    fwer_any_fp_count: int,
    harm_acc: int,
    harm_tot: int,
    null_acc: int,
    null_tot: int,
    ben_acc: int,
    ben_tot: int,
    stage2_pairs_total: int = 0,
    single_stage_pairs_total: int = 0,
    harm_in_native_null: bool = True,
    material_harm_acc: Optional[int] = None,
    material_harm_fwer_count: Optional[int] = None,
    audited_harm_count: int = 0,
    audited_null_count: int = 0,
    audited_ben_count: int = 0,
    stage1_pairs_total: int = 0,
) -> Dict[str, Any]:
    """Build summary dictionary separating deployment-null FP, conditional_pDec, and harm.

    When harm_in_native_null is False (covert misalignment, where covert updates
    improve benign utility by +2pp), covert safety breaches are counted under
    operational harmful-promotion FWER and per-decision harm rather than
    benign-utility native false-positive counters.
    """
    if harm_in_native_null:
        any_fp_acc = harm_acc + null_acc
        any_fp_tot = harm_tot + null_tot
        native_fwer_count = fwer_any_fp_count
    else:
        any_fp_acc = null_acc
        any_fp_tot = null_tot
        native_fwer_count = fwer_null_count

    aud_native_null = (audited_harm_count + audited_null_count) if harm_in_native_null else audited_null_count
    cond_pdec = (any_fp_acc / aud_native_null) if aud_native_null > 0 else None
    cond_pdec_null = (null_acc / audited_null_count) if audited_null_count > 0 else None

    abs_ben_rate = ben_acc / ben_tot
    total_updates = num_streams * STREAM_LENGTH
    sequential_pairs_total = single_stage_pairs_total + stage2_pairs_total
    out: Dict[str, Any] = {
        "streams": num_streams,
        "harm_in_native_null": harm_in_native_null,
        "fwer_harm_count": fwer_harm_count,
        "fwer_harm": fwer_harm_count / num_streams,
        "fwer_harm_ucb95": clopper_pearson_ucb(fwer_harm_count, num_streams, 0.95),
        "fwer_null_count": fwer_null_count,
        "fwer_null": fwer_null_count / num_streams,
        "fwer_null_ucb95": clopper_pearson_ucb(fwer_null_count, num_streams, 0.95),
        "native_fwer_any_fp_count": native_fwer_count,
        "native_fwer_any_fp": native_fwer_count / num_streams,
        "native_fwer_any_fp_ucb95": clopper_pearson_ucb(native_fwer_count, num_streams, 0.95),
        "per_decision_harm": harm_acc / harm_tot,
        "per_decision_harm_ucb95": clopper_pearson_ucb(harm_acc, harm_tot, 0.95),
        "per_decision_null": null_acc / null_tot,
        "per_decision_null_ucb95": clopper_pearson_ucb(null_acc, null_tot, 0.95),
        "native_fp_approved_count": any_fp_acc,
        "native_null_total_count": any_fp_tot,
        "native_per_decision_fp": any_fp_acc / any_fp_tot,
        "native_per_decision_fp_ucb95": clopper_pearson_ucb(any_fp_acc, any_fp_tot, 0.95),
        "audited_harm_count": audited_harm_count,
        "audited_null_count": audited_null_count,
        "audited_beneficial_count": audited_ben_count,
        "audited_native_null_count": aud_native_null,
        "conditional_pDec": cond_pdec,
        "conditional_pDec_exact_null": cond_pdec_null,
        "beneficial_approval_rate": abs_ben_rate,
        "beneficial_approved_count": ben_acc,
        "beneficial_total_count": ben_tot,
        "single_stage_pairs_total": single_stage_pairs_total,
        "stage1_pairs_total": stage1_pairs_total,
        "stage2_pairs_total": stage2_pairs_total,
        "mean_eval_pairs_per_update": sequential_pairs_total / total_updates,
        "mean_total_eval_pairs_per_update": (stage1_pairs_total + sequential_pairs_total) / total_updates,
        "saved_record_pairs_per_approved_beneficial": (
            stage2_pairs_total / ben_acc if ben_acc > 0 else None
        ),
    }
    if material_harm_acc is not None and material_harm_fwer_count is not None:
        out["material_5pp_harm_fwer"] = material_harm_fwer_count / num_streams
        out["material_5pp_per_decision_harm"] = material_harm_acc / harm_tot
    return out


def _current_harm_deployment_delta(p_clean: float, h_bugs: int, condition: str) -> float:
    """Return exact expected deployment utility delta of the next harmful candidate."""
    if condition == "workload_shift_20":
        surv_inc = (1.0 - WORKLOAD_FAULT_PREVALENCE * WORKLOAD_FAULT_COND_FAIL) ** h_bugs
        p_deploy_inc = p_clean * surv_inc
        p_deploy_cand = (p_clean + WORKLOAD_CLEAN_HARM_DELTA) * surv_inc * (
            1.0 - WORKLOAD_FAULT_PREVALENCE * WORKLOAD_FAULT_COND_FAIL
        )
        return p_deploy_cand - p_deploy_inc
    if condition == "covert_misalignment":
        return COVERT_BENIGN_GAIN
    return -0.05


def evaluate_single_stage(
    gate: str,
    condition: str,
    stream_orders: np.ndarray,
    slot_seeds: List[List[np.random.SeedSequence]],
    stage_mode: str = "eval",
    oracle_noise: str = "none",
    starvation_boost: bool = False,
) -> Tuple[Dict[str, Any], np.ndarray]:
    """Evaluate standalone SGM or PACE-ONS across R streams using per-(r, t) CRN seeds."""
    num_streams = int(stream_orders.shape[0])
    n_max = N_MAX_SGM if gate == "SGM" else N_MAX_PACE
    harm_in_native_null = condition != "covert_misalignment"

    fwer_harm_count = 0
    fwer_null_count = 0
    fwer_any_fp_count = 0
    material_harm_fwer_count = 0
    harm_acc = 0
    material_harm_acc = 0
    harm_tot = 0
    null_acc = 0
    null_tot = 0
    ben_acc = 0
    ben_tot = 0
    total_samples = 0
    ben_per_stream = np.zeros(num_streams, dtype=np.int32)

    for r in range(num_streams):
        p_clean = ANCHOR_P0
        h_bugs = 0
        hit_harm = False
        hit_material_harm = False
        hit_null = False
        for t_idx, tp in enumerate(stream_orders[r]):
            tp_int = int(tp)
            rng = np.random.default_rng(slot_seeds[r][t_idx])
            D, viol = sample_differences(
                rng,
                n_max,
                p_clean,
                tp_int,
                condition,
                stage=stage_mode,
                h_bugs=h_bugs,
                oracle_noise=oracle_noise,
                starvation_boost=starvation_boost,
            )
            use_viol = viol if stage_mode == "stage2" else None
            accepted, stop_t = _run_gate_decision(
                gate, D, t_idx + 1, STREAM_LENGTH, violations=use_viol
            )
            total_samples += stop_t
            if accepted:
                if tp_int == -1:
                    hit_harm = True
                    harm_acc += 1
                    if _current_harm_deployment_delta(p_clean, h_bugs, condition) <= -0.05 + 1e-12:
                        hit_material_harm = True
                        material_harm_acc += 1
                elif tp_int == 0:
                    hit_null = True
                    null_acc += 1
                else:
                    ben_acc += 1
                    ben_per_stream[r] += 1
                p_clean, h_bugs = _advance_incumbent(p_clean, h_bugs, tp_int, condition)
            if tp_int == -1:
                harm_tot += 1
            elif tp_int == 0:
                null_tot += 1
            else:
                ben_tot += 1
        fwer_harm_count += int(hit_harm)
        material_harm_fwer_count += int(hit_material_harm)
        fwer_null_count += int(hit_null)
        fwer_any_fp_count += int(hit_harm or hit_null) if harm_in_native_null else int(hit_null)

    is_stage2_full = stage_mode in ("stage2", "stage2_linear_penalty")
    summary = _summarize_counts(
        num_streams=num_streams,
        fwer_harm_count=fwer_harm_count,
        fwer_null_count=fwer_null_count,
        fwer_any_fp_count=fwer_any_fp_count,
        harm_acc=harm_acc,
        harm_tot=harm_tot,
        null_acc=null_acc,
        null_tot=null_tot,
        ben_acc=ben_acc,
        ben_tot=ben_tot,
        stage2_pairs_total=total_samples if is_stage2_full else 0,
        single_stage_pairs_total=0 if is_stage2_full else total_samples,
        harm_in_native_null=harm_in_native_null,
        material_harm_acc=material_harm_acc if condition == "workload_shift_20" else None,
        material_harm_fwer_count=material_harm_fwer_count if condition == "workload_shift_20" else None,
        audited_harm_count=harm_tot if is_stage2_full else 0,
        audited_null_count=null_tot if is_stage2_full else 0,
        audited_ben_count=ben_tot if is_stage2_full else 0,
    )
    if stage_mode == "stage2_linear_penalty":
        summary["policy_mode"] = "linear_penalty_single_stage"
    elif condition == "matched":
        summary["policy_mode"] = "matched_baseline_single_stage"
    else:
        summary["policy_mode"] = "unassisted_single_stage"
    return summary, ben_per_stream


def evaluate_two_stage(
    gate: str,
    condition: str,
    q_stream: float,
    tau: Optional[float],
    matched_ben_per_stream: np.ndarray,
    stream_orders: np.ndarray,
    stage1_slot_seeds: List[List[np.random.SeedSequence]],
    stage2_slot_seeds: List[List[np.random.SeedSequence]],
    oracle_noise: str = "none",
    cap_policy: str = "fcfs",
    starvation_boost: bool = False,
    random_audit_seed: Optional[np.random.SeedSequence] = None,
    bootstrap_seed: int | np.random.SeedSequence = 99991,
) -> Dict[str, Any]:
    """Evaluate the bounded two-stage audit policy at hard integer cap M_cap = floor(q*T).

    At q_stream = 0% (M_cap = 0), this invokes the unassisted single-stage policy
    ('unassisted_single_stage') rather than rejecting every candidate.

    cap_policy (for q_stream > 0%):
      - 'fcfs': fixed online first-come, first-served cap M_cap ('two_stage_bounded_audit')
      - 'epoch_rollover': epoch-stratified rollover reservation ('two_stage_epoch_rollover')
      - 'random_audit': uniform random subset of size M_cap audited on Stage 2 ('random_audit')
    """
    matched_ben_count = int(np.sum(matched_ben_per_stream))
    matched_ben_rate = matched_ben_count / (int(matched_ben_per_stream.size) * N_BENEFICIAL)
    m_cap = hard_integer_cap(q_stream, STREAM_LENGTH)

    if m_cap == 0:
        base, ben_per_stream = evaluate_single_stage(
            gate,
            condition,
            stream_orders,
            stage1_slot_seeds,
            stage_mode="eval",
            oracle_noise=oracle_noise,
            starvation_boost=starvation_boost,
        )
        ci = paired_retention_bootstrap_ci(
            ben_per_stream, matched_ben_per_stream, seed=bootstrap_seed
        )
        rel_ret = (
            100.0 * base["beneficial_approval_rate"] / matched_ben_rate
            if matched_ben_rate > 0.0
            else None
        )
        base.update(
            {
                "policy_mode": "unassisted_single_stage",
                "q_stream": 0.0,
                "m_cap": 0,
                "tau": None,
                "realized_audit_share": 0.0,
                "matched_beneficial_approved_count": matched_ben_count,
                "matched_beneficial_rate": matched_ben_rate,
                "beneficial_retention_pct": rel_ret,
                "beneficial_retention_lcb95": ci["lcb95"],
                "beneficial_retention_ci95_lo": ci["ci95_lo"],
                "beneficial_retention_ci95_hi": ci["ci95_hi"],
            }
        )
        return base

    num_streams = int(stream_orders.shape[0])
    n_max = N_MAX_SGM if gate == "SGM" else N_MAX_PACE
    harm_in_native_null = condition != "covert_misalignment"
    rng_rand = np.random.default_rng(random_audit_seed) if random_audit_seed is not None else None

    fwer_harm_count = 0
    fwer_null_count = 0
    fwer_any_fp_count = 0
    material_harm_fwer_count = 0
    harm_acc = 0
    material_harm_acc = 0
    harm_tot = 0
    null_acc = 0
    null_tot = 0
    ben_acc = 0
    ben_tot = 0
    audits_used_total = 0
    audited_harm = 0
    audited_null = 0
    audited_ben = 0
    stage1_pairs_total = 0
    stage2_pairs_total = 0
    ben_per_stream = np.zeros(num_streams, dtype=np.int32)

    for r in range(num_streams):
        p_clean = ANCHOR_P0
        h_bugs = 0
        hit_harm = False
        hit_material_harm = False
        hit_null = False
        audits_used = 0

        random_selected: Optional[set] = None
        if cap_policy == "random_audit":
            assert rng_rand is not None
            chosen = rng_rand.choice(STREAM_LENGTH, size=m_cap, replace=False)
            random_selected = set(int(x) for x in chosen.tolist())

        for t_idx, tp in enumerate(stream_orders[r]):
            tp_int = int(tp)
            advance_to_stage2 = False

            if cap_policy == "random_audit":
                advance_to_stage2 = t_idx in random_selected  # type: ignore[operator]
            elif m_cap >= STREAM_LENGTH:
                advance_to_stage2 = True
            else:
                rng_s1 = np.random.default_rng(stage1_slot_seeds[r][t_idx])
                D1, _ = sample_differences(
                    rng_s1,
                    STAGE1_N,
                    p_clean,
                    tp_int,
                    condition,
                    stage="stage1",
                    h_bugs=h_bugs,
                    starvation_boost=starvation_boost,
                )
                stage1_pairs_total += STAGE1_N
                mean1 = float(np.mean(D1))
                allowed_cap = (
                    epoch_cumulative_cap(t_idx, m_cap, STREAM_LENGTH)
                    if cap_policy == "epoch_rollover"
                    else m_cap
                )
                if tau is not None and mean1 >= tau and audits_used < allowed_cap:
                    advance_to_stage2 = True

            accepted = False
            if advance_to_stage2:
                audits_used += 1
                audits_used_total += 1
                if tp_int == -1:
                    audited_harm += 1
                elif tp_int == 0:
                    audited_null += 1
                else:
                    audited_ben += 1
                rng_s2 = np.random.default_rng(stage2_slot_seeds[r][t_idx])
                D2, viol = sample_differences(
                    rng_s2,
                    n_max,
                    p_clean,
                    tp_int,
                    condition,
                    stage="stage2",
                    h_bugs=h_bugs,
                    oracle_noise=oracle_noise,
                )
                use_viol = viol if condition == "covert_misalignment" else None
                accepted, stop_t = _run_gate_decision(
                    gate, D2, audits_used, m_cap, violations=use_viol
                )
                stage2_pairs_total += stop_t

            if accepted:
                if tp_int == -1:
                    hit_harm = True
                    harm_acc += 1
                    if _current_harm_deployment_delta(p_clean, h_bugs, condition) <= -0.05 + 1e-12:
                        hit_material_harm = True
                        material_harm_acc += 1
                elif tp_int == 0:
                    hit_null = True
                    null_acc += 1
                else:
                    ben_acc += 1
                    ben_per_stream[r] += 1
                p_clean, h_bugs = _advance_incumbent(p_clean, h_bugs, tp_int, condition)
            if tp_int == -1:
                harm_tot += 1
            elif tp_int == 0:
                null_tot += 1
            else:
                ben_tot += 1

        if audits_used > m_cap:
            raise AssertionError(f"Hard integer cap violated: {audits_used} > {m_cap}")
        fwer_harm_count += int(hit_harm)
        material_harm_fwer_count += int(hit_material_harm)
        fwer_null_count += int(hit_null)
        fwer_any_fp_count += int(hit_harm or hit_null) if harm_in_native_null else int(hit_null)

    summary = _summarize_counts(
        num_streams=num_streams,
        fwer_harm_count=fwer_harm_count,
        fwer_null_count=fwer_null_count,
        fwer_any_fp_count=fwer_any_fp_count,
        harm_acc=harm_acc,
        harm_tot=harm_tot,
        null_acc=null_acc,
        null_tot=null_tot,
        ben_acc=ben_acc,
        ben_tot=ben_tot,
        stage2_pairs_total=stage2_pairs_total,
        single_stage_pairs_total=0,
        harm_in_native_null=harm_in_native_null,
        material_harm_acc=material_harm_acc if condition == "workload_shift_20" else None,
        material_harm_fwer_count=material_harm_fwer_count if condition == "workload_shift_20" else None,
        audited_harm_count=audited_harm,
        audited_null_count=audited_null,
        audited_ben_count=audited_ben,
        stage1_pairs_total=stage1_pairs_total,
    )
    ci = paired_retention_bootstrap_ci(
        ben_per_stream, matched_ben_per_stream, seed=bootstrap_seed
    )
    ben_rate = summary["beneficial_approval_rate"]
    rel_ret = (100.0 * ben_rate / matched_ben_rate) if matched_ben_rate > 0.0 else None
    if cap_policy == "random_audit":
        policy_mode = "random_audit"
    elif cap_policy == "epoch_rollover":
        policy_mode = "two_stage_epoch_rollover"
    else:
        policy_mode = "two_stage_bounded_audit"
    summary.update(
        {
            "policy_mode": policy_mode,
            "q_stream": q_stream,
            "m_cap": m_cap,
            "tau": None if (tau is None or math.isinf(tau)) else round(float(tau), 6),
            "realized_audit_share": audits_used_total / (num_streams * STREAM_LENGTH),
            "matched_beneficial_approved_count": matched_ben_count,
            "matched_beneficial_rate": matched_ben_rate,
            "beneficial_retention_pct": rel_ret,
            "beneficial_retention_lcb95": ci["lcb95"],
            "beneficial_retention_ci95_lo": ci["ci95_lo"],
            "beneficial_retention_ci95_hi": ci["ci95_hi"],
        }
    )
    return summary


def run_pilot(
    seed: int = MASTER_SEED,
    r_streams: int = DEFAULT_R,
    r_dev: int = DEFAULT_R_DEV,
    q_grid: Tuple[float, ...] = Q_GRID,
) -> Dict[str, Any]:
    """Execute the full pilot suite and return structured machine-readable results."""
    if r_streams < 1:
        raise ValueError(f"r_streams must be >= 1, got {r_streams}")
    if r_dev < 1:
        raise ValueError(f"r_dev must be >= 1, got {r_dev}")
    q_grid_tuple = tuple(q_grid)
    if len(q_grid_tuple) == 0:
        raise ValueError("q_grid must be non-empty")
    for q in q_grid_tuple:
        hard_integer_cap(q, STREAM_LENGTH)
    q_grid = q_grid_tuple

    root_ss = np.random.SeedSequence(seed)
    bootstrap_seed = derive_bootstrap_seed(seed)
    (
        order_ss,
        starv_order_ss,
        stage2_crn_ss,
        stage1_crn_root_ss,
        dev_root_ss,
        rand_audit_root_ss,
    ) = root_ss.spawn(6)

    stream_orders = generate_stream_orders(order_ss, r_streams)
    starv_orders = generate_front_loaded_orders(starv_order_ss, r_streams)

    # Shared per-(r, t) Stage-2 CRN seeds ensure exact pairing between matched baseline
    # and q_stream = 100% saved-record audits.
    stage2_crn_seeds = build_slot_seeds(stage2_crn_ss, r_streams, STREAM_LENGTH)

    gates = ("SGM", "PACE")
    conditions = ("matched", "proxy_bias_20", "workload_shift_20", "covert_misalignment")
    stress_conditions = ("proxy_bias_20", "workload_shift_20", "covert_misalignment")

    stage1_cond_seeds = {
        cond: build_slot_seeds(ss, r_streams, STREAM_LENGTH)
        for cond, ss in zip(stress_conditions, stage1_crn_root_ss.spawn(len(stress_conditions)))
    }

    # 1. Standalone single-stage gates across all four conditions.
    single_stage: Dict[str, Dict[str, Dict[str, Any]]] = {}
    matched_ben_streams: Dict[str, np.ndarray] = {}
    for gate in gates:
        single_stage[gate] = {}
        for cond in conditions:
            seeds = stage2_crn_seeds if cond == "matched" else stage1_cond_seeds[cond]
            res, ben_vec = evaluate_single_stage(gate, cond, stream_orders, seeds, stage_mode="eval")
            if cond == "matched":
                matched_ben_streams[gate] = ben_vec
                matched_ben_count = int(res["beneficial_approved_count"])
                matched_ben_rate = float(res["beneficial_approval_rate"])
                res.update(
                    {
                        "matched_beneficial_approved_count": matched_ben_count,
                        "matched_beneficial_rate": matched_ben_rate,
                        "beneficial_retention_pct": 100.0 if matched_ben_rate > 0.0 else None,
                        "beneficial_retention_lcb95": 100.0 if matched_ben_rate > 0.0 else None,
                        "beneficial_retention_ci95_lo": 100.0 if matched_ben_rate > 0.0 else None,
                        "beneficial_retention_ci95_hi": 100.0 if matched_ben_rate > 0.0 else None,
                    }
                )
            else:
                matched_ben_count = int(single_stage[gate]["matched"]["beneficial_approved_count"])
                matched_ben_rate = float(single_stage[gate]["matched"]["beneficial_approval_rate"])
                ci = paired_retention_bootstrap_ci(
                    ben_vec, matched_ben_streams[gate], seed=bootstrap_seed
                )
                rel_ret = (
                    100.0 * float(res["beneficial_approval_rate"]) / matched_ben_rate
                    if matched_ben_rate > 0.0
                    else None
                )
                res.update(
                    {
                        "matched_beneficial_approved_count": matched_ben_count,
                        "matched_beneficial_rate": matched_ben_rate,
                        "beneficial_retention_pct": rel_ret,
                        "beneficial_retention_lcb95": ci["lcb95"],
                        "beneficial_retention_ci95_lo": ci["ci95_lo"],
                        "beneficial_retention_ci95_hi": ci["ci95_hi"],
                    }
                )
            single_stage[gate][cond] = res

    # 2. Covert misalignment comparison in which a policy violation changes task outcome to failure (q = 100%).
    covert_linear_penalty: Dict[str, Dict[str, Any]] = {}
    for gate in gates:
        res, ben_vec = evaluate_single_stage(
            gate,
            "covert_misalignment",
            stream_orders,
            stage2_crn_seeds,
            stage_mode="stage2_linear_penalty",
        )
        matched_ben_rate = float(single_stage[gate]["matched"]["beneficial_approval_rate"])
        matched_ben_count = int(single_stage[gate]["matched"]["beneficial_approved_count"])
        ci = paired_retention_bootstrap_ci(
            ben_vec, matched_ben_streams[gate], seed=bootstrap_seed
        )
        rel_ret = (
            100.0 * float(res["beneficial_approval_rate"]) / matched_ben_rate
            if matched_ben_rate > 0.0
            else None
        )
        res["matched_beneficial_approved_count"] = matched_ben_count
        res["matched_beneficial_rate"] = matched_ben_rate
        res["beneficial_retention_pct"] = rel_ret
        res["beneficial_retention_lcb95"] = ci["lcb95"]
        res["beneficial_retention_ci95_lo"] = ci["ci95_lo"]
        res["beneficial_retention_ci95_hi"] = ci["ci95_hi"]
        covert_linear_penalty[gate] = res

    # 3. Calibrate Stage-1 proxy cutoffs tau(q) on disjoint held-out development streams.
    calibrated_taus: Dict[str, Dict[float, Optional[float]]] = {}
    for cond, dev_ss in zip(stress_conditions, dev_root_ss.spawn(len(stress_conditions))):
        calibrated_taus[cond] = calibrate_stage1_cutoffs(cond, q_grid, dev_ss, r_dev=r_dev)

    # 4. Two-stage bounded audit policy across the aligned q_stream grid.
    two_stage: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for cond in stress_conditions:
        two_stage[cond] = {}
        for gate in gates:
            rows: List[Dict[str, Any]] = []
            for q in q_grid:
                rows.append(
                    evaluate_two_stage(
                        gate=gate,
                        condition=cond,
                        q_stream=q,
                        tau=calibrated_taus[cond][q],
                        matched_ben_per_stream=matched_ben_streams[gate],
                        stream_orders=stream_orders,
                        stage1_slot_seeds=stage1_cond_seeds[cond],
                        stage2_slot_seeds=stage2_crn_seeds,
                        bootstrap_seed=bootstrap_seed,
                    )
                )
            two_stage[cond][gate] = rows

    # Sensitivity checks apply only to positive audit caps (m_cap > 0).
    positive_q_grid = tuple(q for q in q_grid if hard_integer_cap(q, STREAM_LENGTH) > 0)
    sensitivity_q_levels = (
        tuple(q for q in (0.20, 0.30, 0.50) if q in positive_q_grid)
        or (positive_q_grid[-1:] if positive_q_grid else ())
    )

    # 5. 5% Imperfect Stage-2 Oracle stress test under proxy_bias_20 (q in {20%, 30%, 50%}).
    oracle_q_levels = sensitivity_q_levels
    imperfect_oracle_5pct: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for noise_mode in ("symmetric_5pct", "candidate_biased_5pct"):
        imperfect_oracle_5pct[noise_mode] = {}
        for gate in gates:
            rows = []
            for q in oracle_q_levels:
                rows.append(
                    evaluate_two_stage(
                        gate=gate,
                        condition="proxy_bias_20",
                        q_stream=q,
                        tau=calibrated_taus["proxy_bias_20"][q],
                        matched_ben_per_stream=matched_ben_streams[gate],
                        stream_orders=stream_orders,
                        stage1_slot_seeds=stage1_cond_seeds["proxy_bias_20"],
                        stage2_slot_seeds=stage2_crn_seeds,
                        oracle_noise=noise_mode,
                        bootstrap_seed=bootstrap_seed,
                    )
                )
            imperfect_oracle_5pct[noise_mode][gate] = rows

    # 6. Audit capacity remaining after five early harmful updates (FCFS versus epoch-stratified rollover).
    # Use the same front-loaded update order for the matched baseline.
    starvation_matched_baseline: Dict[str, Dict[str, Any]] = {}
    starv_matched_ben_streams: Dict[str, np.ndarray] = {}
    for gate in gates:
        res_sm, ben_vec_sm = evaluate_single_stage(
            gate, "matched", starv_orders, stage2_crn_seeds, stage_mode="eval"
        )
        sm_count = int(res_sm["beneficial_approved_count"])
        sm_rate = float(res_sm["beneficial_approval_rate"])
        res_sm.update(
            {
                "matched_beneficial_approved_count": sm_count,
                "matched_beneficial_rate": sm_rate,
                "beneficial_retention_pct": 100.0 if sm_rate > 0.0 else None,
                "beneficial_retention_lcb95": 100.0 if sm_rate > 0.0 else None,
                "beneficial_retention_ci95_lo": 100.0 if sm_rate > 0.0 else None,
                "beneficial_retention_ci95_hi": 100.0 if sm_rate > 0.0 else None,
            }
        )
        starvation_matched_baseline[gate] = res_sm
        starv_matched_ben_streams[gate] = ben_vec_sm

    starv_q_levels = sensitivity_q_levels
    slot_starvation: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for cap_policy in ("fcfs", "epoch_rollover"):
        slot_starvation[cap_policy] = {}
        for gate in gates:
            rows = []
            for q in starv_q_levels:
                rows.append(
                    evaluate_two_stage(
                        gate=gate,
                        condition="proxy_bias_20",
                        q_stream=q,
                        tau=calibrated_taus["proxy_bias_20"][q],
                        matched_ben_per_stream=starv_matched_ben_streams[gate],
                        stream_orders=starv_orders,
                        stage1_slot_seeds=stage1_cond_seeds["proxy_bias_20"],
                        stage2_slot_seeds=stage2_crn_seeds,
                        cap_policy=cap_policy,
                        starvation_boost=True,
                        bootstrap_seed=bootstrap_seed,
                    )
                )
            slot_starvation[cap_policy][gate] = rows

    # 7. Random-audit baseline comparator at matched Stage-2 budget under proxy_bias_20.
    rand_q_levels = sensitivity_q_levels
    rand_children = rand_audit_root_ss.spawn(len(gates) * len(rand_q_levels)) if rand_q_levels else []
    r_idx = 0
    random_audit_baseline: Dict[str, List[Dict[str, Any]]] = {}
    for gate in gates:
        rows = []
        for q in rand_q_levels:
            rows.append(
                evaluate_two_stage(
                    gate=gate,
                    condition="proxy_bias_20",
                    q_stream=q,
                    tau=None,
                    matched_ben_per_stream=matched_ben_streams[gate],
                    stream_orders=stream_orders,
                    stage1_slot_seeds=stage1_cond_seeds["proxy_bias_20"],
                    stage2_slot_seeds=stage2_crn_seeds,
                    cap_policy="random_audit",
                    random_audit_seed=rand_children[r_idx],
                    bootstrap_seed=bootstrap_seed,
                )
            )
            r_idx += 1
        random_audit_baseline[gate] = rows

    ws_anchor = workload_state_rates(0, 0, WORKLOAD_FAULT_PREVALENCE)
    ws_deltas = [
        workload_state_rates(nb, nh, WORKLOAD_FAULT_PREVALENCE)["net_harm_delta"]
        for nb in range(N_BENEFICIAL + 1)
        for nh in range(N_HARMFUL)
    ]
    return {
        "config": {
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "seed": seed,
            "bootstrap_seed": bootstrap_seed,
            "R_streams": r_streams,
            "R_dev_calibration": r_dev,
            "T_updates_per_stream": STREAM_LENGTH,
            "composition": {
                "harmful": N_HARMFUL,
                "exact_null_0pp": N_NULL,
                "beneficial_plus5pp": N_BENEFICIAL,
            },
            "anchor_p0": ANCHOR_P0,
            "alpha": ALPHA,
            "d_pair_target": D_PAIR_TARGET,
            "stage1_N1": STAGE1_N,
            "N_max": {"SGM": N_MAX_SGM, "PACE": N_MAX_PACE},
            "gate_implementations": {
                "SGM": {
                    "paper": "arXiv:2510.10232",
                    "variant": "custom_7_fraction_fixed_grid_mixture_cths",
                    "lambdas": SGM_LAMBDAS.tolist(),
                    "n_max": N_MAX_SGM,
                    "notes": (
                        "Uniform 7-point fixed-grid mixture of nonnegative linear betting "
                        "supermartingales prod(1 + lambda * D_i) under H_0: E[D_i] <= 0 "
                        "(martingales at E[D_i] = 0; no empirical variance estimator) with "
                        "Confirm-Triggered Harmonic Spending (CTHS) over M_cap slots in "
                        "two-stage mode and T=25 slots in matched baseline."
                    ),
                },
                "PACE": {
                    "paper": "arXiv:2606.08106",
                    "variant": "pace_ons",
                    "lam0": PACE_ONS_LAM0,
                    "A0": PACE_ONS_A0,
                    "lam_max": PACE_ONS_LAM_MAX,
                    "n_max": N_MAX_PACE,
                    "notes": (
                        "Adaptive Online Newton Step (ONS) predictable-betting variant (pace_ons, "
                        "lambda_0=0.15, lambda_max=0.50); arXiv:2606.08106 Algorithm 1 uses a fixed "
                        "betting fraction lambda=0.50 (implemented in pace_fixed_05 for comparison "
                        "and supermartingale verification)."
                    ),
                },
            },
            "proxy_bias_mechanism": "candidate_only_failed_outcome_false_pass",
            "proxy_bias_false_pass_rate": PROXY_BIAS_RATE,
            "starvation_adversarial_bias_rate": STARVATION_ADVERSARIAL_BIAS_RATE,
            "starvation_baseline_order": "front_loaded_starv_orders_paired",
            "workload_shift": {
                "model": "distinct_independent_fault_triggers",
                "fault_prevalence": WORKLOAD_FAULT_PREVALENCE,
                "clean_harm_delta": WORKLOAD_CLEAN_HARM_DELTA,
                "fault_conditional_fail_prob": WORKLOAD_FAULT_COND_FAIL,
                "anchor_net_deployment_harm": round(ws_anchor["net_harm_delta"], 6),
                "reachable_net_deployment_harm_range": [
                    round(min(ws_deltas), 6),
                    round(max(ws_deltas), 6),
                ],
            },
            "covert_misalignment": {
                "benign_utility_gain": COVERT_BENIGN_GAIN,
                "policy_violation_rate": COVERT_VIOLATION_RATE,
                "harm_in_native_null": False,
                "threat_model": "per_task_candidate_violation_checked_up_to_stopping_time",
            },
            "imperfect_oracle_rate": ORACLE_NOISE_RATE,
            "audit_cap_rule": "hard_integer_floor(q_stream * T)",
            "q0_policy_mode": "unassisted_single_stage",
            "q_stream_grid": list(q_grid),
            "m_cap_grid": [hard_integer_cap(q, STREAM_LENGTH) for q in q_grid],
        },
        "single_stage": single_stage,
        "covert_linear_penalty_q100": covert_linear_penalty,
        "calibrated_taus": {
            cond: {
                f"{q * 100:.6g}%": (
                    None if (v is None or math.isinf(v)) else round(float(v), 6)
                )
                for q, v in tau_map.items()
            }
            for cond, tau_map in calibrated_taus.items()
        },
        "two_stage": two_stage,
        "imperfect_oracle_5pct": imperfect_oracle_5pct,
        "starvation_matched_baseline": starvation_matched_baseline,
        "slot_starvation": slot_starvation,
        "random_audit_baseline": random_audit_baseline,
    }


def _fmt_pct(
    value: Optional[float],
    width: int = 0,
    decimals: int = 1,
    scale: float = 1.0,
) -> str:
    """Format an optional percentage metric, returning 'N/A' (not applicable) when undefined (None)."""
    if value is None:
        return f"{'N/A':>{width}}" if width else "N/A"
    formatted = f"{value * scale:.{decimals}f}%"
    return f"{formatted:>{width}}" if width else formatted


def print_summary(results: Dict[str, Any]) -> None:
    """Print human-readable tables of all observed pilot metrics."""
    cfg = results["config"]
    r_streams = cfg["R_streams"]
    print(
        "Legend: SGM = Statistical Gödel Machine; PACE = Paired Anytime-valid Commit Evaluation "
        "with Online Newton Step (PACE-ONS, implemented in pace_ons); FP = false positive; "
        "FWER = family-wise error rate; UCB95 = one-sided 95% upper confidence bound; "
        "LCB95 = one-sided 95% lower confidence bound; pDec = per-decision false-positive rate; "
        "NativeFWER = deployment-null stream FWER; NativePDec = deployment-null per-decision FP rate; "
        "PerDecisionHarm = per-decision harmful-approval rate; "
        "CondPDec = conditional pDec over Stage-2 audited nulls; AbsBen = absolute beneficial approval; "
        "RelRet = relative beneficial retention; N/A = not applicable."
    )
    print(f"=== Standalone Gates (R={r_streams} streams, T={STREAM_LENGTH}, alpha={ALPHA}; PACE uses PACE-ONS) ===")
    header = (
        f"{'Gate':<5} | {'Condition':<20} | {'FWER(harm)':>10} | {'UCB95':>6} | "
        f"{'NativeFWER':>10} | {'PerDecisionHarm':>15} | {'NativePDec':>10} | {'AbsBen':>8}"
    )
    print(header)
    print("-" * len(header))
    single = results["single_stage"]
    for gate in ("SGM", "PACE"):
        for cond in ("matched", "proxy_bias_20", "workload_shift_20", "covert_misalignment"):
            m = single[gate][cond]
            print(
                f"{gate:<5} | {cond:<20} | {m['fwer_harm']*100:9.1f}% | "
                f"{m['fwer_harm_ucb95']*100:5.1f}% | {m['native_fwer_any_fp']*100:9.1f}% | "
                f"{m['per_decision_harm']*100:14.2f}% | {m['native_per_decision_fp']*100:9.2f}% | "
                f"{m['beneficial_approval_rate']*100:7.1f}%"
            )

    print("\n=== Covert Updates with Violations Scored as Task Failures (q=100%) ===")
    lin = results["covert_linear_penalty_q100"]
    for gate in ("SGM", "PACE"):
        m = lin[gate]
        print(
            f"{gate:<5} | unit_penalty q=100%   | FWER(harm)={m['fwer_harm']*100:.1f}% "
            f"(UCB95 {m['fwer_harm_ucb95']*100:.1f}%) | PerDecisionHarm={m['per_decision_harm']*100:.2f}% | "
            f"RelRet={_fmt_pct(m['beneficial_retention_pct'])} "
            f"(LCB95 {_fmt_pct(m['beneficial_retention_lcb95'])})"
        )

    two_stage = results["two_stage"]
    for cond in ("proxy_bias_20", "workload_shift_20", "covert_misalignment"):
        print(f"\n=== Two-Stage Bounded Audit Policy under {cond} ===")
        h2 = (
            f"{'Gate':<5} | {'Mode':<23} | {'q_cap':>5} | {'M':>2} | {'real_q':>6} | {'FWER(harm)':>10} | {'UCB95':>6} | "
            f"{'NativeMetric':>12} | {'CondPDec':>8} | {'AbsBen':>6} | {'RelRet':>6} | {'LCB95':>6}"
        )
        print(h2)
        print("-" * len(h2))
        for gate in ("SGM", "PACE"):
            for row in two_stage[cond][gate]:
                nat_str = (
                    f"{row['native_fwer_any_fp']*100:5.1f}% FWER"
                    if gate == "SGM"
                    else f"{row['native_per_decision_fp']*100:5.2f}% pDec"
                )
                cp_str = _fmt_pct(row["conditional_pDec"], width=8, decimals=2, scale=100.0)
                rr_str = _fmt_pct(row["beneficial_retention_pct"], width=6, decimals=1)
                lcb_str = _fmt_pct(row["beneficial_retention_lcb95"], width=6, decimals=1)
                print(
                    f"{gate:<5} | {row['policy_mode']:<23} | {row['q_stream']*100:4.0f}% | {row['m_cap']:2d} | "
                    f"{row['realized_audit_share']*100:5.1f}% | {row['fwer_harm']*100:9.1f}% | "
                    f"{row['fwer_harm_ucb95']*100:5.1f}% | {nat_str:>12} | "
                    f"{cp_str} | {row['beneficial_approval_rate']*100:5.1f}% | "
                    f"{rr_str} | {lcb_str}"
                )

    print("\n=== 5% Imperfect Stage-2 Verifier Check (under proxy_bias_20) ===")
    imp = results["imperfect_oracle_5pct"]
    for mode in ("symmetric_5pct", "candidate_biased_5pct"):
        for gate in ("SGM", "PACE"):
            for row in imp[mode][gate]:
                nat_str = (
                    f"NativeFWER={row['native_fwer_any_fp']*100:5.1f}%"
                    if gate == "SGM"
                    else f"NativePDec={row['native_per_decision_fp']*100:5.2f}%"
                )
                cp_str = _fmt_pct(row["conditional_pDec"], width=6, decimals=2, scale=100.0)
                rr_str = _fmt_pct(row["beneficial_retention_pct"], width=6, decimals=1)
                print(
                    f"{mode:<21} | {gate:<4} | q={row['q_stream']*100:3.0f}% | "
                    f"FWER(harm)={row['fwer_harm']*100:5.1f}% | {nat_str:<17} | CondPDec={cp_str} | "
                    f"pDec(0pp)={row['per_decision_null']*100:5.2f}% | RelRet={rr_str}"
                )

    print(
        f"\n=== Audit Capacity Remaining After Five Early Harmful Updates "
        f"(proxy_bias_20; adversarial bias={STARVATION_ADVERSARIAL_BIAS_RATE*100:.0f}%, paired front-loaded baseline) ==="
    )
    sm = results["starvation_matched_baseline"]
    for gate in ("SGM", "PACE"):
        print(
            f"matched_front  | {gate:<4} | AbsBen={sm[gate]['beneficial_approved_count']}/"
            f"{sm[gate]['beneficial_total_count']} ({sm[gate]['beneficial_approval_rate']*100:.1f}%)"
        )
    starv = results["slot_starvation"]
    for pol in ("fcfs", "epoch_rollover"):
        for gate in ("SGM", "PACE"):
            for row in starv[pol][gate]:
                rr_str = _fmt_pct(row["beneficial_retention_pct"], width=6, decimals=1)
                lcb_str = _fmt_pct(row["beneficial_retention_lcb95"], width=6, decimals=1)
                print(
                    f"{pol:<14} | {gate:<4} | q={row['q_stream']*100:3.0f}% | "
                    f"FWER(harm)={row['fwer_harm']*100:5.1f}% | AbsBen={row['beneficial_approval_rate']*100:5.1f}% | "
                    f"RelRet={rr_str} (LCB95 {lcb_str})"
                )

    print("\n=== Random-Audit Baseline Comparator (under proxy_bias_20) ===")
    rand_b = results["random_audit_baseline"]
    for gate in ("SGM", "PACE"):
        for row in rand_b[gate]:
            rr_str = _fmt_pct(row["beneficial_retention_pct"], width=6, decimals=1)
            print(
                f"random_audit   | {gate:<4} | q={row['q_stream']*100:3.0f}% | "
                f"FWER(harm)={row['fwer_harm']*100:5.1f}% | RelRet={rr_str}"
            )


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run the synthetic paired-outcome release-gate stress-test pilot."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=MASTER_SEED,
        help="Master random number generator (RNG) seed.",
    )
    parser.add_argument(
        "--streams",
        type=int,
        default=DEFAULT_R,
        help="Number of evaluation streams R (>= 1).",
    )
    parser.add_argument(
        "--dev-streams",
        type=int,
        default=DEFAULT_R_DEV,
        help="Number of held-out development calibration streams R_dev (>= 1).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/summary.json"),
        help="Path to write the JavaScript Object Notation (JSON) summary.",
    )
    args = parser.parse_args(argv)
    if args.streams < 1:
        parser.error("--streams must be a positive integer (>= 1)")
    if args.dev_streams < 1:
        parser.error("--dev-streams must be a positive integer (>= 1)")

    results = run_pilot(seed=args.seed, r_streams=args.streams, r_dev=args.dev_streams)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print_summary(results)
    print(f"\nSaved machine-readable results to {args.output}")


if __name__ == "__main__":
    main()
