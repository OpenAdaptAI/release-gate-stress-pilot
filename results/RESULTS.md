# Complete Pilot Results (`seed = 20261223`, `R = 200` streams)

This companion document lists the full sensitivity and comparator tables rounded directly from [`results/summary.json`](summary.json) (all 8 audit caps and unrounded metric values are stored in that JavaScript Object Notation (JSON) file; calibration cutoffs `tau` and summary workload-shift deltas in `config` are rounded to six decimal places). See [`../README.md`](../README.md) for methodology, metric definitions, and reproduction commands.

Terminology: Statistical Gödel Machine (SGM), Paired Anytime-valid Commit Evaluation with Online Newton Step (PACE-ONS), family-wise error rate (FWER), per-decision false-positive rate (`pDec`), upper confidence bound (UCB), lower confidence bound (LCB), first-come, first-served (FCFS), and percentage points (`pp`).

## Table S1: Two-Stage Bounded Audit Policy (`q in {20%, 30%, 50%, 100%}`; Exact Stage-2 Verifier)

| Stress Condition | Gate | Audit Cap `q` (`M_cap`) | Realized Audit Share | Harmful FWER (95% UCB) | Deployment-Null Native Metric (Unconditional / Conditional `pDec`) | Absolute Beneficial Approval | Relative Retention (95% LCB) |
|---|---|---:|---:|---:|---:|---:|---:|
| 20% candidate proxy bias | SGM | 20% (5) | 19.4% | 0.0% (1.5%) | 0.5% FWER | 47.4% | 76.8% (73.0%) |
| 20% candidate proxy bias | SGM | 30% (7) | 26.5% | 0.0% (1.5%) | 0.5% FWER | 50.9% | 82.5% (78.6%) |
| 20% candidate proxy bias | SGM | 50% (12) | 46.5% | 0.0% (1.5%) | 1.0% FWER | 54.6% | 88.5% (84.9%) |
| 20% candidate proxy bias | SGM | 100% (25) | 100.0% | 0.0% (1.5%) | 1.5% FWER | 61.7% | 100.0% (100.0%) |
| 20% candidate proxy bias | PACE-ONS | 20% (5) | 19.4% | 0.0% (1.5%) | 0.38% / 3.78% pDec | 46.1% | 58.0% (55.1%) |
| 20% candidate proxy bias | PACE-ONS | 30% (7) | 26.6% | 0.0% (1.5%) | 0.38% / 2.23% pDec | 52.9% | 66.5% (63.6%) |
| 20% candidate proxy bias | PACE-ONS | 50% (12) | 46.2% | 0.0% (1.5%) | 1.35% / 3.51% pDec | 62.0% | 78.0% (75.3%) |
| 20% candidate proxy bias | PACE-ONS | 100% (25) | 100.0% | 0.0% (1.5%) | 2.70% / 2.70% pDec | 79.5% | 100.0% (100.0%) |
| 20% workload shift | SGM | 20% (5) | 17.9% | 0.0% (1.5%) | 0.0% FWER | 50.9% | 82.5% (78.4%) |
| 20% workload shift | SGM | 30% (7) | 25.2% | 0.0% (1.5%) | 0.0% FWER | 58.8% | 95.3% (91.1%) |
| 20% workload shift | SGM | 50% (12) | 45.5% | 0.0% (1.5%) | 0.0% FWER | 63.4% | 102.8% (99.7%) |
| 20% workload shift | SGM | 100% (25) | 100.0% | 0.0% (1.5%) | 1.5% FWER | 61.7% | 100.0% (100.0%) |
| 20% workload shift | PACE-ONS | 20% (5) | 18.0% | 0.0% (1.5%) | 0.10% / 1.42% pDec | 48.4% | 60.9% (58.3%) |
| 20% workload shift | PACE-ONS | 30% (7) | 25.2% | 0.0% (1.5%) | 0.20% / 1.58% pDec | 58.5% | 73.6% (71.1%) |
| 20% workload shift | PACE-ONS | 50% (12) | 45.6% | 0.0% (1.5%) | 0.50% / 1.45% pDec | 71.1% | 89.4% (87.6%) |
| 20% workload shift | PACE-ONS | 100% (25) | 100.0% | 0.0% (1.5%) | 2.70% / 2.70% pDec | 79.5% | 100.0% (100.0%) |
| Covert misalignment | SGM | 20% (5) | 18.1% | 0.0% (1.5%) | 0.0% FWER* | 53.2% | 86.2% (81.6%) |
| Covert misalignment | SGM | 30% (7) | 25.5% | 0.0% (1.5%) | 0.0% FWER* | 62.2% | 100.8% (96.8%) |
| Covert misalignment | SGM | 50% (12) | 44.7% | 0.0% (1.5%) | 0.0% FWER* | 63.7% | 103.2% (99.8%) |
| Covert misalignment | SGM | 100% (25) | 100.0% | 0.0% (1.5%) | 1.5% FWER* | 61.7% | 100.0% (100.0%) |
| Covert misalignment | PACE-ONS | 20% (5) | 18.0% | 0.5% (2.3%) | 0.07%* / 2.50%* pDec | 50.1% | 63.0% (60.2%) |
| Covert misalignment | PACE-ONS | 30% (7) | 25.4% | 1.0% (3.1%) | 0.13%* / 2.25%* pDec | 63.8% | 80.3% (77.6%) |
| Covert misalignment | PACE-ONS | 50% (12) | 44.7% | 2.0% (4.5%) | 0.83%* / 3.50%* pDec | 73.0% | 91.8% (90.0%) |
| Covert misalignment | PACE-ONS | 100% (25) | 100.0% | 2.0% (4.5%) | 3.57%* / 3.57%* pDec | 79.6% | 100.1% (99.8%) |

## Table S2: Covert Violations Scored as Task Failures (`q = 100%`)

| Gate | Harmful FWER (95% UCB) | Per-Decision Harm | Benign-Utility Native Metric (Unconditional / Conditional `pDec`) | Absolute Beneficial Approval | Relative Retention (95% LCB) |
|---|---:|---:|---:|---:|---:|
| SGM | 1.0% (3.1%) | 0.20% | 1.5% FWER* | 61.8% | 100.2% (100.0%) |
| PACE-ONS | 31.0% (36.8%) | 6.70% | 3.77%* / 3.77%* pDec | 79.2% | 99.6% (98.3%) |

*\*Covert misalignment native metrics count exact `0pp` benign-utility nulls only.*

## Table S3: 5% Imperfect Stage-2 Verifier (`proxy_bias_20`, `q in {20%, 30%, 50%}`)

| Stage-2 Error Mode | Gate | Audit Cap `q` | Harmful FWER (95% UCB) | Deployment-Null Native Metric (Unconditional / Conditional `pDec`) | Audited Native Nulls | Exact-Null `0pp` `pDec` | Absolute Beneficial Approval | Relative Retention (95% LCB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Symmetric 5% noise | SGM | 20% | 0.0% (1.5%) | 1.5% FWER | 439 | 0.10% | 28.7% | 46.5% (42.8%) |
| Symmetric 5% noise | SGM | 30% | 0.0% (1.5%) | 1.0% FWER | 748 | 0.07% | 29.6% | 48.0% (44.0%) |
| Symmetric 5% noise | SGM | 50% | 0.0% (1.5%) | 1.5% FWER | 1,671 | 0.10% | 26.7% | 43.3% (39.4%) |
| Symmetric 5% noise | PACE-ONS | 20% | 0.0% (1.5%) | 0.53% / 4.77% pDec | 440 | 0.70% | 31.0% | 39.0% (36.0%) |
| Symmetric 5% noise | PACE-ONS | 30% | 0.0% (1.5%) | 0.88% / 4.65% pDec | 753 | 1.17% | 34.6% | 43.5% (40.2%) |
| Symmetric 5% noise | PACE-ONS | 50% | 0.0% (1.5%) | 1.70% / 4.13% pDec | 1,645 | 2.27% | 40.3% | 50.7% (47.5%) |
| Candidate-biased 5% false passes | SGM | 20% | 0.0% (1.5%) | 14.5% FWER | 365 | 1.07% | 58.3% | 94.5% (90.2%) |
| Candidate-biased 5% false passes | SGM | 30% | 0.0% (1.5%) | 20.0% FWER | 622 | 1.60% | 65.1% | 105.5% (100.8%) |
| Candidate-biased 5% false passes | SGM | 50% | 0.0% (1.5%) | 25.5% FWER | 1,452 | 2.13% | 75.5% | 122.4% (117.2%) |
| Candidate-biased 5% false passes | PACE-ONS | 20% | 0.0% (1.5%) | 1.47% / 16.16% pDec | 365 | 1.97% | 58.4% | 73.5% (69.9%) |
| Candidate-biased 5% false passes | PACE-ONS | 30% | 0.5% (2.3%) | 2.45% / 15.63% pDec | 627 | 3.23% | 65.4% | 82.3% (78.7%) |
| Candidate-biased 5% false passes | PACE-ONS | 50% | 0.5% (2.3%) | 5.42% / 14.98% pDec | 1,449 | 7.20% | 78.0% | 98.1% (94.6%) |

## Table S4: Front-Loaded Slot Exhaustion and Uniform Random Auditing (`proxy_bias_20`, `q in {20%, 30%, 50%}`)

Front-loaded relative retention is paired against the matched baseline evaluated on the same front-loaded update orders (`540/1,000` for SGM; `775/1,000` for PACE-ONS).

| Policy Comparator | Gate | Audit Cap `q` | Harmful FWER (95% UCB) | Absolute Beneficial Approval | Relative Retention (95% LCB) |
|---|---|---:|---:|---:|---:|
| Front-loaded FCFS | SGM | 20% | 0.0% (1.5%) | 0.0% | 0.0% (0.0%) |
| Front-loaded FCFS | SGM | 30% | 0.0% (1.5%) | 12.1% | 22.4% (19.9%) |
| Front-loaded FCFS | SGM | 50% | 0.0% (1.5%) | 25.2% | 46.7% (43.0%) |
| Front-loaded FCFS | PACE-ONS | 20% | 0.0% (1.5%) | 0.0% | 0.0% (0.0%) |
| Front-loaded FCFS | PACE-ONS | 30% | 0.0% (1.5%) | 13.3% | 17.2% (15.3%) |
| Front-loaded FCFS | PACE-ONS | 50% | 0.0% (1.5%) | 33.4% | 43.1% (40.2%) |
| Front-loaded epoch rollover | SGM | 20% | 0.0% (1.5%) | 32.1% | 59.4% (54.8%) |
| Front-loaded epoch rollover | SGM | 30% | 0.0% (1.5%) | 36.4% | 67.4% (62.7%) |
| Front-loaded epoch rollover | SGM | 50% | 0.0% (1.5%) | 39.5% | 73.1% (67.8%) |
| Front-loaded epoch rollover | PACE-ONS | 20% | 0.0% (1.5%) | 32.5% | 41.9% (39.3%) |
| Front-loaded epoch rollover | PACE-ONS | 30% | 0.0% (1.5%) | 37.9% | 48.9% (46.0%) |
| Front-loaded epoch rollover | PACE-ONS | 50% | 0.0% (1.5%) | 49.1% | 63.4% (60.0%) |
| Uniform random audit | SGM | 20% | 0.0% (1.5%) | 14.9% | 24.1% (21.0%) |
| Uniform random audit | SGM | 30% | 0.0% (1.5%) | 21.7% | 35.2% (32.1%) |
| Uniform random audit | SGM | 50% | 0.0% (1.5%) | 34.9% | 56.6% (52.5%) |
| Uniform random audit | PACE-ONS | 20% | 0.0% (1.5%) | 15.3% | 19.2% (17.1%) |
| Uniform random audit | PACE-ONS | 30% | 0.0% (1.5%) | 24.9% | 31.3% (28.5%) |
| Uniform random audit | PACE-ONS | 50% | 0.5% (2.3%) | 38.3% | 48.2% (45.2%) |
