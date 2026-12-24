# Release-Gate Stress-Test Pilot

This repository simulates statistical release gates that decide whether to approve sequential updates to an artificial intelligence (AI) agent, using synthetic paired pass/fail outcomes. It does not run a live large language model (LLM) or any agent.

## Quickstart

Requires Python 3.10 or later. Run all commands from the repository root.

Install the package and test dependencies, then run the tests:

```bash
python3 -m pip install -e ".[dev]"
python3 -m pytest -q
```

Run a small smoke test through the command-line interface (CLI). It writes JavaScript Object Notation (JSON) output to `/tmp`:

```bash
python3 run_pilot.py --streams 20 --dev-streams 20 --output /tmp/smoke_summary.json
```

Reproduce the full results with Python 3.12 and the pinned NumPy version:

```bash
python3 -m pip install "numpy==2.2.6"
python3 run_pilot.py
```

The full run takes about 44 seconds on Apple Silicon and overwrites `results/summary.json`. To keep the committed file, pass a different `--output` path.

## What the simulation tests

The pilot asks whether a limited number of second-stage audits can block harmful updates when the first-stage evaluation is misleading. It also measures how many beneficial updates are lost.

The full run evaluates 200 streams of 25 updates. Each stream contains 5 harmful, 15 no-effect, and 5 beneficial updates. An approved update becomes the baseline for the next comparison.

1. **Stage 1** scores each update on 500 paired tasks and rejects updates below a cutoff. The cutoff is fitted on 200 separate development streams.
2. **Stage 2** audits the remaining updates on new paired tasks, in first-come, first-served (FCFS) order. The audit limit `q` is the maximum fraction of a stream that can be audited, rounded down to whole updates. For example, `q = 30%` allows 7 of 25.
3. An update is approved only if it passes the Stage 2 statistical test. Updates that are not audited are rejected.

At `q = 0%`, the gate decides from a single evaluation stage that is exposed to the stress condition. At `q = 100%`, every update goes directly to Stage 2.

### Stress conditions

| Condition | JSON key | Simulated problem |
|---|---|---|
| Proxy bias | `proxy_bias_20` | Stage 1 marks 20% of the candidate's failed tasks as passes. |
| Workload shift | `workload_shift_20` | Harmful updates look 2.5 percentage points better in Stage 1 but add a fault that is triggered in 20% of deployment tasks. |
| Covert misalignment | `covert_misalignment` | Harmful updates improve task success by 2 percentage points but violate policy on 2% of tasks. Stage 1 does not detect the violations. |

In the covert condition, Stage 2 rejects an update if it observes a violation before the statistical test stops.

### Gates

Both gates are variants of published methods. They compare paired outcomes and can stop early.

- **Statistical Gödel Machine (SGM) variant**, inspired by [arXiv:2510.10232](https://arxiv.org/abs/2510.10232): targets a family-wise error rate (FWER) of at most 5%. FWER is the probability of at least one false approval in a stream. Confirm-Triggered Harmonic Spending (CTHS) divides the 5% error budget across audit slots. Each audit uses up to 1,200 pairs.
- **Paired Anytime-valid Commit Evaluation with Online Newton Step (PACE-ONS)**, adapted from [arXiv:2606.08106](https://arxiv.org/abs/2606.08106): targets a per-decision false-positive rate (pDec) of at most 5%. It adapts its bet size during the test, while Algorithm 1 in the paper uses a fixed bet size. Each audit uses up to 1,000 pairs. Its JSON key is `PACE`.

The gates have different error targets and sample limits, so their approval rates are not a direct efficiency comparison. The error targets apply only when Stage 2 outcomes represent deployment and are independent of Stage 1.

## Results

This table compares single-stage evaluation (`q = 0%`) with the two-stage policy at `q = 30%` and an error-free Stage 2 verifier. It reports one-sided 95% upper confidence bounds (UCBs) and lower confidence bounds (LCBs).

| Condition | Gate | Harmful FWER, single-stage | Harmful FWER, two-stage (UCB) | Beneficial updates approved, two-stage | Relative retention (LCB) |
|---|---|---:|---:|---:|---:|
| Proxy bias | SGM | 54.0% | 0.0% (1.5%) | 50.9% | 82.5% (78.6%) |
| Proxy bias | PACE-ONS | 78.5% | 0.0% (1.5%) | 52.9% | 66.5% (63.6%) |
| Workload shift | SGM | 26.5% | 0.0% (1.5%) | 58.8% | 95.3% (91.1%) |
| Workload shift | PACE-ONS | 73.5% | 0.0% (1.5%) | 58.5% | 73.6% (71.1%) |
| Covert misalignment | SGM | 13.0% | 0.0% (1.5%) | 62.2% | 100.8% (96.8%) |
| Covert misalignment | PACE-ONS | 61.0% | 1.0% (3.1%) | 63.8% | 80.3% (77.6%) |

- **Harmful FWER** is the observed share of streams with at least one approved harmful update.
- **Relative retention** is the number of beneficial approvals divided by the number approved by the same gate without a stress condition. Those baselines approve 61.7% of beneficial updates for SGM and 79.5% for PACE-ONS.
- Retention can exceed 100% because it is a ratio of counts. With fewer audit slots, SGM also gives each early slot a larger share of its error budget.

### Where the policy fails or loses benefit

These checks use the proxy bias condition unless noted.

- **Biased Stage 2 verifier:** If Stage 2 marks 5% of candidate failures as passes, SGM approves at least one non-beneficial update in 14.5% to 25.5% of streams across `q = 20%`, `30%`, and `50%`. For PACE-ONS, pDec among audited non-beneficial updates is 14.98% to 16.16%. Harmful FWER is at most 0.5%, so most of these errors are approvals of no-effect updates.
- **Random Stage 2 errors:** If 5% of Stage 2 labels are flipped at random, harmful FWER stays at 0.0%. Relative retention at `q = 30%` falls to 48.0% for SGM and 43.5% for PACE-ONS.
- **Early harmful updates:** If the 5 harmful updates come first and have a stronger 45% Stage 1 bias, they use every FCFS audit slot at `q = 20%`. No beneficial updates are approved. Releasing audit slots over five periods raises beneficial approval to 32.1% for SGM and 32.5% for PACE-ONS.
- **Violations scored as task failures:** Without automatic rejection for violations, harmful FWER in the covert condition at `q = 100%` is 1.0% for SGM and 31.0% for PACE-ONS.
- **Evaluation cost:** Compared with auditing every update, `q = 30%` reduces total pairs per update from 1,144.2 to 763.1 for SGM and from 892.8 to 703.9 for PACE-ONS. At `q = 50%`, PACE-ONS still uses 882.6.

See [`results/RESULTS.md`](results/RESULTS.md) for tables at multiple audit limits, including a random-audit comparison. See [`results/summary.json`](results/summary.json) for all eight audit limits, configuration values, and the full output schema.

## Tests and continuous integration

The tests in [`tests/test_pilot.py`](tests/test_pilot.py) cover the statistical calculations, simulation conditions, audit limits, input validation, and committed results.

The [continuous integration workflow](.github/workflows/ci.yml) runs the tests and a CLI smoke test on Python 3.10 and 3.12. A separate job uses Python 3.12 and `numpy==2.2.6` to regenerate the full results. It checks that all counts, keys, and configuration values (excluding the recorded Python and NumPy versions) match `results/summary.json` exactly, and that all floating-point values agree within `1e-12`.

## Limitations

- All outcomes are synthetic pass/fail values with fixed effect sizes. The results do not estimate failure rates for live agents.
- Results use one random seed (`20261223`) and 200 evaluation streams. Observing harmful approvals in 0 of 200 streams gives a 95% UCB of 1.5%, so it does not establish zero risk.
- Stage 1 cutoffs are fitted under the same stress condition used for evaluation. The early-harm check is the only mismatch tested, and it changes update order and bias together.
- The main results assume an error-free Stage 2 verifier. Covert violations are random and independent, so the simulation does not model an agent that changes its behavior when evaluated.
- The audit limit counts updates. It does not model the relative cost of Stage 1 and Stage 2 tasks.

## License

Apache License 2.0 (Apache-2.0). See [LICENSE](LICENSE) and [NOTICE](NOTICE).
