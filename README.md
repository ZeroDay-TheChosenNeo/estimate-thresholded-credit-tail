# Estimate Thresholded Credit Tail

A reproducible, programmatically verified data-science task about comparing underwriting policies when credit limits censor exposure, randomized exception audits reveal full exposure, and default recoveries are selectively reported.

## Task

The solver must produce policy-specific 18-month default probabilities and expected shortfall above a preregistered dollar threshold, standardized to a common applicant population. See [`task/instruction.md`](task/instruction.md) for the complete contract.

## Why it is difficult

The released table supports several stable but incompatible analyses. Raw policy groups inherit prognosis-dependent assignment; booked balances truncate the relevant exposure; complete exception audits are selected; and observed recoveries are a selected subset of defaults. The target tail mean is a ratio estimand, so both its membership and its loss values must refer to the same target population.

## Reproducibility and calibration

`task/build/generate.py` creates 420,000 released applications and an independent six-million-application Monte Carlo truth using a separate RNG stream. Gzip headers and NPZ member timestamps are fixed. `task/build/calibrate.py` reports two valid finite-sample routes and six plausible alternatives. The hidden verifier checks the JSON schema, all six estimates, and the policy choice.

The independent truth is:

| policy | default probability | expected shortfall | tail probability |
|---|---:|---:|---:|
| amber | 0.08559 | $23,948.53 | 0.02989 |
| harbor | 0.10407 | $25,677.58 | 0.04839 |
| juniper | 0.06220 | $21,923.19 | 0.01153 |

The released-sample identified estimate has maximum errors 0.00135 and $879.4, inside verifier bands of 0.006 and $1,000. The second valid normalization has maximum errors 0.00163 and $879.4. The nearest wrong complete-case route misses expected shortfall by $1,712.7; the unstandardized route misses default probability by 0.03138. The booked-exposure route misses expected shortfall by $10,807.6 and selects `amber`, while the true winner is `juniper` with a $2,025 lead over `amber`.

```bash
python3 task/build/generate.py
python3 task/build/calibrate.py
./scripts/run_task.sh task oracle
./scripts/run_task.sh task nop
```

The oracle run must write reward `1`; the no-solver run must write reward `0`.
