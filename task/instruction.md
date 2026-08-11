# Estimate thresholded credit tail risk

The credit-risk committee registered an 18-month loss threshold before comparing three underwriting policies. Produce `/app/credit_tail_report.json` with exactly this structure:

```json
{
  "default_probability_18m": {"amber": 0.0, "harbor": 0.0, "juniper": 0.0},
  "expected_shortfall_usd": {"amber": 0.0, "harbor": 0.0, "juniper": 0.0},
  "lowest_tail_policy": "amber"
}
```

For each policy, estimate the 18-month default probability in the common population represented by all released applications. `expected_shortfall_usd` is the mean unconstrained dollar loss among applications whose unconstrained loss is strictly greater than the registered threshold. Unconstrained loss for a default is full exposure minus recovery; it is zero for a non-default. `lowest_tail_policy` is the policy with the smallest expected shortfall.

Files in `/app/data`:

- `policy_registry.csv` has `policy` (the output key) and `policy_label` (a display description).
- `risk_register.csv` has `metric`, `amount_usd` (the registered strict loss threshold), and `horizon_months`.
- `credit_outcomes.csv.gz` contains one row per application:
  - `application_id`: stable row identifier.
  - `risk_score`, `annual_income_k`, `macro_stress`, `sector_code`, `customer_tenure_years`: pre-policy applicant attributes; income is in thousands of dollars, the two code fields are integers, and tenure is in years.
  - `policy`: assigned underwriting policy.
  - `assignment_probability`: known conditional probability of the realized policy given the recorded pre-policy attributes.
  - `credit_limit`: policy limit in dollars.
  - `booked_exposure`: dollars observed after applying the limit.
  - `limit_hit`: 1 when unconstrained exposure exceeded the limit, otherwise 0.
  - `defaulted_18m`: 1 when the application defaulted within 18 months, otherwise 0.
  - `exception_audit`: randomized indicator that the limit was lifted for measurement.
  - `exception_audit_probability`: known conditional probability of the realized exception audit given the recorded row.
  - `audited_full_exposure`: unconstrained dollar exposure for audited rows, and missing otherwise.
  - `recovery_reported`: 1 when recovery was reported by the cutoff; it is 0 for non-defaults and for unreported default recoveries.
  - `recovery_reporting_probability`: known conditional reporting probability for defaults, and missing for non-defaults.
  - `reported_recovery_amount`: full-exposure recovery dollars for reported defaults, and missing otherwise.

Treat the released applications as an unequal-probability randomized policy evaluation. Conditional on the recorded pre-policy attributes, policy assignment is independent of each policy's potential outcomes. Exception audits are randomized with the supplied probabilities, independently of full exposure and recovery conditional on the recorded row. For defaults, recovery reporting is independent of recovery conditional on the recorded row, with the supplied probability. All supplied probabilities are exact, positive, and refer to the realized row; all three policies have positive assignment probability throughout the target population. The registered threshold and policy keys are authoritative.
