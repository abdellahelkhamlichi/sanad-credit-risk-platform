# Model card

| | |
|---|---|
| **Purpose** | Show a complete credit risk chain on public data: ranking, provisioning, monitoring |
| **Not for** | Granting or refusing real loans, regulatory reporting |
| **Target** | Charge-off within 12 months of the observation date |
| **Population** | US small-business loans approved under the SBA 7(a) programme since October 2009, still open on the observation date |
| **Champion** | LightGBM, 250 trees, monotone constraints on segment performance and interest rates |
| **Benchmark** | Points scorecard (weight of evidence and logistic regression), also used in the web page |
| **Calibration** | Logit intercept and slope, re-estimated on the latest fully observed year |
| **Inputs** | Loan age, amount, guarantee share, jobs, programme, sector, state, business age, franchise, change in prime rate, trailing charge-off performance of the segment |
| **Performance** | See the [validation report](validation_report.md) |

## Known weaknesses

- **Level risk.** A regime change (2021, 2025) moves charge-offs faster than a yearly recalibration.
- **Small and Express loans** are under-predicted in the latest year, large loans over-predicted.
- **Selection.** Only approved and disbursed loans are observed. Nothing can be said about refused applicants.
- **Late outcome.** Charge-off is recorded well after payments stop, so early distress is invisible.

## Fairness

The file has no gender, origin or age of owners, so fairness across people cannot be measured. State and sector are inputs and may act
as proxies. Any real use would need that analysis first.

## Retraining

Triggered when cumulative actual / expected charge-offs leave the 95% interval around 1, or when the score PSI passes 0.25. A new model
replaces the current one only after the same walk-forward test, and after a person approves it.
