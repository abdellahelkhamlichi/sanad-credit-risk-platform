# Data dictionary

## Table `loans` (one row per disbursed loan)

| Column | Meaning | Usable as a predictor? |
|---|---|---|
| `loan_id` | Row number after sorting; the source has no identifier | no |
| `approval_date` | Approval date | through loan age |
| `exit_date`, `cause` | End date and reason: 1 charge-off, 2 paid in full, 0 still open | **outcome** |
| `amount` | Approved amount, USD | yes |
| `guarantee_pct` | SBA-guaranteed share | yes |
| `jobs` | Jobs supported, as declared | yes |
| `sector`, `naics4` | Industry, 2 and 4 digits | yes |
| `state` | Borrower state | through segment performance |
| `business_age` | Startup, New, Existing, Acquisition, Unknown | yes |
| `program` | Express, Preferred, General, Small loan, Community, Patriot, Other | yes |
| `franchise` | 1 if a franchise code is present | yes |
| `term_recorded` | Term in months **as recorded today** | **no**, see [leakage study](leakage_study.md) |
| `loss_amount` | Gross charge-off, USD, before recoveries | **outcome** |

Removed at load, from 817,241 source rows: 21,123 approved but undisbursed loans, 837 exact duplicates (some may be genuine twin loans),
15 charge-offs with no date and 4 loans that end before they start. In 31 loans the exit date falls after the extract and is capped at the extract date.

## Features computed on date t

| Feature | Definition |
|---|---|
| `age_months` | t minus approval date |
| `prime_change` | Prime rate at t minus prime rate at approval |
| `smr_sector`, `smr_state`, `smr_program`, `smr_vintage` | Charge-offs of the segment over the last 12 months relative to the whole book, shrunk with 20 expected events |
| `smr_naics4` | The same over 36 months, for the detailed industry |

## Reference tables

- `macro_monthly.csv`: US unemployment (UNRATE) and prime rate. October 2025 unemployment was never published; it is interpolated and flagged.
- `crisis_exposure.csv`: loans at risk and charge-offs by quarter and age, 1999-2011. Built by `scripts/build_crisis_index.py`.
