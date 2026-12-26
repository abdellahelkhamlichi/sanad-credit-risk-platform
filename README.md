# SANAD: a credit risk platform on 795,262 real loans

**[Open the interactive page](https://abdellahelkhamlichi.github.io/sanad-credit-risk-platform/)**

SANAD scores small-business loans, turns scores into IFRS 9 expected credit losses under four economic scenarios, and
checks every month whether the model still holds. It runs on public data from the US Small Business Administration.

**The finding that shaped it:** the loan term looks like the best predictor in this file, and public models use it. That
column appears to be updated after a loan goes bad. With it, AUC reaches 0.96. Without it, 0.73. SANAD keeps the honest number.
[How the leak was found](docs/leakage_study.md).

*Résumé en français : [README.fr.md](README.fr.md)*

## Results

<!-- results -->
| Question | Result |
|---|---|
| Data | 795,262 real loans, 41,031 charge-offs, 2009-2026 |
| Ranking, 11 out-of-time years | AUC 0.691 to 0.770, latest year 0.770 |
| Same model with the leaking column | AUC 0.96 instead of 0.73 (rejected) |
| Level, latest year | 1.24 actual / predicted charge-offs: the model under-predicts |
| Seven-year charge-offs, 2019 book | 19,175 predicted, 17,986 observed (37,769 if early repayment is ignored) |
| IFRS 9 ECL on the live book | $2.38bn on $135.7bn ($0.64bn after the SBA guarantee) |
| Monitoring replay, 12 months | 4,969 charge-offs for 4,046 expected: under-predicting |
<!-- /results -->

Full detail, including what does not work: [validation report](docs/validation_report.md).

## Run it

```bash
git clone https://github.com/abdellahelkhamlichi/sanad-credit-risk-platform && cd sanad-credit-risk-platform
docker compose up            # API on http://localhost:8000/docs, demo page on http://localhost:8080
```

Without Docker, and to rebuild everything from the source data (about 4 minutes on 2 cores):

```bash
pip install -e ".[dev]"
make all                     # download, verify hashes, train, validate, compute ECL, write report and site
make test
```

```bash
curl -s localhost:8000/v1/ecl -H 'content-type: application/json' -d '{"amount": 50000, "guarantee_pct": 0.5,
  "jobs": 3, "program": "Express", "sector": "48-49", "naics4": "4841", "state": "FL", "business_age": "New",
  "franchise": false, "approval_date": "2024-02-15", "term_months": 120}'
```

## How it works

```mermaid
flowchart LR
  A[SBA loan file<br>pinned by SHA-256] --> B[DuckDB warehouse<br>data contract]
  M[Unemployment, prime rate] --> C
  B --> C[Point-in-time features]
  C --> D[12-month PD<br>scorecard vs LightGBM]
  D --> E[Lifetime PD<br>competing risks]
  B --> S[Loss severity]
  E --> F[IFRS 9 engine<br>stages, scenarios, guarantee]
  S --> F
  M --> F
  D --> G[Monthly replay<br>drift, actual vs expected]
  D --> R[Model registry]
  F --> H[API and web page]
  G --> H
  R --> H
```

| Part | What to look at |
|---|---|
| Features as known on a given date | [`features.py`](src/sanad/features.py), [`sql/`](sql) |
| Test that rewrites the future and expects identical features | [`test_no_leakage.py`](tests/unit/test_no_leakage.py) |
| Walk-forward training, calibration and model selection | [`pd_model.py`](src/sanad/models/pd_model.py) |
| Lifetime PD with early repayment as a competing exit | [`lifetime.py`](src/sanad/models/lifetime.py) |
| ECL engine, with tests worked out by hand | [`ecl.py`](src/sanad/ifrs9/ecl.py), [`test_ecl.py`](tests/unit/test_ecl.py) |
| Every threshold and assumption in one file | [`configs/sanad.yaml`](configs/sanad.yaml) |
| An idea that was tested and rejected | [`segment_calibration.py`](experiments/segment_calibration.py) |

## Choices worth questioning

- **Charge-off, not 90 days past due.** The file has no payment history. Charge-off comes months later than a bank's default date.
- **Term excluded from the PD, used in the ECL.** On the reporting date the recorded term of a live loan is a fact, so using it
  to schedule repayments is fair. Training on it is not, because its past values are lost.
- **Unemployment is a stress input, not a forecast.** The link is strong in 2001-2011 and absent since 2012.
- **Monthly replay, not a live feed.** The SBA publishes quarterly. A daily job advances the simulated calendar by one month.
- **DuckDB and JSON files instead of PostgreSQL and MLflow.** One machine, 800,000 rows: fewer services, same guarantees
  (hashes, versions, manifest).

## Limits

No borrower income, credit score or days past due. Losses are before recoveries, which are not published. The portfolio is American:
IFRS 9 is a method exercise here, not a compliance claim. Not for real lending decisions.

## Data and licence

Loans: SBA 7(a) FOIA extract as of 2026-06-30, a US government work in the public domain, read from the harmonised copy in
[matthewgg22/SBA](https://github.com/matthewgg22/SBA) (MIT). Crisis years: quarterly aggregates from the older public SBA file
described by Li, Mickel and Taylor (2018). Macro series: BLS unemployment and Federal Reserve prime rate, through FRED.
Code: MIT. Not affiliated with or endorsed by the SBA.

Built by Abdellah El Khamlichi, MSc Finance, Actuarial Science and Data Science.
