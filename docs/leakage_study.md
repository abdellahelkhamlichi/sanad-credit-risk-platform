# The column that predicts the past

`TermInMonths` is the strongest predictor in the SBA 7(a) file. It is also unusable. This note gives the evidence.

## Three signs

1. **Irregular terms.** Lenders write loans for whole years. Among loans approved before October 2016, 260,512 have a term that is a
   whole number of years, and 0.8% of them were charged off. The other 62,080 have terms such as 57 or 93 months, and 33% were charged off.
2. **Charge-offs after maturity.** 41% of charged-off loans were charged off after their recorded maturity. A loan written for ten years does
   not usually fail in year six and also mature in year four.
3. **Two versions of the same file.** An older public extract stops in 2014. Matching on approval date, state, amounts and industry links
   33,842 loans to the 2026 file. Of the 30,762 repaid loans, 0.1% have a different term. Six loans were charged off after 2014: all six have a
   different, shorter term in the new file, such as 300 months becoming 211 or 120 becoming 51.

Six loans is a small number, because the older file kept few live loans. The three signs point the same way, but the SBA data dictionary does not
document the update, so "updated after default" remains an inference.

## What it does to a model

Same LightGBM, same training years, same test years. Only the column changes.

| Test year from June | Without the term | With the term |
|---|---|---|
| 2019 | 0.705 | 0.963 |
| 2022 | 0.739 | 0.960 |
| 2024 | 0.740 | 0.960 |

An out-of-time split does not protect against this. The value was changed in the file itself, before anyone split it.

The usual tutorial design (finished loans only, random split) gives 0.657 without the term and 0.952 with it.

## What SANAD does

- `term_recorded` is listed in `features.FORBIDDEN`, with the reason.
- `test_term_never_changes_the_pd` checks that the API ignores it when scoring.
- The ECL engine uses it for live loans only, to schedule repayments on the reporting date.
- An irregular term on a loan past maturity is used as the stage 3 signal. It is current information on that date, not a view of the future.

Two other fields are excluded: `BankName` is the bank holding the loan today, not the one that granted it (documented by the SBA), and
the sale to the secondary market has no date.
