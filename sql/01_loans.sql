-- One row per disbursed loan. Fields that are overwritten after the outcome are renamed *_recorded
-- or dropped, so that nobody can use them as predictors by accident (see docs/leakage_study.md).
CREATE OR REPLACE TABLE loans AS
WITH raw AS (
    SELECT * FROM read_parquet($raw_glob, union_by_name = true)
), dedup AS (
    SELECT DISTINCT * FROM raw
), typed AS (
    SELECT
        CAST(approval_date AS DATE)                                   AS approval_date,
        CASE WHEN cause IN (1, 2)
             -- a handful of source rows are dated after the extract itself: capped at the extract date
             THEN least(CAST(approval_date + to_days(CAST(round(duration * 30.44) AS INTEGER)) AS DATE),
                        CAST(as_of AS DATE)) END                      AS exit_date,
        CAST(cause AS TINYINT)                                        AS cause,        -- 1 charge-off, 2 paid in full, 0 live
        GrossApproval                                                 AS amount,
        SBAGuaranteedApproval / GrossApproval                         AS guarantee_pct,
        JobsSupported                                                 AS jobs,
        CASE WHEN sector IN ('<N', '92') THEN 'Other' ELSE sector END AS sector,
        left(naics6, 4)                                               AS naics4,
        BorrState                                                     AS state,
        CASE WHEN age IN ('Startup') THEN 'Startup'
             WHEN age IN ('New (<1yr)', 'New (<=2yr)') THEN 'New'
             WHEN age = 'Acquisition' THEN 'Acquisition'
             WHEN age = 'Unknown' THEN 'Unknown'
             ELSE 'Existing' END                                      AS business_age,
        CASE WHEN proc = 'SBA Express Program' THEN 'Express'
             WHEN proc = 'Preferred Lenders Program' THEN 'Preferred'
             WHEN proc = '7a General' THEN 'General'
             WHEN proc = 'Small Loan Advantage Initiative' THEN 'Small loan'
             WHEN proc LIKE 'Community%' THEN 'Community'
             WHEN proc LIKE 'Patriot%' THEN 'Patriot'
             ELSE 'Other' END                                         AS program,
        CAST(franchise AS INTEGER)                                    AS franchise,
        TermInMonths                                                  AS term_recorded,  -- updated after default, see docs
        CASE WHEN cause = 1 THEN GrossChargeOffAmount END             AS loss_amount,
        CAST(as_of AS DATE)                                           AS data_as_of,
        duration
    FROM dedup
    WHERE LoanStatus <> 'COMMIT'                       -- approved, not yet disbursed
      AND NOT (LoanStatus = 'CHGOFF' AND cause <> 1)   -- charged off without a date
      AND duration >= 0
      AND GrossApproval > 0
)
SELECT row_number() OVER (ORDER BY approval_date, amount, state, naics4, jobs, guarantee_pct, program,
                          term_recorded, exit_date, loss_amount) AS loan_id,
       * EXCLUDE (duration)
FROM typed;
