-- The loan book as it stood on date t, with the outcome of the following 12 months.
-- y12 is NULL when those 12 months are not fully observed.
SELECT l.loan_id, l.approval_date, l.amount, l.guarantee_pct, l.jobs, l.sector, l.naics4, l.state,
       l.business_age, l.program, l.franchise,
       date_diff('day', l.approval_date, $t) / 30.44                            AS age_months,
       CASE WHEN $t + INTERVAL 12 MONTH > data_as_of THEN NULL
            WHEN l.cause = 1 AND l.exit_date <= $t + INTERVAL 12 MONTH THEN 1 ELSE 0 END AS y12,
       CASE WHEN l.cause = 1 AND l.exit_date <= $t + INTERVAL 12 MONTH THEN l.loss_amount ELSE 0 END AS loss12
FROM loans l
WHERE l.approval_date <= $t AND (l.exit_date IS NULL OR l.exit_date > $t)
ORDER BY l.loan_id
