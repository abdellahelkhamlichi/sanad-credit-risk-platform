-- Trailing charge-off performance of a segment as it was known on date t, relative to the whole portfolio.
-- Shrunk standardised ratio: (events + k) / (exposure * portfolio_rate + k). Uses only events dated <= t.
WITH base AS (
    SELECT {seg} AS seg,
           count(*)                                                                      AS exposure,
           count(*) FILTER (WHERE cause = 1 AND exit_date <= $t)                          AS events
    FROM loans
    WHERE approval_date <= $t0 AND (exit_date IS NULL OR exit_date > $t0)
    GROUP BY 1
), p AS (SELECT sum(events)::DOUBLE / sum(exposure) AS rate FROM base)
SELECT seg, (events + $k) / (exposure * coalesce(rate, 0) + $k) AS smr
FROM base, p
