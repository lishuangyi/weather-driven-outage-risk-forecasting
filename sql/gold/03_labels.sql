-- Gold: the truth of every request (what actually happened), as known at a cut-off C or finally.
--
-- Value of an observation time as of C: of the versions published before C (src_s < C), the latest published one
-- (ties: later delivery row); all records, including records between 15-minute grid times; blank = unavailable, and
-- a blank latest version before C stays unavailable (an older value is NOT reused). x = customers out / customers served.
--   Task A target T: mean of x at T-45, T-30, T-15 and T min; NULL if any of the four is unavailable,
--                    NaN (invalid, excluded from scoring) if any lies outside [0, 1].
--   Task B target T: x at T when the series has a record at T published before C (native 5-minute data),
--                    otherwise the 15-minute value at floor(T / 15 min) (last value held within its interval).
-- The order matters: versions are filtered on C first, then the version is chosen, then the label rule is applied.
-- Filtering the final labels afterwards (the earlier implementation) let a revision published after C change which
-- training examples exist before C.
--
-- gold.labels_as_of(C)  labels as a forecaster training before C could have built them (development folds)
-- gold.labels           final truth = labels_as_of(+infinity), for the locked retrospective replay and scoring
-- truth_published_s: when the versions behind a label were published (the latest of them); < C by construction.

-- grain: one row per (county, observation time): the version that counts as of the cut-off
CREATE OR REPLACE MACRO gold.outages_as_of(cutoff_s) AS TABLE
SELECT o.county, o.ts_s, o.src_s, o.customers_out / c.total_customers AS x
FROM silver.outage_versions o JOIN silver.customers c USING (county)
WHERE o.src_s < cutoff_s
QUALIFY row_number() OVER (PARTITION BY o.county, o.ts_s ORDER BY o.src_s DESC, o.row_id DESC) = 1;

-- grain: one row per request
CREATE OR REPLACE MACRO gold.labels_as_of(cutoff_s) AS TABLE
WITH v AS (SELECT * FROM gold.outages_as_of(cutoff_s)),
a AS (
    SELECT r.row_id, x45.x AS x45, x30.x AS x30, x15.x AS x15, x0.x AS x0,
           greatest(x45.src_s, x30.src_s, x15.src_s, x0.src_s) AS published_s
    FROM silver.requests r
    LEFT JOIN v x45 ON x45.county = r.county AND x45.ts_s = r.target_s - 2700
    LEFT JOIN v x30 ON x30.county = r.county AND x30.ts_s = r.target_s - 1800
    LEFT JOIN v x15 ON x15.county = r.county AND x15.ts_s = r.target_s - 900
    LEFT JOIN v x0  ON x0.county  = r.county AND x0.ts_s  = r.target_s
    WHERE r.task = 'A'
),
b AS (
    SELECT r.row_id, at_t.ts_s IS NOT NULL AS truth_at_t,
           CASE WHEN at_t.ts_s IS NOT NULL THEN at_t.x ELSE floor15.x END AS truth,
           CASE WHEN at_t.ts_s IS NOT NULL THEN at_t.src_s ELSE floor15.src_s END AS published_s
    FROM silver.requests r
    LEFT JOIN v at_t    ON at_t.county = r.county    AND at_t.ts_s = r.target_s
    LEFT JOIN v floor15 ON floor15.county = r.county AND floor15.ts_s = floor(r.target_s / 900) * 900
    WHERE r.task = 'B'
)
SELECT r.row_id, r.task, r.arch, r.county, r.issue_s, r.target_s, r.issue_time, r.target_time,
       (r.target_s - r.issue_s) / 60 AS lead_minutes,
       CASE WHEN r.task = 'A' THEN
                CASE WHEN a.x45 IS NULL OR a.x30 IS NULL OR a.x15 IS NULL OR a.x0 IS NULL THEN NULL
                     WHEN a.x45 BETWEEN 0 AND 1 AND a.x30 BETWEEN 0 AND 1 AND a.x15 BETWEEN 0 AND 1 AND a.x0 BETWEEN 0 AND 1
                          THEN (a.x45 + a.x30 + a.x15 + a.x0) / 4
                     ELSE 'NaN'::DOUBLE END
            ELSE b.truth END                       AS truth_x,
       CASE WHEN r.task = 'A' THEN a.published_s ELSE b.published_s END AS truth_published_s,
       b.truth_at_t
FROM silver.requests r
LEFT JOIN a USING (row_id)
LEFT JOIN b USING (row_id);

-- final truth (no cut-off)
CREATE OR REPLACE TABLE gold.final_outages AS SELECT * FROM gold.outages_as_of('Infinity'::DOUBLE);
CREATE OR REPLACE TABLE gold.labels AS SELECT * FROM gold.labels_as_of('Infinity'::DOUBLE);
