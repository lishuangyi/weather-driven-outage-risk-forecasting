-- Gold: what a forecaster could see at each issue time T (point-in-time view of the outage records).
--
-- A record is visible at T when it was observed by T (ts_s <= T) and published by T (src_s <= T).
-- Of the visible versions of an observation time the latest publication wins (ties: the later delivery row);
-- if that version is blank the observation is unavailable at T (an older value is NOT reused).
-- Only the 15-minute grid feeds the models. Look-back of this view: {{lookback_minutes}} minutes before T (at least
-- 24 h, the longest rolling window). Older records are reached by gold.visible_before_lookback below, so the latest
-- value and the lags do not depend on the look-back.
--
-- grain: one row per (county, issue time, observation time) with a usable value

CREATE OR REPLACE TABLE gold.visible_history AS
WITH issue_points AS (SELECT DISTINCT county, issue_s FROM silver.issues),
candidates AS (
    SELECT i.county, i.issue_s, o.ts_s, o.src_s, o.row_id, o.customers_out
    FROM issue_points i
    JOIN silver.outage_versions o
      ON o.county = i.county
     AND o.on_grid
     AND o.ts_s  <= i.issue_s                               -- observed by T
     AND o.src_s <= i.issue_s                               -- published by T
     AND o.ts_s  >= i.issue_s - {{lookback_minutes}} * 60
),
latest_version AS (
    SELECT * FROM candidates
    QUALIFY row_number() OVER (PARTITION BY county, issue_s, ts_s ORDER BY src_s DESC, row_id DESC) = 1
)
SELECT county, issue_s, ts_s, customers_out
FROM latest_version
WHERE customers_out IS NOT NULL;

-- Latest usable observation OLDER than the look-back, for the issues that need it (series with a long gap).
-- The latest value and the lags are as-of lookups over everything visible at T, as in the Python features
-- (features/history.py, OutageHistory.at): a record several days old still gives hist_latest_x, with its age. The
-- rolling windows (at most 24 h) only need the look-back view above. An issue needs this lookup only when its
-- look-back view has no usable observation at or before T - 24 h (the longest lag); then every lag probe without a
-- match in the view, and the latest value when the view is empty, resolve to this one observation. The join below is
-- restricted to those issues, so a normal series never widens the point-in-time join.
-- grain: one row per (county, issue time) that needs it and has such an observation
CREATE OR REPLACE TABLE gold.visible_before_lookback AS
WITH needs AS (
    SELECT i.county, i.issue_s
    FROM (SELECT DISTINCT county, issue_s FROM silver.issues) i
    WHERE NOT EXISTS (SELECT 1 FROM gold.visible_history v
                      WHERE v.county = i.county AND v.issue_s = i.issue_s AND v.ts_s <= i.issue_s - 86400)
),
candidates AS (
    SELECT n.county, n.issue_s, o.ts_s, o.src_s, o.row_id, o.customers_out
    FROM needs n
    JOIN silver.outage_versions o
      ON o.county = n.county
     AND o.on_grid
     AND o.src_s <= n.issue_s                               -- published by T
     AND o.ts_s  <  n.issue_s - {{lookback_minutes}} * 60   -- older than the look-back view
),
latest_version AS (
    SELECT * FROM candidates
    QUALIFY row_number() OVER (PARTITION BY county, issue_s, ts_s ORDER BY src_s DESC, row_id DESC) = 1
)
SELECT county, issue_s, arg_max(customers_out, ts_s) AS customers_out, max(ts_s) AS ts_s
FROM latest_version
WHERE customers_out IS NOT NULL
GROUP BY ALL;
