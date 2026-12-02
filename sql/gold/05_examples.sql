-- Gold: one model-ready row per (task, county, issue, target).
--   gold.features  every feature known at the issue time, no label: the prediction input of the reference model
--   gold.examples  the same rows with the final label (truth_x; NULL when the truth is unavailable): the training table
--                  of outage_forecast.training.reference; a training cut-off C replaces the label by gold.labels_as_of(C)
CREATE OR REPLACE TABLE gold.features AS
SELECT k.task, k.county, k.issue_s, k.target_s,
       -- forecast set-up and calendar (UTC; the county index lets the trees learn local time and climate)
       (k.target_s - k.issue_s) / 60                                    AS lead_minutes,
       sin(2 * pi() * (k.target_s % 86400) / 86400)                     AS target_hour_sin,
       cos(2 * pi() * (k.target_s % 86400) / 86400)                     AS target_hour_cos,
       sin(2 * pi() * dayofyear(to_timestamp(k.target_s)) / 365.25)     AS day_sin,
       cos(2 * pi() * dayofyear(to_timestamp(k.target_s)) / 365.25)     AS day_cos,
       rc.county_index,
       ln(c.total_customers)                                            AS log_customers,
       h.* EXCLUDE (task, county, issue_s, issue_time),
       w.* EXCLUDE (county, issue_s, valid_s),
       r.* EXCLUDE (county, issue_s)
FROM gold.forecast_keys k
JOIN silver.customers c USING (county)
JOIN ref.counties rc USING (county)
JOIN gold.history_features h USING (task, county, issue_s)
LEFT JOIN gold.weather_as_of w USING (county, issue_s, valid_s)
LEFT JOIN gold.radar_as_of r USING (county, issue_s)
ORDER BY k.task, k.county, k.issue_s, k.target_s;

CREATE OR REPLACE TABLE gold.examples AS
WITH labels AS (
    SELECT task, county, issue_s, target_s, any_value(truth_x) AS truth_x, max(truth_published_s) AS truth_published_s
    FROM gold.labels GROUP BY ALL
)
SELECT f.*,
       l.truth_x,
       l.truth_published_s                                              -- label metadata, never a feature
FROM gold.features f
LEFT JOIN labels l USING (task, county, issue_s, target_s)
ORDER BY f.task, f.county, f.issue_s, f.target_s;
