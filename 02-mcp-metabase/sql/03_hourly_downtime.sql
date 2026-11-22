-- Hourly downtime share
-- Percentage of cycles spent in the 'down' state, per machine, per hour.
-- Metabase question name suggestion: "Hourly downtime %"  (line: x=hour, y=pct_downtime)

SELECT
    date_trunc('hour', ts)                                    AS hour,
    machine_id,
    ROUND(100.0 * COUNT(*) FILTER (WHERE state = 'down') / COUNT(*), 1)
                                                             AS pct_downtime
FROM sensor_readings
GROUP BY 1, 2
ORDER BY 1;
