-- Failure breakdown by type
-- How many failures each machine had, split by failure mode, with each mode's
-- share of that machine's failures.
-- Metabase question name suggestion: "Failure breakdown by type"  (bar: x=failure_type, y=events)

SELECT
    machine_id,
    COALESCE(failure_type, 'none')                            AS failure_type,
    COUNT(*)                                                  AS events,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (PARTITION BY machine_id), 2)
                                                             AS pct_of_machine
FROM sensor_readings
WHERE machine_failure
GROUP BY machine_id, failure_type
ORDER BY machine_id, events DESC;
