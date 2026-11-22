-- OEE by machine
-- OEE = Availability x Performance x Quality.
--   Availability = running time / planned time (planned = everything but idle)
--   Performance  = ideal output / actual output during running time
--   Quality      = good parts / total parts produced
-- Metabase question name suggestion: "OEE by machine"  (bar: x=machine_id, y=oee)

WITH base AS (
    SELECT
        machine_id,
        COUNT(*)                                                 AS cycles,
        COUNT(*) FILTER (WHERE state = 'running')                AS running,
        COUNT(*) FILTER (WHERE state <> 'idle')                  AS planned,
        COUNT(*) FILTER (WHERE part_produced)                    AS parts,
        COUNT(*) FILTER (WHERE part_ok)                          AS good_parts,
        SUM(actual_cycle_time_s)                                 AS actual_secs,
        SUM(CASE WHEN part_produced THEN ideal_cycle_time_s END) AS ideal_secs
    FROM sensor_readings
    GROUP BY machine_id
)
SELECT
    machine_id,
    ROUND((running::numeric    / NULLIF(planned, 0))::numeric, 3)     AS availability,
    ROUND((ideal_secs          / NULLIF(actual_secs, 0))::numeric, 3) AS performance,
    ROUND((good_parts::numeric / NULLIF(parts, 0))::numeric, 3)       AS quality,
    ROUND(
        (
            (running::numeric    / NULLIF(planned, 0)) *
            (ideal_secs          / NULLIF(actual_secs, 0)) *
            (good_parts::numeric / NULLIF(parts, 0))
        )::numeric,
    3)                                                                AS oee
FROM base
ORDER BY oee DESC;
