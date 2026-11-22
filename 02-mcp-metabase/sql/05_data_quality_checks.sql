-- Data-quality checks (functional validation)
-- Surfaces rows that are physically impossible or internally inconsistent.
-- A healthy dataset returns 0 for every issue. This is the functional
-- data-quality validation the job description asks for.
-- Metabase question name suggestion: "Data quality checks"  (table)

SELECT 'process colder than air'          AS issue, COUNT(*) AS rows
FROM sensor_readings WHERE process_temp_k < air_temp_k
UNION ALL
SELECT 'negative or zero torque',          COUNT(*)
FROM sensor_readings WHERE torque_nm <= 0
UNION ALL
SELECT 'speed out of plausible range',     COUNT(*)
FROM sensor_readings WHERE rotational_speed_rpm NOT BETWEEN 800 AND 2500
UNION ALL
SELECT 'part marked ok but not produced',  COUNT(*)
FROM sensor_readings WHERE part_ok IS NOT NULL AND NOT part_produced
UNION ALL
SELECT 'failure with no failure_type',     COUNT(*)
FROM sensor_readings WHERE machine_failure AND failure_type IS NULL;
