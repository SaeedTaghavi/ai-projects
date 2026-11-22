-- Live sensor monitor (all machines)
-- A real-time view of tool wear for EVERY machine, one colored line each.
-- Metabase question name suggestion: "Live Sensor Monitor"  (line: x=ts, y=tool_wear_min, one line per machine)
--
-- WHY THE SUBQUERY + LIMIT (read this):
-- Metabase returns at most 2000 rows per query. An unbounded `ORDER BY ts`
-- returns the FIRST 2000 rows — the OLDEST (the backfill) — so a live chart
-- looks frozen on ancient history. Here the inner query grabs the 1500 most
-- RECENT rows across all machines (ORDER BY ts DESC LIMIT 1500), and the outer
-- query re-sorts them ascending so each line draws cleanly left-to-right in
-- time. 1500 rows split across 3 machines is ~500 recent points each — plenty,
-- and safely under the cap. Re-runs on every auto-refresh, so it tracks "now".
--
-- machine_id stays in SELECT with no machine filter, so Metabase draws one
-- colored line per machine automatically.

SELECT ts, machine_id, tool_wear_min
FROM (
    SELECT ts, machine_id, tool_wear_min
    FROM sensor_readings
    ORDER BY ts DESC
    LIMIT 1500
) recent
ORDER BY ts;

-- Variations:
--   * Noisier, more obviously "alive": swap tool_wear_min for torque_nm or
--     rotational_speed_rpm (they jump every row).
--   * Single machine: see 04_tool_wear_trend.sql.
--   * Time-window instead of row-count (always last N minutes; raise/lower N to
--     stay under the 2000-row cap given ~5 rows/sec/machine):
--       SELECT ts, machine_id, tool_wear_min
--       FROM sensor_readings
--       WHERE ts > now() - interval '2 minutes'
--       ORDER BY ts;
