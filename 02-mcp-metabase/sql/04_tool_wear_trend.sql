-- Tool wear trend (live, single machine)
-- Tool wear over time for one machine. You see a sawtooth: wear climbs, then
-- drops to 0 on a tool change. This version shows the LIVE tail of the stream.
-- Metabase question name suggestion: "Tool Wear Trend"  (line: x=ts, y=tool_wear_min)
--
-- WHY `ORDER BY ts DESC LIMIT 1000` (read this):
-- Metabase returns at most 2000 rows per query. An unbounded `ORDER BY ts`
-- returns the FIRST 2000 rows — the OLDEST (the backfill) — so the chart looks
-- frozen on old data. Ordering DESC and taking LIMIT 1000 grabs the 1000 most
-- RECENT rows instead, so the chart tracks "now" and stays under the cap.
-- (Metabase plots by the x-axis, so the line still draws left-to-right in time
-- even though the rows arrive newest-first. If your version ever draws the line
-- backwards, wrap it: SELECT * FROM (<this query>) r ORDER BY ts;)

SELECT
    ts,
    machine_id,
    tool_wear_min
FROM sensor_readings
WHERE machine_id = 'CNC-01'
ORDER BY ts DESC
LIMIT 1000;

-- Variations:
--   * Different machine: change 'CNC-01' to 'CNC-02' or 'PRESS-01'.
--   * Time-window instead of row-count (always last N minutes, point count
--     varies with stream rate):
--       WHERE machine_id = 'CNC-01' AND ts > now() - interval '5 minutes'
--       ORDER BY ts;
--   * All machines at once: see 06_live_sensor_monitor.sql.
