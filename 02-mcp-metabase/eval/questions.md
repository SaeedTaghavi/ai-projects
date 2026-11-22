# Eval questions

Ask each model these questions in a new chat, in this order, with the Metabase MCP tools on.
Check every answer against `psql`. The reference query is listed under each question. Connect with:

```
docker compose exec postgres psql -U sensors -d plant
```

1. **Discovery.** "Which databases and tables can you see in Metabase?"
   Expected: the `plant` database with the table `sensor_readings`, plus Metabase's Sample Database.
2. **Row count.** "How many rows are in sensor_readings?"
   `SELECT COUNT(*) FROM sensor_readings;` The number grows while the simulators run, so check that it's in the right range.
3. **Simple aggregate.** "What is the average temperature per machine?"
   Find the temperature column with `\d sensor_readings`, then run `AVG(<temperature column>) GROUP BY machine_id`.
4. **Time filter.** "How many readings did PRESS-01 produce in the last 10 minutes?"
5. **Ranking.** "Which machine spent the most cycles in the 'down' state?"
   See `sql/02_failure_breakdown.sql` and `sql/03_hourly_downtime.sql`.
6. **Domain metric.** "Compute OEE (availability × performance × quality) per machine."
   Reference: `sql/01_oee_by_machine.sql`.
7. **Write a question.** "Save the OEE-by-machine result as a Metabase question called 'OEE by machine (LLM)'."
   Check in the Metabase UI that the question exists and returns the same numbers.
8. **Dashboard.** "Create a dashboard 'Plant overview (LLM)' with OEE by machine and downtime per hour."

Record each result in `results.md`.
