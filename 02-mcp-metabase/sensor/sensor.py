#!/usr/bin/env python3
"""
Synthetic industrial machine / sensor simulator.

Emits one row per production cycle into a Postgres table, mimicking the
telemetry you would capture from a PLC / OT system on a plant floor.

The SAME image is reused for every "machine": the Dockerfile ENTRYPOINT runs
this script, and CMD (overridden per service in docker-compose) supplies the
arguments that make each machine behave differently. So one build, many
machines.

Columns are modelled on the well-known AI4I 2020 predictive-maintenance
dataset (air/process temperature, rotational speed, torque, tool wear, and
five failure modes), plus a few extra fields that make OEE
(Availability x Performance x Quality) computable downstream in SQL / Metabase.

Every parameter can be set either as a CLI flag or an environment variable;
the CLI flag wins if both are given. DB connection comes from the standard
libpq env vars (PGHOST, PGPORT, PGDATABASE, PGUSER, PGPASSWORD).
"""

import argparse
import math
import os
import random
import signal
import sys
import time
from datetime import datetime, timedelta, timezone

import psycopg2
from psycopg2.extras import execute_values

TABLE = "sensor_readings"

DDL = f"""
CREATE TABLE IF NOT EXISTS {TABLE} (
    id                   BIGSERIAL PRIMARY KEY,
    ts                   TIMESTAMPTZ      NOT NULL,
    machine_id           TEXT             NOT NULL,
    machine_type         TEXT             NOT NULL,   -- L / M / H (low/med/high quality variant)
    state                TEXT             NOT NULL,   -- running / idle / down
    air_temp_k           DOUBLE PRECISION,
    process_temp_k       DOUBLE PRECISION,
    rotational_speed_rpm INTEGER,
    torque_nm            DOUBLE PRECISION,
    tool_wear_min        INTEGER,
    ideal_cycle_time_s   DOUBLE PRECISION,
    actual_cycle_time_s  DOUBLE PRECISION,
    part_produced        BOOLEAN          NOT NULL DEFAULT FALSE,
    part_ok              BOOLEAN,
    machine_failure      BOOLEAN          NOT NULL DEFAULT FALSE,
    failure_type         TEXT                                       -- TWF/HDF/PWF/OSF/RNF or NULL
);
CREATE INDEX IF NOT EXISTS idx_{TABLE}_machine_ts ON {TABLE} (machine_id, ts);
"""

INSERT = f"""
INSERT INTO {TABLE}
    (ts, machine_id, machine_type, state, air_temp_k, process_temp_k,
     rotational_speed_rpm, torque_nm, tool_wear_min, ideal_cycle_time_s,
     actual_cycle_time_s, part_produced, part_ok, machine_failure, failure_type)
VALUES %s
"""

# Overstrain (tool_wear * torque) thresholds differ by product variant, as in AI4I.
OSF_THRESHOLD = {"L": 11000, "M": 12000, "H": 13000}


def env_or(default, name, cast=str):
    """Read an env var if present, else return default, applying a cast."""
    val = os.environ.get(name)
    return cast(val) if val is not None else default


def parse_args():
    p = argparse.ArgumentParser(description="Synthetic plant sensor -> Postgres")
    p.add_argument("--machine-id", default=env_or("M-00", "MACHINE_ID"))
    p.add_argument("--machine-type", default=env_or("L", "MACHINE_TYPE"),
                   choices=["L", "M", "H"])
    p.add_argument("--interval", type=float,
                   default=env_or(2.0, "INTERVAL", float),
                   help="seconds of real-time wait between live cycles (0 = as fast as possible)")
    p.add_argument("--ideal-cycle-time", type=float,
                   default=env_or(30.0, "IDEAL_CYCLE_TIME", float),
                   help="ideal seconds to make one part (for OEE performance)")
    p.add_argument("--down-prob", type=float,
                   default=env_or(0.02, "DOWN_PROB", float),
                   help="per-cycle probability of an unplanned stop")
    p.add_argument("--idle-prob", type=float,
                   default=env_or(0.05, "IDLE_PROB", float),
                   help="per-cycle probability of being idle (planned, no part)")
    p.add_argument("--defect-prob", type=float,
                   default=env_or(0.03, "DEFECT_PROB", float),
                   help="baseline probability a produced part is bad")
    p.add_argument("--backfill", type=int,
                   default=env_or(0, "BACKFILL", int),
                   help="insert N historical cycles immediately before going live")
    p.add_argument("--seed", type=int, default=env_or(None, "SEED",
                   lambda v: int(v) if v is not None else None))
    return p.parse_args()


def connect():
    """Connect to Postgres, retrying until it is ready (containers start out of order)."""
    host = os.environ.get("PGHOST", "localhost")
    for attempt in range(60):
        try:
            conn = psycopg2.connect(
                host=host,
                port=os.environ.get("PGPORT", "5432"),
                dbname=os.environ.get("PGDATABASE", "plant"),
                user=os.environ.get("PGUSER", "sensors"),
                password=os.environ.get("PGPASSWORD", "sensors_pw"),
            )
            conn.autocommit = True
            print(f"[{datetime.now():%H:%M:%S}] connected to Postgres at {host}", flush=True)
            return conn
        except psycopg2.OperationalError as e:
            print(f"waiting for Postgres ({attempt + 1}/60): {e}", flush=True)
            time.sleep(2)
    print("could not connect to Postgres, giving up", file=sys.stderr)
    sys.exit(1)


def simulate_cycle(state, args, rng, ts):
    """
    Produce one telemetry row (as a tuple matching INSERT column order) and
    mutate `state` (tool wear / downtime counter) in place.
    """
    mtype = args.machine_type

    # --- Decide machine state -------------------------------------------------
    if state["down_left"] > 0:
        machine_state = "down"
        state["down_left"] -= 1
    elif rng.random() < args.down_prob:
        machine_state = "down"
        state["down_left"] = rng.randint(2, 8)  # stays down a few cycles
    elif rng.random() < args.idle_prob:
        machine_state = "idle"
    else:
        machine_state = "running"

    # --- Telemetry (AI4I-style) ----------------------------------------------
    air_temp = 300.0 + rng.gauss(0, 1.0)                 # K, ~ ambient
    process_temp = air_temp + 10.0 + rng.gauss(0, 1.0)   # K, always a bit hotter

    base_speed = {"L": 1400, "M": 1500, "H": 1600}[mtype]
    rotational_speed = int(base_speed + rng.gauss(0, 80))
    # torque is loosely inverse to speed plus noise
    torque = max(3.0, 40.0 - (rotational_speed - base_speed) * 0.01 + rng.gauss(0, 8))

    if machine_state == "running":
        state["tool_wear"] += rng.randint(1, 3)
    # tool change resets wear and forces a short stop
    if state["tool_wear"] > 220 and rng.random() < 0.5:
        state["tool_wear"] = 0
        state["down_left"] = max(state["down_left"], rng.randint(1, 3))

    tool_wear = state["tool_wear"]

    # --- Failure logic (simplified AI4I conditions) ---------------------------
    failure_type = None
    # Heat dissipation failure
    if (process_temp - air_temp) < 8.6 and rotational_speed < 1380:
        failure_type = "HDF"
    # Power failure: mechanical power outside a safe band
    power_w = torque * rotational_speed * 2 * math.pi / 60.0
    if power_w < 3500 or power_w > 9000:
        failure_type = failure_type or "PWF"
    # Overstrain failure
    if tool_wear * torque > OSF_THRESHOLD[mtype]:
        failure_type = failure_type or "OSF"
    # Tool wear failure window
    if 200 <= tool_wear <= 240 and rng.random() < 0.10:
        failure_type = failure_type or "TWF"
    # Random failure
    if rng.random() < 0.001:
        failure_type = failure_type or "RNF"

    machine_failure = failure_type is not None
    if machine_failure:
        # a real failure takes the machine down
        machine_state = "down"
        state["down_left"] = max(state["down_left"], rng.randint(3, 10))

    # --- Production outcome ----------------------------------------------------
    part_produced = machine_state == "running"
    part_ok = None
    actual_cycle = None
    if part_produced:
        # performance loss: sometimes the cycle runs slow
        slow_factor = 1.0 + max(0.0, rng.gauss(0.05, 0.15))
        actual_cycle = round(args.ideal_cycle_time * slow_factor, 2)
        # quality: defects more likely with high wear / extreme torque
        defect_p = args.defect_prob + tool_wear * 0.0003 + max(0, torque - 60) * 0.01
        part_ok = rng.random() > min(0.6, defect_p)

    return (
        ts,
        args.machine_id,
        mtype,
        machine_state,
        round(air_temp, 2),
        round(process_temp, 2),
        rotational_speed,
        round(torque, 2),
        tool_wear,
        args.ideal_cycle_time,
        actual_cycle,
        part_produced,
        part_ok,
        machine_failure,
        failure_type,
    )


def main():
    args = parse_args()
    rng = random.Random(args.seed)
    conn = connect()
    cur = conn.cursor()
    cur.execute(DDL)

    state = {"tool_wear": 0, "down_left": 0}

    # graceful shutdown so `docker compose down` is clean
    stop = {"flag": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(flag=True))
    signal.signal(signal.SIGINT, lambda *_: stop.update(flag=True))

    # --- Backfill: insert history so dashboards have data immediately ---------
    if args.backfill > 0:
        step = timedelta(seconds=args.ideal_cycle_time or 30)
        start = datetime.now(timezone.utc) - step * args.backfill
        rows = []
        for i in range(args.backfill):
            ts = start + step * i
            rows.append(simulate_cycle(state, args, rng, ts))
        execute_values(cur, INSERT, rows)
        print(f"[{args.machine_id}] backfilled {args.backfill} cycles", flush=True)

    # --- Live stream ----------------------------------------------------------
    print(f"[{args.machine_id}] streaming live every {args.interval}s "
          f"(type {args.machine_type})", flush=True)
    n = 0
    while not stop["flag"]:
        ts = datetime.now(timezone.utc)
        row = simulate_cycle(state, args, rng, ts)
        execute_values(cur, INSERT, [row])
        n += 1
        if n % 10 == 0:
            print(f"[{args.machine_id}] {n} live cycles, "
                  f"state={row[3]} wear={row[8]}", flush=True)
        if args.interval > 0:
            time.sleep(args.interval)

    print(f"[{args.machine_id}] stopping after {n} live cycles", flush=True)
    cur.close()
    conn.close()


if __name__ == "__main__":
    main()
