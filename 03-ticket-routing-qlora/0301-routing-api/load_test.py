"""03-ticket-routing-qlora/0301-routing-api/load_test.py

Motivation
    Measure how the routing service behaves when several clients call it at
    the same time. serve.py lets one request at a time use the GPU, so the
    expectation is: the time the model needs per ticket stays the same, the
    time a client waits grows with the number of clients, and the number of
    tickets per second does not grow. This test checks that expectation by
    sending the same test tickets at several levels of concurrency.

What it measures
    For each level of concurrency:
    - tickets per second over the whole batch;
    - model time: the median of latency_ms as reported by the service;
    - client time: the median and the maximum of the time between sending a
      request and receiving its answer, which includes waiting for the GPU;
    - how many answers had three valid labels, and how many requests failed.
    One request is sent first and reported on its own, because the first
    generation after start-up is slower than the following ones.

Usage
    python load_test.py
    python load_test.py --n 48 --levels 1 4 16
    python load_test.py --url http://127.0.0.1:8000
"""

import argparse
import json
import statistics
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

TICKETS = Path(__file__).resolve().parent.parent / "data" / "test.jsonl"


def read_tickets(n):
    with open(TICKETS, encoding="utf-8") as handle:
        rows = [json.loads(line) for _, line in zip(range(n), handle)]
    return [{"subject": r.get("subject") or "", "body": r["body"]} for r in rows]


def send(url, ticket):
    request = urllib.request.Request(
        f"{url}/route",
        data=json.dumps(ticket).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            answer = json.loads(response.read())
    except Exception as error:
        return {"error": repr(error), "client_ms": 1000 * (time.perf_counter() - t0)}
    answer["client_ms"] = 1000 * (time.perf_counter() - t0)
    return answer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--n", type=int, default=24, help="tickets per level of concurrency")
    ap.add_argument("--levels", type=int, nargs="+", default=[1, 2, 4, 8])
    args = ap.parse_args()

    tickets = read_tickets(args.n)

    first = send(args.url, tickets[0])
    if "error" in first:
        raise SystemExit(f"the service at {args.url} did not answer: {first['error']}")
    print(f"first request: model {first['latency_ms']} ms, client {first['client_ms']:.0f} ms")
    print()
    print(
        f"{'clients':>7} {'tickets':>8} {'tickets/s':>10} {'model ms':>9} "
        f"{'client ms':>10} {'max client ms':>14} {'valid':>6} {'failed':>7}"
    )

    for level in args.levels:
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=level) as pool:
            answers = list(pool.map(lambda ticket: send(args.url, ticket), tickets))
        seconds = time.perf_counter() - t0

        good = [a for a in answers if "error" not in a]
        if not good:
            print(f"{level:>7} {len(answers):>8}  every request failed: {answers[0]['error']}")
            continue
        print(
            f"{level:>7} {len(answers):>8} {len(answers) / seconds:>10.2f} "
            f"{statistics.median(a['latency_ms'] for a in good):>9.0f} "
            f"{statistics.median(a['client_ms'] for a in good):>10.0f} "
            f"{max(a['client_ms'] for a in good):>14.0f} "
            f"{sum(a['valid'] for a in good):>6} {len(answers) - len(good):>7}"
        )


if __name__ == "__main__":
    main()
