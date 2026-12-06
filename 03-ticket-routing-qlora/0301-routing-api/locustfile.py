"""03-ticket-routing-qlora/0301-routing-api/locustfile.py

Motivation
    Load-test the routing service with Locust. serve.py lets one request at
    a time use the GPU, so more simultaneous clients should mean longer
    waiting and no more tickets per second. Locust shows this as it happens:
    it ramps the number of simulated users up and reports requests per
    second and the distribution of response times, in a web page or in the
    terminal.

What it measures
    Each simulated user sends test tickets of project 03 to POST /route, one
    after another, without pausing. Locust reports two rows:
    - "POST /route": the time a client waited for its answer, which includes
      waiting for the GPU;
    - "MODEL generation": the time the model needed, taken from latency_ms in
      the answer of the service.
    The gap between the two rows is the time spent in the queue. An answer
    without three valid labels is counted as a failure.

    The model's time reaches Locust as a second kind of request, so the
    totals of Locust count every ticket twice: the RPS in the header of the
    web page, and the row "Aggregated". Read the two rows separately.

Usage
    python -m pip install -r requirements-dev.txt

    # web page at http://localhost:8089, choose users and ramp-up there
    python -m locust --host http://127.0.0.1:8000

    # no web page: 8 users, one more per second, two minutes, CSV files
    python -m locust --host http://127.0.0.1:8000 --headless \
        --users 8 --spawn-rate 1 --run-time 2m --csv results/locust
"""

import itertools
import json
from pathlib import Path

from locust import HttpUser, constant, task

TICKETS_FILE = Path(__file__).resolve().parent.parent / "data" / "test.jsonl"

with open(TICKETS_FILE, encoding="utf-8") as handle:
    TICKETS = [json.loads(line) for line in handle]
# All users draw from one endless stream, so they send different tickets.
STREAM = itertools.cycle({"subject": t.get("subject") or "", "body": t["body"]} for t in TICKETS)


class TicketSender(HttpUser):
    wait_time = constant(0)

    @task
    def route_ticket(self):
        with self.client.post("/route", json=next(STREAM), catch_response=True) as response:
            if response.status_code != 200:
                response.failure(f"status {response.status_code}")
                return
            answer = response.json()
            if not answer["valid"]:
                response.failure("answer without three valid labels")
            self.environment.events.request.fire(
                request_type="MODEL",
                name="generation",
                response_time=answer["latency_ms"],
                response_length=0,
                exception=None,
                context={},
            )
