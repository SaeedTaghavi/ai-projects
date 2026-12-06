# 0301 · Ticket routing as an API

Project 03 fine-tunes a model and scores it. This sub-project puts that model
behind an HTTP endpoint: a ticket goes in, three labels come out.

Blog post: [Serving a fine-tuned model: a ticket-routing API and its load test](https://saeedtaghavi.xyz/blog/ticket-routing-api/)

```
POST /route
{"subject": "Invoice charged twice", "body": "My card was charged twice this month."}

{"type": "Incident", "queue": "Billing and Payments", "priority": "high",
 "valid": true, "raw_answer": "{...}", "latency_ms": 900}
```

The numbers in this example are an illustration, not a measured response.

## What it needs

- The environment of project 03, built as `../README.md` describes.
- A trained adapter in `../runs/n3000/adapter`. `../train.py` writes it.
- An NVIDIA GPU. The loaded model takes 2.0 GB of GPU memory.

## Setup

With the environment of project 03 active:

```bash
cd 03-ticket-routing-qlora/0301-routing-api
python -m pip install -r requirements.txt
```

## Run it

```bash
python -m uvicorn serve:app --host 127.0.0.1 --port 8000
```

The server is ready when it prints `loaded Qwen/Qwen2.5-3B-Instruct with ...`.
Loading takes some tens of seconds. Stop it with Ctrl+C.

In a second terminal:

```bash
curl -s http://127.0.0.1:8000/health

curl -s http://127.0.0.1:8000/route \
  -H "Content-Type: application/json" \
  -d '{"subject": "Invoice charged twice", "body": "My card was charged twice this month."}'
```

FastAPI also serves an interactive page at <http://127.0.0.1:8000/docs>, where
a ticket can be typed into a form.

To serve another adapter:

```bash
ROUTER_ADAPTER=../runs/n1000/adapter python -m uvicorn serve:app --port 8000
```

## Load test

Two tools, for two purposes. Both send the test tickets of project 03, so
they need `../data/test.jsonl`, which `../prepare_data.py` writes.

**A quick table.** `load_test.py` needs nothing but Python. It sends 24
tickets with 1, 2, 4 and 8 simultaneous clients and prints one row per level:

```bash
python load_test.py
```

**Locust.** `locustfile.py` ramps simulated users up and reports requests per
second and the distribution of response times, live.

```bash
python -m pip install -r requirements-dev.txt

# web page at http://localhost:8089
python -m locust --host http://127.0.0.1:8000

# or without the web page: 8 users for two minutes, results as CSV
python -m locust --host http://127.0.0.1:8000 --headless \
    --users 8 --spawn-rate 1 --run-time 2m --csv results/locust
```

Locust prints two rows that matter. `POST /route` is the time a client
waited. `MODEL generation` is the time the model needed, as the service
reports it. The gap between them is time spent waiting for the GPU.

The model's time reaches Locust as a second kind of request, so the totals
count every ticket twice. Ignore the row `Aggregated`, and halve the RPS in
the header of the web page.

Measured on an RTX 4070 under WSL 2, with the adapter trained on 3,000
tickets:

| Clients | Model time | Client time | Tickets per second |
|---:|---:|---:|---:|
| 1 | 1,498 ms | 1,499 ms | 0.65 |
| 2 | 1,483 ms | 2,980 ms | 0.66 |
| 4 | 1,452 ms | 5,817 ms | 0.68 |
| 8 | 1,442 ms | 11,514 ms | 0.68 |

The lock makes requests wait for each other, so more clients mean a longer
line and no more tickets per second.

## The response

| Field | Meaning |
|---|---|
| `type`, `queue`, `priority` | The labels, or `null` for a label the model invented or left out |
| `valid` | `true` when all three labels are from the allowed lists |
| `raw_answer` | The text the model wrote, before parsing |
| `latency_ms` | Time the model needed for this ticket, without waiting time |

A ticket with an empty body is rejected with status 422.

## How it works

`serve.py` imports the prompt, the parser and the model loader from project
03, so the service and the evaluation cannot drift apart. The model is loaded
once at start-up. A lock lets one request at a time use the GPU, and other
requests wait.

## Limits

This is a demonstration of serving a fine-tuned model. It is not a reliable
router. On the 500 test tickets of project 03, the adapter trained on 3,000
tickets gets the type right for 81.6 % of the tickets, the queue for 42.2 %
and all three labels for 18.8 %.

The service binds to `127.0.0.1` and has no authentication. Do not expose it
to a network as it is.
