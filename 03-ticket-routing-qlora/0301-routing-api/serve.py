"""03-ticket-routing-qlora/0301-routing-api/serve.py

Motivation
    Turn the fine-tuned ticket router of project 03 into a service. The base
    model and one LoRA adapter are loaded once, when the server starts, and
    every HTTP request after that only pays for generating one short answer.
    The code path is the function `ask` from section 8 of
    ../walkthrough.ipynb, behind an HTTP endpoint.

What it returns
    POST /route takes one ticket, a subject and a body, and returns the three
    labels (type, queue, priority), whether all three are allowed labels, the
    raw text the model wrote, and the time the model needed in milliseconds.
    GET /health reports which adapter is loaded and the GPU memory in use.

    One GPU serves one request at a time. A lock makes concurrent requests
    wait their turn; their waiting time is not part of latency_ms.

Usage
    cd 03-ticket-routing-qlora/0301-routing-api
    python -m uvicorn serve:app --host 127.0.0.1 --port 8000

    ROUTER_ADAPTER=../runs/n1000/adapter python -m uvicorn serve:app --port 8000

    curl -s http://127.0.0.1:8000/health
    curl -s http://127.0.0.1:8000/route -H "Content-Type: application/json" \
        -d '{"subject": "Invoice charged twice", "body": "My card was charged twice this month."}'
"""

import os
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI
from peft import PeftModel
from pydantic import BaseModel, Field, field_validator
from transformers import AutoTokenizer

# The service reuses the prompt, the parser and the model loader of project 03.
PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))

from common import BASE_MODEL, FIELDS, RUNS, parse_answer, prompt_messages  # noqa: E402
from train import load_4bit  # noqa: E402

ADAPTER = Path(os.environ.get("ROUTER_ADAPTER", RUNS / "n3000" / "adapter")).resolve()

state = {}
gpu = threading.Lock()


class Ticket(BaseModel):
    subject: str = Field(default="", max_length=500)
    body: str = Field(min_length=1, max_length=20000)

    @field_validator("body")
    @classmethod
    def body_has_text(cls, value):
        if not value.strip():
            raise ValueError("body must contain text")
        return value


class Routing(BaseModel):
    type: str | None
    queue: str | None
    priority: str | None
    valid: bool
    raw_answer: str
    latency_ms: int


@asynccontextmanager
async def lifespan(app):
    if not ADAPTER.is_dir():
        raise RuntimeError(f"no adapter at {ADAPTER}; train one with ../train.py or set ROUTER_ADAPTER")
    t0 = time.perf_counter()
    state["tokenizer"] = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = PeftModel.from_pretrained(load_4bit(BASE_MODEL), str(ADAPTER))
    model.eval()
    state["model"] = model
    print(f"loaded {BASE_MODEL} with {ADAPTER} in {time.perf_counter() - t0:.0f} s")
    yield
    state.clear()


app = FastAPI(title="Ticket routing", lifespan=lifespan)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "base_model": BASE_MODEL,
        "adapter": str(ADAPTER),
        "gpu_memory_gb": round(torch.cuda.memory_allocated() / 2**30, 2),
    }


@app.post("/route")
def route(ticket: Ticket) -> Routing:
    tokenizer, model = state["tokenizer"], state["model"]
    row = {"subject": ticket.subject, "body": ticket.body}
    text = tokenizer.apply_chat_template(prompt_messages(row), tokenize=False, add_generation_prompt=True)

    with gpu:
        t0 = time.perf_counter()
        enc = tokenizer(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=64, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        latency_ms = round(1000 * (time.perf_counter() - t0))
    answer = tokenizer.decode(out[0, enc["input_ids"].shape[1] :], skip_special_tokens=True)

    parsed, _ = parse_answer(answer)
    labels = parsed or dict.fromkeys(FIELDS)
    return Routing(
        **labels,
        valid=all(labels[f] for f in FIELDS),
        raw_answer=answer,
        latency_ms=latency_ms,
    )
