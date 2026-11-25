"""Shared pieces: the label sets, the prompt, parsing the model's answer, metrics.

Every script imports from here, so the zero-shot model, the fine-tuned model
and the classical baseline all see the same labels and are scored the same way.
"""

import json
import re
from pathlib import Path

from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
RUNS = ROOT / "runs"

DATASET = "Tobi-Bueck/customer-support-tickets"
BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"
SEED = 0

FIELDS = ["type", "queue", "priority"]

# The labels that occur in the English tickets. The German tickets also use
# about forty small "Topic/Subtopic" queues and the priorities "critical" and
# "very_low", and some of them have no type; prepare_data.py keeps only English.
LABELS = {
    "type": ["Incident", "Request", "Problem", "Change"],
    "queue": [
        "Technical Support",
        "Product Support",
        "Customer Service",
        "IT Support",
        "Billing and Payments",
        "Returns and Exchanges",
        "Service Outages and Maintenance",
        "Sales and Pre-Sales",
        "Human Resources",
        "General Inquiry",
    ],
    "priority": ["high", "medium", "low"],
}

MAX_BODY_CHARS = 1500

SYSTEM_PROMPT = (
    "You route customer support tickets. Read the ticket and reply with only "
    "a JSON object with three keys, and nothing else.\n"
    f'"type": one of {json.dumps(LABELS["type"])}\n'
    f'"queue": one of {json.dumps(LABELS["queue"])}\n'
    f'"priority": one of {json.dumps(LABELS["priority"])}'
)


def ticket_text(row):
    subject = (row.get("subject") or "").strip()
    body = (row.get("body") or "").strip()[:MAX_BODY_CHARS]
    return f"Subject: {subject}\n\n{body}" if subject else body


def target_json(row):
    return json.dumps({f: row[f] for f in FIELDS})


def prompt_messages(row):
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": ticket_text(row)},
    ]


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def parse_answer(text):
    """Return (dict or None, is_valid_json). The dict holds only known labels."""
    match = re.search(r"\{.*?\}", text, flags=re.S)
    if not match:
        return None, False
    try:
        obj = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None, False
    if not isinstance(obj, dict):
        return None, False
    return {f: obj.get(f) if obj.get(f) in LABELS[f] else None for f in FIELDS}, True


def score(gold_rows, pred_rows, valid_json=None):
    """Accuracy and macro-F1 per field, and the share with all three right.

    A missing or unknown label counts as wrong. pred_rows holds dicts whose
    values may be None.
    """
    out = {"n": len(gold_rows)}
    if valid_json is not None:
        out["valid_json"] = sum(valid_json) / len(valid_json)
        # Valid JSON whose three values are all labels from the lists.
        out["valid_labels"] = sum(bool(p) and all(p.get(f) for f in FIELDS) for p in pred_rows) / len(pred_rows)
    all_right = [True] * len(gold_rows)
    for f in FIELDS:
        gold = [g[f] for g in gold_rows]
        pred = [(p or {}).get(f) or "<none>" for p in pred_rows]
        out[f"{f}_acc"] = accuracy_score(gold, pred)
        out[f"{f}_macro_f1"] = f1_score(gold, pred, labels=LABELS[f], average="macro", zero_division=0)
        all_right = [a and g == p for a, g, p in zip(all_right, gold, pred)]
    out["all_three"] = sum(all_right) / len(all_right)
    return out
