"""Ask the model to route every test ticket and score its answers.

    python evaluate.py --name zero-shot               # the base model, no training
    python evaluate.py --name n1000 --adapter runs/n1000/adapter

The base model is loaded in 4 bits, as in training, and the adapter, if any,
is put on top. Decoding is greedy, so a run gives the same answers every
time. Writes results/<name>.json (metrics) and
results/<name>_predictions.jsonl (each raw answer next to the right labels).
"""

import argparse
import json
import time

import torch
from peft import PeftModel
from transformers import AutoTokenizer

from common import BASE_MODEL, DATA, FIELDS, RESULTS, parse_answer, prompt_messages, read_jsonl, score, write_jsonl
from train import load_4bit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--split", default="test")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    rows = read_jsonl(DATA / f"{args.split}.jsonl")[: args.limit]
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, padding_side="left")
    model = load_4bit(BASE_MODEL)
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    prompts = [
        tokenizer.apply_chat_template(prompt_messages(r), tokenize=False, add_generation_prompt=True)
        for r in rows
    ]
    # Batches of similar length waste less time on padding.
    order = sorted(range(len(rows)), key=lambda i: len(prompts[i]))
    answers = [None] * len(rows)
    t0 = time.time()
    for start in range(0, len(order), args.batch):
        idx = order[start : start + args.batch]
        enc = tokenizer([prompts[i] for i in idx], return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=64, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        for i, seq in zip(idx, out[:, enc["input_ids"].shape[1] :]):
            answers[i] = tokenizer.decode(seq, skip_special_tokens=True)
        print(f"{min(start + args.batch, len(rows))}/{len(rows)}", end="\r", flush=True)
    seconds = time.time() - t0

    parsed = [parse_answer(a) for a in answers]
    preds = [p for p, _ in parsed]
    metrics = score(rows, preds, valid_json=[ok for _, ok in parsed])
    metrics.update(name=args.name, adapter=args.adapter, split=args.split, seconds=round(seconds, 1))
    print()
    print(json.dumps(metrics, indent=2))

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{args.name}.json").write_text(json.dumps(metrics, indent=2))
    write_jsonl(
        RESULTS / f"{args.name}_predictions.jsonl",
        [
            {"answer": a, **{f"gold_{f}": r[f] for f in FIELDS}, **{f"pred_{f}": (p or {}).get(f) for f in FIELDS}}
            for a, r, p in zip(answers, rows, preds)
        ],
    )


if __name__ == "__main__":
    main()
