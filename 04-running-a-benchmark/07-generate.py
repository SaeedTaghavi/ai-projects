"""
04-running-a-benchmark/07-generate.py

Motivation
----------
Stage one of a benchmark run. Sends every HumanEval problem to one model
through an OpenAI-compatible API and saves the answers. No model output is
executed in this stage.

What it measures
----------------
Nothing yet. It produces a JSON Lines file with one answer per problem, which
the scoring stage reads.

Usage
-----
    python 07-generate.py qwen2.5-coder:7b-instruct runs/qwen-7b/samples.jsonl
"""

import json
import pathlib
import re
import sys
import urllib.request

BASE_URL = "http://localhost:11434/v1"
INSTRUCTION = (
    "Complete the following Python function. Return the complete function, "
    "with its name, parameters and type annotations unchanged, in a single "
    "```python code block. Do not add tests or explanations.\n\n"
)


def read_jsonl(path: pathlib.Path) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def ask(model: str, content: str) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "temperature": 0.0,
        "max_tokens": 1024,
        "seed": 0,
    }
    request = urllib.request.Request(
        BASE_URL + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.loads(response.read().decode("utf-8"))


def extract_code(text: str, entry_point: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", text, re.DOTALL)
    for block in blocks:
        if f"def {entry_point}" in block:
            return block
    return blocks[0] if blocks else text


def main() -> None:
    model = sys.argv[1]
    samples_path = pathlib.Path(sys.argv[2])
    problems = read_jsonl(pathlib.Path("HumanEval.jsonl"))

    samples_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if samples_path.exists():
        done = {sample["task_id"] for sample in read_jsonl(samples_path)}

    with open(samples_path, "a", encoding="utf-8") as handle:
        for index, problem in enumerate(problems, start=1):
            if problem["task_id"] in done:
                continue
            reply = ask(model, INSTRUCTION + problem["prompt"])
            answer = reply["choices"][0]["message"]["content"] or ""
            sample = {
                "task_id": problem["task_id"],
                "model": model,
                "raw_response": answer,
                "code": extract_code(answer, problem["entry_point"]),
                "usage": reply.get("usage"),
            }
            handle.write(json.dumps(sample) + "\n")
            handle.flush()
            print(f"[{index}/{len(problems)}] {problem['task_id']}")


if __name__ == "__main__":
    main()