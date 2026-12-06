"""
04-running-a-benchmark/05-scoring.py

Motivation
----------
Step 5 of the walk-through. Glues the model's code to the hidden tests of
one problem, runs the result in a separate process with a timeout, and reads
the verdict from the exit status. This runs model-written code on the host,
which is acceptable for one short function that can be read first.

What it measures
----------------
Whether the answer to one problem passes its tests. The outcome is
`passed`, `timeout`, or the name of the exception that stopped the program.

Usage
-----
    python 05-scoring.py

Needs Ollama answering on localhost:11434.
"""

import json
import urllib.request

with open("HumanEval.jsonl", encoding="utf-8") as handle:
    problems = [json.loads(line) for line in handle]

problem = problems[2]
# for key, value in problem.items():
#     print(f"--- {key} ---")
#     print(value)

INSTRUCTION = (
    "Complete the following Python function. Return the complete function, "
    "with its name, parameters and type annotations unchanged, in a single "
    "```python code block. Do not add tests or explanations.\n\n"
)

content = INSTRUCTION + problem["prompt"]
# print(content)


BASE_URL = "http://localhost:11434/v1"
MODEL = "qwen2.5-coder:7b-instruct"

payload = {
    "model": MODEL,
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
    reply = json.loads(response.read().decode("utf-8"))

answer = reply["choices"][0]["message"]["content"]
# print(answer)
# print(reply["usage"])

import re


def extract_code(text: str, entry_point: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", text, re.DOTALL)
    for block in blocks:
        if f"def {entry_point}" in block:
            return block
    return blocks[0] if blocks else text


code = extract_code(answer, problem["entry_point"])

import ast



def find_function(source: str, name: str) -> ast.FunctionDef | None:
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    return None

reference = find_function(problem["prompt"], problem["entry_point"])
lines = problem["prompt"].splitlines(keepends=True)
header = "".join(lines[: reference.lineno - 1])

program = (
    f"{header}{code}\n\n"
    f"{problem['test']}\n\n"
    f"check({problem['entry_point']})\n"
)
print(program)


import pathlib
import subprocess
import sys

path = pathlib.Path("program.py")
path.write_text(program, encoding="utf-8")

try:
    completed = subprocess.run(
        [sys.executable, "-I", str(path)],
        capture_output=True,
        text=True,
        timeout=10,
    )
except subprocess.TimeoutExpired:
    outcome = "timeout"
else:
    if completed.returncode == 0:
        outcome = "passed"
    else:
        last_line = completed.stderr.strip().splitlines()[-1]
        outcome = last_line.split(":")[0]

print(outcome)
