"""
04-running-a-benchmark/03-asking-the-model.py

Motivation
----------
Step 3 of the walk-through. Sends the prompt for one problem to a local
model through Ollama's OpenAI-compatible HTTP API and prints the reply.

What it measures
----------------
Nothing yet. It prints the model's raw answer and the token usage.

Usage
-----
    python 03-asking-the-model.py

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
print(answer)
print(reply["usage"])
