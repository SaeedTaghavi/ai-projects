"""
04-running-a-benchmark/04-extracting-the-code-from-model-reply.py

Motivation
----------
Step 4 of the walk-through. Cuts the Python code out of the model's text
answer, which usually arrives wrapped in a fenced code block.

What it measures
----------------
Nothing yet. It prints the extracted code for one problem.

Usage
-----
    python 04-extracting-the-code-from-model-reply.py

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
print(code)
