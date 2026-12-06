"""
04-running-a-benchmark/02-building-the-prompt.py

Motivation
----------
Step 2 of the walk-through. Builds the text that is sent to the model:
one fixed instruction followed by the problem's prompt field.

What it measures
----------------
Nothing. It prints the complete prompt for one problem.

Usage
-----
    python 02-building-the-prompt.py
"""

import json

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
print(content)
