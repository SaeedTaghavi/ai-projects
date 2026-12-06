"""
04-running-a-benchmark/01-print-problem.py

Motivation
----------
Step 1 of the walk-through. Loads the HumanEval dataset and prints one
problem field by field, to show what a benchmark record contains.

What it measures
----------------
Nothing. It displays the five fields of one record.

Usage
-----
    python 01-print-problem.py
"""

import json

with open("HumanEval.jsonl", encoding="utf-8") as handle:
    problems = [json.loads(line) for line in handle]

problem = problems[2]
for key, value in problem.items():
    print(f"--- {key} ---")
    print(value)
