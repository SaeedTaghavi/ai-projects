#!/usr/bin/env bash
# 04-running-a-benchmark/run.sh
#
# Motivation
# ----------
# One command for the whole benchmark run, so the Docker options do not have
# to be remembered. For each model it runs the two stages in order:
#   1. 07-generate.py on the host. It talks to Ollama and executes nothing.
#   2. 08-evaluate.py in a container without network. It executes the answers.
#
# What it measures
# ----------------
# Per model: how many HumanEval problems pass the tests, and the two by two
# table of test result against Pyright result. The summary is printed and
# saved as runs/<model>/summary.txt.
#
# Usage
# -----
#     bash run.sh                              # the three default models
#     bash run.sh qwen2.5-coder:7b-instruct    # one model
#     bash run.sh model-a model-b              # any list of Ollama models
#
# Needs: Ollama answering on localhost:11434, Docker, and HumanEval.jsonl in
# this folder.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

IMAGE="benchmark-eval"
MODELS=("$@")
if [ "${#MODELS[@]}" -eq 0 ]; then
  MODELS=(
    "qwen2.5-coder:1.5b-instruct"
    "qwen2.5-coder:7b-instruct"
    "qwen2.5-coder:14b-instruct"
  )
fi

curl -sf http://localhost:11434/api/tags >/dev/null \
  || { echo "Ollama does not answer on localhost:11434. Start it first."; exit 1; }

# Build the scoring image once. Later runs reuse it.
docker image inspect "$IMAGE" >/dev/null 2>&1 || docker build -t "$IMAGE" .

for model in "${MODELS[@]}"; do
  # A model name can contain ':' and '/', which do not belong in a folder name.
  run_dir="runs/$(echo "$model" | tr ':/' '--')"
  echo "=== $model -> $run_dir ==="

  python3 07-generate.py "$model" "$run_dir/samples.jsonl"

  # --network none   no network inside the container
  # --memory 4g      cap on what a runaway answer can allocate
  # -v "$PWD":/work  only this folder is visible to the container
  docker run --rm --network none --memory 4g -v "$PWD":/work "$IMAGE" \
    python 08-evaluate.py "$run_dir" --allow-exec | tee "$run_dir/summary.txt"
done
