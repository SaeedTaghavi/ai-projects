# 04 · Running a code benchmark by hand: HumanEval on a local model

A code benchmark is five small steps repeated for every problem: read a problem, build a
prompt, ask the model, extract the code, and score it with tests the model never saw.
This project builds each step in plain Python, with no benchmark framework, and then runs
all 164 HumanEval problems against models served by Ollama.

Blog post: [Running a code benchmark by hand: HumanEval on a local model](https://saeedtaghavi.xyz/blog/running-a-code-benchmark/)

```mermaid
flowchart LR
    data["HumanEval.jsonl"] --> gen["07-generate.py<br/>host, talks to Ollama"]
    gen --> samples["runs/MODEL/samples.jsonl"]
    samples --> eval["08-evaluate.py<br/>container, no network"]
    eval --> results["results.jsonl + summary.txt"]
```

## Files

| File | Purpose |
|---|---|
| `walkthrough.ipynb` | One problem, step by step, with explanations and real outputs. Start here. |
| `01-print-problem.py` to `06-second-judge-pyright.py` | The same steps as scripts. Each one is complete and repeats the steps before it. |
| `07-generate.py` | Stage one for all problems. Asks the model and saves the answers. Runs no model code. |
| `08-evaluate.py` | Stage two for all problems. Runs the hidden tests and Pyright on every answer. |
| `run.sh` | Both stages for a list of models, with stage two inside a container. |
| `Dockerfile` | The scoring image: Python 3.12 and Pyright 1.1.414. |
| `requirements.txt` | Host packages for the notebook and for step 6: Pyright and JupyterLab. |

## Requirements

- Python 3.10 or newer. Tested with 3.12.
- Docker.
- Ollama answering on `localhost:11434`. The setup below uses the stack from
  [01-local-llm-stack](../01-local-llm-stack/).
- A GPU with 12 GB is enough for the three models used here.

## Setup

### 1. Get the data

`HumanEval.jsonl` is not committed. Download it from the official repository:

```bash
git clone https://github.com/openai/human-eval
gunzip -c human-eval/data/HumanEval.jsonl.gz > HumanEval.jsonl
wc -l HumanEval.jsonl     # 164
```

### 2. Create the Python environment

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m pyright --version        # pyright 1.1.414
```

The last command downloads Pyright's Node.js runtime on its first run. Only the notebook
and `06-second-judge-pyright.py` need this environment. Scripts `01` to `05`, `07` and
`run.sh` use the standard library alone.

### 3. Start Ollama with its API on localhost

In project 01 only nginx publishes a port. A benchmark needs Ollama's API reachable from
the host, so create `compose.override.yml` in `01-local-llm-stack`, next to its
`compose.yml`:

```yaml
services:
  ollama:
    ports:
      - "127.0.0.1:11434:11434"
    environment:
      OLLAMA_CONTEXT_LENGTH: "4096"
```

Docker Compose loads this file automatically. Binding to `127.0.0.1` keeps the API off the
local network. The context length is lowered so that the 14B model fits in 12 GB of GPU
memory. The file is ignored by git, because project 01 is designed to expose nginx only.

```bash
cd ../01-local-llm-stack
cp .env.example .env               # if .env does not exist yet
docker compose up -d ollama
docker compose exec ollama ollama pull qwen2.5-coder:1.5b-instruct
docker compose exec ollama ollama pull qwen2.5-coder:7b-instruct
docker compose exec ollama ollama pull qwen2.5-coder:14b-instruct
curl http://localhost:11434/api/tags
cd ../04-running-a-benchmark
```

If a pull hangs on "pulling manifest", use the Hugging Face fallback described in the
README of project 01.

## Walk through one problem

Open the notebook:

```bash
source .venv/bin/activate
jupyter lab --no-browser
```

Or run the numbered scripts one at a time:

```bash
python 01-print-problem.py
python 02-building-the-prompt.py
python 03-asking-the-model.py
python 04-extracting-the-code-from-model-reply.py
python 05-scoring.py
python 06-second-judge-pyright.py
```

The last one should end with:

```text
passed
errors: 0
```

Scripts `05` and `06` execute one model-written function on the host. It is printed
before it runs, and for this problem it is a single line of arithmetic.

## Run the whole benchmark

```bash
bash run.sh                              # the three default models
bash run.sh qwen2.5-coder:7b-instruct    # one model
```

`run.sh` checks that Ollama answers, builds the scoring image on first use, and then runs
the two stages for each model. Generation can be interrupted and restarted. It continues
where it stopped.

The same thing by hand, for one model:

```bash
python 07-generate.py qwen2.5-coder:7b-instruct runs/qwen2.5-coder-7b-instruct/samples.jsonl

docker build -t benchmark-eval .
docker run --rm --network none --memory 4g -v "$PWD":/work benchmark-eval \
  python 08-evaluate.py runs/qwen2.5-coder-7b-instruct --allow-exec
```

A finished run ends like this:

```text
Model: qwen2.5-coder:7b-instruct
Tests passed: 144 of 164
```

followed by a two by two table of test result against Pyright result. With temperature 0
the numbers repeat exactly from run to run on the same machine. They can differ slightly
on other hardware or with another quantization of the model.

## What a run writes

Everything goes to `runs/<model>/`, which is not committed.

| Item | Written by | Content |
|---|---|---|
| `samples.jsonl` | `07-generate.py` | One line per problem: the model's raw answer, the extracted code, token counts. |
| `candidates/` | `08-evaluate.py` | The model's code per problem, without tests. Pyright reads these. |
| `programs/` | `08-evaluate.py` | The same code with the hidden tests attached. Python runs these. |
| `results.jsonl` | `08-evaluate.py` | One line per problem: the test outcome and the Pyright errors. |
| `summary.txt` | `run.sh` | The printed summary. |

`samples.jsonl` is the only file that costs GPU time. The rest can be rebuilt from it in
under a minute.

## Safety

Stage two executes code that a language model wrote and nobody has read. `run.sh` runs it
in a container with no network (`--network none`), a memory cap, and access to this folder
only. `08-evaluate.py` refuses to start without `--allow-exec`, so it cannot be run on the
host by accident.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `Ollama does not answer on localhost:11434` | The service is not running, or its port is not published. See setup step 3. |
| `No module named pyright` | The virtual environment is not active. Run `source .venv/bin/activate`. |
| `Pyright printed nothing` | Pyright could not start. The message that follows is its own error output. |
| `error while loading shared libraries: libatomic.so.1` during `docker build` | The image lacks a library that Pyright's Node.js needs. The `Dockerfile` here installs it. |
| `FileNotFoundError` from `os.getcwd()` on WSL | The terminal's folder was renamed or re-created. Run `cd` into the folder again. |

## Further reading

- [Evaluating Large Language Models Trained on Code](https://arxiv.org/abs/2107.03374),
  the paper that introduced HumanEval, and its [repository](https://github.com/openai/human-eval).
- [HumanEval+](https://huggingface.co/datasets/evalplus/humanevalplus): the same 164
  problems with far larger tests. The dataset has the same five fields, so the generate
  stage works on it unchanged. Scoring needs the Parquet file converted to JSON Lines and
  `numpy` added to the scoring image.
- [BaxBench](https://baxbench.com): the same five steps applied to complete backend
  servers, judged by real HTTP requests and by security exploits.
