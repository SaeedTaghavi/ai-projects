# 03 · Ticket routing with QLoRA

A first fine-tuning experiment, small enough to run on one 12 GB GPU in an
afternoon. Qwen2.5-3B-Instruct learns to read a customer support ticket and
answer with one JSON object:

```json
{"type": "Incident", "queue": "Technical Support", "priority": "high"}
```

It is compared with the same model before training and with a TF-IDF +
logistic regression classifier trained on the same tickets. Unlike the other
projects in this repository, this one is plain Python, not a Docker stack.

Blog post: [Fine-tuning a small language model: routing support tickets with QLoRA](https://saeedtaghavi.github.io/writing/llm-fine-tuning-ticket-routing/)

## How it works

```mermaid
flowchart TD
    hf[("Hugging Face<br/>customer-support-tickets<br/>61,765 tickets")] --> f1

    subgraph prep["prepare_data.py"]
        direction TB
        f1["keep English, drop exact duplicates<br/>23,664 tickets"] --> f2["TF-IDF cosine similarity<br/>link pairs at ≥ 0.6<br/>12,480 groups"]
        f2 --> f3["split by whole groups"]
    end

    f3 --> train[("train.jsonl<br/>22,964")]
    f3 --> val[("val.jsonl<br/>200")]
    f3 --> test[("test.jsonl<br/>500")]
    f1 -.-> rnd[("random split<br/>only for the leak check")]

    model[("Qwen2.5-3B-Instruct<br/>4-bit NF4, frozen")]

    train --> base["baselines.py<br/>majority label<br/>TF-IDF + logistic regression"]
    rnd -.-> base
    train --> qlora["train.py<br/>QLoRA, loss on the JSON only<br/>first N tickets: 100 · 300 · 1,000 · 3,000"]
    val --> qlora
    model --> qlora
    qlora --> ad[("runs/nN/adapter<br/>LoRA r = 16, 30 M params")]

    model --> zs["evaluate.py<br/>no adapter (zero-shot)"]
    model --> ev["evaluate.py<br/>with adapter, greedy decoding"]
    ad --> ev

    test --> base
    test --> zs
    test --> ev

    base --> res[("results/<br/>metrics + every raw answer")]
    zs --> res
    ev --> res

    res --> cmp["compare.py<br/>McNemar tests"]
    res --> plt["plots.py<br/>5 figures"]
```

One 4-bit base model serves both training and evaluation; only the small
adapter changes with the size of the training set. Every model is scored on
the same 500 test tickets, and `compare.py` and `plots.py` read only from
`results/`. The dotted path is a plain random split, kept only to measure the
leak described below.

## Results

All on the same 500 test tickets, which share no near-duplicates with the
training tickets (see *Data*).

| Model | Training tickets | Valid labels | `type` | `queue` | `priority` | All three |
|---|---:|---:|---:|---:|---:|---:|
| Always the most common label | | | 37.2 % | 26.6 % | 43.6 % | 4.6 % |
| Qwen2.5-3B, no training | 0 | 86.8 % | 55.2 % | 26.0 % | 41.0 % | 8.2 % |
| TF-IDF + logistic regression | 3,000 | | 79.2 % | 36.8 % | 40.0 % | 10.4 % |
| TF-IDF + logistic regression | 22,964 | | 81.4 % | 38.0 % | 45.6 % | 14.2 % |
| Qwen2.5-3B + QLoRA | 100 | 97.0 % | 65.2 % | 31.2 % | 35.6 % | 8.2 % |
| Qwen2.5-3B + QLoRA | 300 | 100 % | 75.0 % | 35.0 % | 41.6 % | 12.8 % |
| Qwen2.5-3B + QLoRA | 1,000 | 100 % | 80.8 % | 39.6 % | 43.4 % | 17.4 % |
| Qwen2.5-3B + QLoRA | 3,000 | 100 % | 81.6 % | 42.2 % | 44.0 % | **18.8 %** |

![All three labels right against training set size](results/figures/ticket-learning-curve.png)

- A few hundred examples teach the format: no invented labels from 300 on.
- Fine-tuned on 3,000 tickets, the model beats TF-IDF trained on all 22,964
  (McNemar, p = 0.045), but not by much. 1,000 against 3,000 tickets is not a
  significant difference (p = 0.40). `compare.py` runs these tests.
- `priority` is barely predictable from the text by any model, and the
  fine-tuned model almost never answers `low`.
- Training took 4 minutes on 100 tickets and 26 on 3,000, with at most 5.0 GB
  of GPU memory allocated; the 4-bit base model takes 1.9 GB.

### The leak

The dataset holds several rewordings of most tickets, with the same labels.
With a plain random split, 56 % of the test tickets have a rewording in the
training set (TF-IDF cosine similarity >= 0.7), and TF-IDF trained on all
tickets gets all three labels right for 48.8 % of them instead of 14.2 %.
`prepare_data.py` therefore links tickets with similarity >= 0.6 into groups
and draws the test and validation sets as whole groups.

![TF-IDF on a random split and on the group split](results/figures/ticket-leak.png)

## Data

[Tobi-Bueck/customer-support-tickets](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets),
CC BY-NC 4.0, published by Tobi-Bueck on Hugging Face. The tickets are synthetic, written by a
language model, in English and German. `prepare_data.py` keeps the English
tickets (23,664 after dropping 4,596 duplicate bodies; they use four types, ten
queues and three priorities) and splits them into 500 test, 200 validation and
22,964 training tickets, by groups of near-duplicates (see *The leak*), with a
fixed seed. The data is downloaded by the script and is not
stored here.

The labels are noisy. Some tickets sit in queues that do not match their
text, so no model reaches 100 %, and the classical baseline shows where the
ceiling roughly is.

## Run it

Tested on Windows 11 with an RTX 4070 (12 GB), Python 3.13 and CUDA 12.8
wheels. A GPU with 8 GB should be enough. Linux works the same; only the venv
activation differs.

```bash
git clone https://github.com/SaeedTaghavi/ai-projects.git
cd ai-projects/03-ticket-routing-qlora
python -m venv .venv
.venv\Scripts\activate                 # Linux: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

python prepare_data.py                 # data/train|val|test.jsonl
python baselines.py                    # majority and TF-IDF, seconds
python evaluate.py --name zero-shot    # the base model, no training

for n in 100 300 1000 3000; do         # PowerShell: foreach ($n in 100,300,1000,3000) { ... }
  python train.py --n-train $n
  python evaluate.py --name n$n --adapter runs/n$n/adapter
done

python compare.py                      # paired significance tests
python plots.py                        # results/figures/*.png
```

The first run downloads the model, about 6 GB, into the Hugging Face cache.

## Files

| File | What it does |
|---|---|
| `common.py` | Labels, prompt, parsing the answer, metrics; shared by everything |
| `prepare_data.py` | Download, filter, split |
| `baselines.py` | Most-common-label and TF-IDF + logistic regression |
| `train.py` | QLoRA fine-tuning with TRL |
| `evaluate.py` | Greedy decoding on the test set, scoring |
| `compare.py` | McNemar tests between models on the same tickets |
| `plots.py` | The figures |
| `results/` | Metrics, every raw answer of every model, figures |
| `runs/*/` | Training settings and loss history (adapters are not committed) |

## How it is scored

The model's answer is parsed as the first `{...}` in its text. A field counts
as right only if it is exactly the labelled value; an unknown label, a missing
key or broken JSON counts as wrong. Reported per field: accuracy and macro-F1
(the mean of the per-class F1 scores, so small queues count as much as large
ones), plus the share of tickets with all three fields right.
