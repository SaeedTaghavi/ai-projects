"""Paired comparison of models on the same test tickets (exact McNemar test).

    python compare.py

On a test set of 500 tickets, a difference of one or two points can be noise.
McNemar's test looks only at the tickets where exactly one of two models has
all three labels right, and asks whether that split is more lopsided than a
fair coin would make it.
"""

from scipy.stats import binomtest

from baselines import tfidf
from common import DATA, FIELDS, RESULTS, read_jsonl


def all_right(gold, pred):
    return [all(g[f] == p.get(f) for f in FIELDS) for g, p in zip(gold, pred)]


def llm(name):
    return [{f: r[f"pred_{f}"] for f in FIELDS} for r in read_jsonl(RESULTS / f"{name}_predictions.jsonl")]


def main():
    pool = read_jsonl(DATA / "train.jsonl")
    test = read_jsonl(DATA / "test.jsonl")
    right = {
        "TF-IDF 3,000": all_right(test, tfidf(pool[:3000], test)),
        f"TF-IDF {len(pool):,}": all_right(test, tfidf(pool, test)),
        "no training": all_right(test, llm("zero-shot")),
        "QLoRA 1,000": all_right(test, llm("n1000")),
        "QLoRA 3,000": all_right(test, llm("n3000")),
    }
    pairs = [
        ("QLoRA 3,000", "no training"),
        ("QLoRA 3,000", "TF-IDF 3,000"),
        ("QLoRA 3,000", f"TF-IDF {len(pool):,}"),
        ("QLoRA 1,000", f"TF-IDF {len(pool):,}"),
        ("QLoRA 3,000", "QLoRA 1,000"),
    ]
    for a, b in pairs:
        only_a = sum(x and not y for x, y in zip(right[a], right[b]))
        only_b = sum(y and not x for x, y in zip(right[a], right[b]))
        p = binomtest(only_a, only_a + only_b).pvalue
        print(
            f"{a:>12s} {sum(right[a]) / len(test):6.1%}  vs  {b:<13s} {sum(right[b]) / len(test):6.1%}"
            f"   only first right {only_a:3d}, only second {only_b:3d}   p = {p:.3f}"
        )


if __name__ == "__main__":
    main()
